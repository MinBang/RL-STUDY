"""빙판길(FrozenLake 4×4)을 넘파이만으로 구현한 환경과, 표로 푸는 알고리즘들.

Gymnasium의 FrozenLake-v1(map_name='4x4')과 같은 규칙을 따릅니다.
- 지도: S(출발) F(얼음) H(구멍) G(목표). 구멍이나 목표에 닿으면 판(에피소드)이 끝난다.
- 행동: 0=왼쪽, 1=아래, 2=오른쪽, 3=위.
- 미끄러운 빙판(slippery=True): 고른 방향으로 1/3, 고른 방향의 양옆(직각) 방향으로 각각 1/3 확률로 움직인다.
  벽 쪽으로 움직이면 제자리에 머문다.
- 보상: 목표에 닿으면 1, 나머지는 0. 한 판은 최대 100걸음(그 뒤는 잘린다).
"""
import numpy as np

MAP_4x4 = ["SFFF", "FHFH", "FFFH", "HFFG"]
ACTIONS = ["왼쪽", "아래", "오른쪽", "위"]
LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3
MOVES = {LEFT: (0, -1), DOWN: (1, 0), RIGHT: (0, 1), UP: (-1, 0)}


class FrozenLake:
    def __init__(self, desc=MAP_4x4, slippery=True, max_steps=100, seed=0):
        self.desc = [list(r) for r in desc]
        self.nrow, self.ncol = len(desc), len(desc[0])
        self.nS, self.nA = self.nrow * self.ncol, 4
        self.slippery = slippery
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.P = self._build_transitions()        # P[s][a] = [(확률, 다음 상태, 보상, 끝났나)]
        self.start = [i for i, c in enumerate("".join(desc)) if c == "S"][0]

    # ---------------------------------------------------------------- 규칙
    def cell(self, s):
        return self.desc[s // self.ncol][s % self.ncol]

    def _move(self, s, a):
        r, c = divmod(s, self.ncol)
        dr, dc = MOVES[a]
        r2, c2 = min(max(r + dr, 0), self.nrow - 1), min(max(c + dc, 0), self.ncol - 1)
        return r2 * self.ncol + c2

    def _build_transitions(self):
        P = {}
        for s in range(self.nS):
            P[s] = {}
            for a in range(self.nA):
                if self.cell(s) in "HG":
                    P[s][a] = [(1.0, s, 0.0, True)]
                    continue
                dirs = [(a - 1) % 4, a, (a + 1) % 4] if self.slippery else [a]
                p = 1.0 / len(dirs)
                out = {}
                for d in dirs:
                    s2 = self._move(s, d)
                    key = (s2, float(self.cell(s2) == "G"), self.cell(s2) in "HG")
                    out[key] = out.get(key, 0.0) + p
                P[s][a] = [(prob, s2, rew, done) for (s2, rew, done), prob in out.items()]
        return P

    # -------------------------------------------------------------한 판 놀기
    def reset(self):
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        outcomes = self.P[self.s][a]
        i = self.rng.choice(len(outcomes), p=[o[0] for o in outcomes])
        _, s2, r, done = outcomes[i]
        self.s, self.t = s2, self.t + 1
        truncated = (not done) and self.t >= self.max_steps
        return s2, r, done, truncated


# -------------------------------------------------------------------- 정책 실행
def run_episode(env, policy, rng):
    """policy(s, rng) -> a. (상태, 행동, 보상) 목록을 돌려준다."""
    s = env.reset()
    traj = []
    while True:
        a = policy(s, rng)
        s2, r, done, trunc = env.step(a)
        traj.append((s, a, r))
        s = s2
        if done or trunc:
            return traj


def success_rate(env, policy, episodes=10000, seed=0):
    """정책으로 episodes판을 해 본 성공률. 학습 중인 환경의 난수를 건드리지 않도록 같은 규칙의 환경을 따로 만들어 잰다."""
    rng = np.random.default_rng(seed)
    test_env = FrozenLake(["".join(r) for r in env.desc], env.slippery, env.max_steps, seed=seed)
    return float(np.mean([run_episode(test_env, policy, rng)[-1][2] for _ in range(episodes)]))


def random_policy(s, rng):
    return int(rng.integers(4))


def greedy_from_q(Q):
    def policy(s, rng):
        best = np.flatnonzero(Q[s] == Q[s].max())
        return int(rng.choice(best))
    return policy


# ------------------------------------------------------- 지도를 알 때: 가치 반복
def value_iteration(env, gamma=0.99, tol=1e-10):
    V = np.zeros(env.nS)
    sweeps = 0
    while True:
        Q = q_from_v(env, V, gamma)
        V2 = Q.max(1)
        sweeps += 1
        if np.abs(V2 - V).max() < tol:
            return V2, Q, sweeps
        V = V2


def q_from_v(env, V, gamma):
    Q = np.zeros((env.nS, env.nA))
    for s in range(env.nS):
        for a in range(env.nA):
            Q[s, a] = sum(p * (r + gamma * (0.0 if done else V[s2])) for p, s2, r, done in env.P[s][a])
    return Q


def policy_evaluation(env, policy_probs, gamma=0.99, tol=1e-12):
    """policy_probs[s, a] = 정책이 상태 s에서 행동 a를 고를 확률. V^π를 돌려준다."""
    V = np.zeros(env.nS)
    while True:
        Q = q_from_v(env, V, gamma)
        V2 = (policy_probs * Q).sum(1)
        if np.abs(V2 - V).max() < tol:
            return V2
        V = V2


# ------------------------------------------------- 지도를 모를 때: 해 보며 배우기
def epsilon_greedy(Q, eps):
    def policy(s, rng):
        if rng.random() < eps:
            return int(rng.integers(Q.shape[1]))
        best = np.flatnonzero(Q[s] == Q[s].max())
        return int(rng.choice(best))
    return policy


def returns_of(traj, gamma):
    """뒤에서부터 G_t = r_t + γ·G_{t+1}."""
    G, out = 0.0, []
    for _, _, r in reversed(traj):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


def mc_episode(env, Q, N, rng, gamma=0.99, eps=0.1):
    """첫 방문 몬테카를로: 한 판을 끝까지 해 본 뒤, 처음 들른 (s,a)마다 그 뒤 받은 리턴을 평균에 더한다."""
    traj = run_episode(env, epsilon_greedy(Q, eps), rng)
    seen = set()
    for (s, a, _), g in zip(traj, returns_of(traj, gamma)):
        if (s, a) in seen:
            continue
        seen.add((s, a))
        N[s, a] += 1
        Q[s, a] += (g - Q[s, a]) / N[s, a]
    return traj


def q_learning_episode(env, Q, N, rng, gamma=0.99, eps=0.1, alpha=0.1):
    """Q-학습: 한 걸음마다 Q(s,a) ← Q(s,a) + α·(r + γ·max Q(s',·) − Q(s,a))."""
    s = env.reset()
    pol = epsilon_greedy(Q, eps)
    traj = []
    while True:
        a = pol(s, rng)
        s2, r, done, trunc = env.step(a)
        target = r + (0.0 if done else gamma * Q[s2].max())
        Q[s, a] += alpha * (target - Q[s, a])
        traj.append((s, a, r))
        s = s2
        if done or trunc:
            return traj


def episodic_max_episode(env, Q, N, rng, gamma=0.99, eps=0.1):
    """표로 만든 MFEC: 한 판이 끝나면 Q(s,a) ← max(Q(s,a), G). 한 번이라도 잘 된 기록을 그대로 믿는다."""
    traj = run_episode(env, epsilon_greedy(Q, eps), rng)
    for (s, a, _), g in zip(traj, returns_of(traj, gamma)):
        Q[s, a] = max(Q[s, a], g)
    return traj


METHODS = {"mc": mc_episode, "q": q_learning_episode, "emax": episodic_max_episode}


def train(env, method, episodes, seed=0, eval_every=0, eval_episodes=1000, **kw):
    """method: 'mc' | 'q' | 'emax'. 학습한 Q와, eval_every판마다 잰 탐욕 정책의 성공률 곡선을 돌려준다."""
    rng = np.random.default_rng(seed)
    Q, N = np.zeros((env.nS, env.nA)), np.zeros((env.nS, env.nA))
    curve = []
    for ep in range(1, episodes + 1):
        METHODS[method](env, Q, N, rng, **kw)
        if eval_every and ep % eval_every == 0:
            curve.append((ep, success_rate(env, greedy_from_q(Q), eval_episodes, seed=10_000 + ep)))
    return Q, curve


def episodes_to_solve(env, method, seed, max_episodes=2000, checks=10, **kw):
    """미끄럽지 않은 빙판길에서 '몇 판 만에 길을 익혔나': 판마다 학습한 뒤 탐욕 정책으로 checks번 해 보고,
    모두 성공한 첫 판의 번호를 돌려준다(끝내 못 익히면 None)."""
    rng = np.random.default_rng(seed)
    Q, N = np.zeros((env.nS, env.nA)), np.zeros((env.nS, env.nA))
    for ep in range(1, max_episodes + 1):
        METHODS[method](env, Q, N, rng, **kw)
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(checks)):
            return ep
    return None
