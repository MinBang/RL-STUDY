"""봄날의 초원길: 1.2의 이야기에서 강아지 보리가 길을 배우는 방법을 코드로 옮긴 것.

초원길은 빙판길(rlstudy.frozenlake)과 같은 4×4 지도이고, 미끄러지지 않는다(결정론적).
- 지도: S(출발, 0번 칸) F(풀밭) H(구덩이: 5, 7, 11, 12번 칸) G(간식을 든 주인, 15번 칸)
- 행동: 0=왼쪽, 1=아래, 2=오른쪽, 3=위. 울타리(가장자리) 쪽으로 가면 제자리.
- 보상: 주인에게 닿으면 1, 나머지는 0. 구덩이나 주인에게 닿으면 그 판이 끝나고, 100걸음이 넘으면 잘린다.

이야기 속 보리의 배우는 법(점수표 Q, 칸마다 네 방향의 점수):
1. 한 판을 끝까지 걷는다(처음에는 무작위로, 나중에는 ε-탐욕으로).
2. 판이 끝나면 지나온 걸음마다 '그 걸음 뒤에 결국 받은 보상'(할인율 γ로 깎은 값)을 계산한다.
3. 점수표의 그 칸·그 방향에 적어 둔 점수보다 크면 바꿔 적는다(가장 좋은 기록을 남긴다).
결정론적인 초원길에서는 같은 칸에서 같은 방향으로 가면 늘 같은 일이 생기므로, 한 번 본 가장 좋은 기록을
믿어도 된다. 이 규칙은 2.1의 MFEC가 쓰는 규칙과 같다. 미끄러운 빙판길(1.6)에서는 이 규칙이 운에 속는다.
"""
import numpy as np

from .frozenlake import FrozenLake, MAP_4x4, ACTIONS, LEFT, DOWN, RIGHT, UP  # noqa: F401

ARROWS = ["←", "↓", "→", "↑"]
HOLES = (5, 7, 11, 12)
GOAL = 15


def Meadow(seed=0, max_steps=100):
    """봄날의 초원길(미끄러지지 않는 4×4 격자)."""
    return FrozenLake(MAP_4x4, slippery=False, max_steps=max_steps, seed=seed)


# ------------------------------------------------------------------ 한 판 걷기
def walk(env, choose, rng):
    """choose(s, rng) -> 행동. (칸, 행동, 보상, 다음 칸) 목록과 끝난 까닭('goal' | 'hole' | 'cut')을 돌려준다."""
    s = env.reset()
    traj = []
    while True:
        a = choose(s, rng)
        s2, r, done, trunc = env.step(a)
        traj.append((s, a, r, s2))
        s = s2
        if done:
            return traj, ("goal" if r > 0 else "hole")
        if trunc:
            return traj, "cut"


def random_choice(s, rng):
    return int(rng.integers(4))


def greedy_choice(Q):
    """점수표에서 가장 큰 방향을 고른다. 같은 점수가 여럿이면 그 가운데 아무거나(무작위)."""
    def choose(s, rng):
        best = np.flatnonzero(Q[s] == Q[s].max())
        return int(rng.choice(best))
    return choose


def epsilon_greedy_choice(Q, eps):
    """ε의 확률로 아무 방향이나(탐험), 나머지는 점수표에서 가장 큰 방향(활용)."""
    greedy = greedy_choice(Q)
    def choose(s, rng):
        if rng.random() < eps:
            return int(rng.integers(4))
        return greedy(s, rng)
    return choose


# ------------------------------------------------------------------ 판이 끝난 뒤 점수 적기
def discounted_returns(traj, gamma):
    """걸음마다 그 걸음 뒤에 받은 보상의 할인된 합: G_t = r_t + γ·G_{t+1} (끝에서부터 거꾸로)."""
    G, out = 0.0, []
    for _, _, r, _ in reversed(traj):
        G = r + gamma * G
        out.append(G)
    return out[::-1]


def write_scores(Q, traj, gamma=1.0, last_step_only=False):
    """판이 끝난 뒤 점수표를 고친다. 걸음마다 (칸, 방향)의 점수를 '지금 적힌 값'과 '이번에 받은 할인된 리턴' 가운데
    큰 값으로 바꾼다. last_step_only=True면 마지막 걸음만 고친다(1.2의 첫 시도)."""
    G = discounted_returns(traj, gamma)
    steps = list(zip(traj, G))
    if last_step_only:
        steps = steps[-1:]
    for (s, a, _, _), g in steps:
        Q[s, a] = max(Q[s, a], g)
    return Q


def greedy_path(Q, start=0, max_steps=100):
    """동점이 없을 때 점수표를 따라 탐욕적으로 걸은 길(칸 번호 목록). 동점이 있으면 None."""
    env = Meadow(max_steps=max_steps)
    s, path = env.reset(), [start]
    for _ in range(max_steps):
        best = np.flatnonzero(Q[s] == Q[s].max())
        if len(best) > 1:
            return None
        s, r, done, _ = env.step(int(best[0]))
        path.append(s)
        if done:
            return path
    return path


# ------------------------------------------------------------------ 배우기: ε-탐욕과 ε 줄이기
def linear_epsilon(start=1.0, end=0.05, decay_episodes=200):
    """판 번호(1부터)를 받아 ε를 돌려준다. decay_episodes판에 걸쳐 start에서 end까지 곧게 줄이고, 그 뒤로는 end."""
    def eps(ep):
        frac = min(1.0, (ep - 1) / max(1, decay_episodes - 1))
        return start + (end - start) * frac
    return eps


def learn(episodes, gamma=0.9, epsilon=0.1, seed=0, Q=None):
    """이야기의 방법으로 episodes판을 배운다. epsilon은 숫자(고정) 또는 판 번호 -> ε 함수.
    판마다 기록: ε, 걸음 수, 끝난 까닭, 그 판 뒤 점수표로 탐욕적으로 걸으면 몇 걸음에 닿는지(못 닿으면 None)."""
    rng = np.random.default_rng(seed)
    env = Meadow(seed=seed)
    Q = np.zeros((16, 4)) if Q is None else Q
    eps_of = epsilon if callable(epsilon) else (lambda ep: epsilon)
    history = []
    for ep in range(1, episodes + 1):
        e = eps_of(ep)
        traj, end = walk(env, epsilon_greedy_choice(Q, e), rng)
        write_scores(Q, traj, gamma)
        path = greedy_path(Q)
        greedy_steps = len(path) - 1 if path is not None and path[-1] == GOAL else None
        history.append({"episode": ep, "epsilon": e, "steps": len(traj), "end": end, "greedy_steps": greedy_steps})
    return Q, history


def first_optimal(history, optimal_steps=6):
    """점수표의 탐욕 길이 처음으로 최단(6걸음)이 된 판 번호."""
    for h in history:
        if h["greedy_steps"] == optimal_steps:
            return h["episode"]
    return None
