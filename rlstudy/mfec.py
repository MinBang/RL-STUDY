"""MFEC(모델 없는 에피소드 제어, Blundell et al. 2016)를 공부용으로 짧게 줄인 것. 2.1장에서 한 줄씩 읽습니다.

episodic-control 저장소(src/rl/episodic/)와 같은 규칙을 따릅니다.
* 행동마다 기억 버퍼가 하나 있다. 한 칸 = (투영한 상태 64개 숫자, 그 상태에서 그 행동을 한 뒤 받은 최고 리턴)
* 어림(논문 식 2): 정확히 같은 상태가 적혀 있으면 그 값, 없으면 가장 가까운 k = 11개 값의 평균
* 고르기: 행동마다 어림한 값 가운데 가장 큰 행동(같으면 무작위). 확률 ε로는 무작위 행동
* 갱신(논문 식 1): 한 판이 끝나면 거꾸로 R_t = r_t + γ·R_{t+1}을 계산해, 있던 칸은 max, 없던 칸은 새로 적는다
* 버퍼가 가득 차면 가장 오래 쓰지 않은(LRU) 칸을 지운다
"""
import numpy as np

from .knn import knn_indices, project, random_projection_matrix


class ActionMemory:
    """행동 하나의 기억 버퍼(논문의 Q^EC(·, a))."""

    def __init__(self, capacity, dim):
        self.keys = np.zeros((capacity, dim), np.float32)  # 투영한 상태
        self.values = np.zeros(capacity)                    # 그 상태에서 이 행동으로 얻은 최고 리턴
        self.last_used = np.zeros(capacity)                 # 마지막으로 쓴 시각(LRU)
        self.size, self.clock = 0, 0
        self.slot_of = {}                                   # 상태의 바이트 → 칸 번호(정확히 같은 상태 찾기)

    def _touch(self, idx):
        self.clock += 1
        self.last_used[idx] = self.clock

    def estimate(self, key, k):
        """식 2: 적어 둔 상태면 그 값, 처음 보는 상태면 가장 가까운 k개 값의 평균."""
        if self.size == 0:
            return 0.0
        i = self.slot_of.get(key.tobytes())
        if i is not None:
            self._touch(i)
            return float(self.values[i])
        idx = knn_indices(self.keys[:self.size], key, k)
        self._touch(idx)
        return float(self.values[idx].mean())

    def update(self, key, R):
        """식 1: 있던 상태면 max(옛 값, R), 없던 상태면 새 칸에 R. 있던 상태였으면 True."""
        i = self.slot_of.get(key.tobytes())
        if i is not None:
            self.values[i] = max(self.values[i], R)
            self._touch(i)
            return True
        if self.size < len(self.keys):                      # 빈 칸이 있으면 거기에
            i = self.size
            self.size += 1
        else:                                               # 가득 찼으면 가장 오래 안 쓴 칸을 지우고
            i = int(np.argmin(self.last_used))
            del self.slot_of[self.keys[i].tobytes()]
        self.keys[i], self.values[i] = key, R
        self.slot_of[key.tobytes()] = i
        self._touch(i)
        return False


class MFEC:
    """act(관측) → 행동, observe(행동, 보상), 한 판이 끝나면 end_episode(). 기본값은 논문 값."""

    def __init__(self, obs_size, num_actions, k=11, dim=64, gamma=1.0, epsilon=0.005,
                 capacity=1_000_000, seed=0):
        self.A = random_projection_matrix(obs_size, dim, seed)   # φ(x) = A x, A ~ N(0, 1)
        self.memories = [ActionMemory(capacity, dim) for _ in range(num_actions)]
        self.k, self.gamma, self.epsilon = k, gamma, epsilon
        self.rng = np.random.default_rng(seed)
        self.trace = []                                          # 이번 판의 (상태, 행동, 보상)
        self.updates = self.repeats = 0                          # 적은 (상태, 행동) 수, 그 가운데 이미 있던 것

    def q_values(self, key):
        return np.array([m.estimate(key, self.k) for m in self.memories])

    def act(self, obs):
        self.key = project(self.A, obs)
        if self.rng.random() < self.epsilon:                     # 탐험: 무작위 행동
            return int(self.rng.integers(len(self.memories)))
        q = self.q_values(self.key)                              # 활용: Q^EC가 가장 큰 행동
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def observe(self, action, reward):
        self.trace.append((self.key, action, reward))

    def end_episode(self):
        R = 0.0
        for key, a, r in reversed(self.trace):                   # 판의 끝에서 처음으로 거슬러 가며
            R = r + self.gamma * R                               # R_t = r_t + γ R_{t+1}
            self.repeats += self.memories[a].update(key, R)      # 식 1
            self.updates += 1
        self.trace = []

    def memory_size(self):
        return sum(m.size for m in self.memories)


def play_episode(env, agent, learn=True):
    """rlstudy.atari.AtariEnv에서 한 판(목숨 하나)을 한다. (걸음 수, 보상 합, 마지막 info)."""
    obs, done, total, steps, info = env.reset(), False, 0.0, 0, {}
    while not done:
        a = agent.act(obs)
        obs, r, done, info = env.step(a)
        agent.observe(a, r)
        total, steps = total + r, steps + 1
    if learn:
        agent.end_episode()
    else:
        agent.trace = []
    return steps, total, info
