"""장난감 물어 오기: 1.2의 봄날의 초원길에 주인이 장난감을 하나 던져 둔 환경(1.4).

지도와 걷는 규칙은 봄날의 초원길(rlstudy.meadow, 미끄러지지 않는 4×4)과 같고, 보상만 다르다.
- 3번 칸(오른쪽 위 구석)에 장난감이 있다. 장난감 없이 3번 칸에 들어가면 장난감을 물고 보상 +1을 받는다.
  이미 물고 있으면 3번 칸은 보통 풀밭이다(장난감은 하나뿐이다).
- 주인(15번 칸)에게 닿으면 판이 끝난다. 장난감을 물고 닿으면 +2, 장난감 없이 닿으면 1.2와 같은 간식 +1.
- 구덩이(5, 7, 11, 12번 칸)에 빠지면 보상 0으로 판이 끝나고, 100걸음이 넘으면 잘린다.

장난감을 물었는지에 따라 같은 칸에서도 앞으로 받을 보상이 달라지므로, 칸 번호만으로는 마르코프 상태가 아니다.
그래서 상태를 (칸, 장난감을 물었나)의 짝으로 두고, 번호로는 s = 칸 + 16 × 물었나(0 또는 1)로 적는다(32개).
전이 표 P[s][a] = [(확률, 다음 상태, 보상, 끝났나)]가 rlstudy.frozenlake와 같은 꼴이라, value_iteration,
q_from_v, policy_evaluation과 rlstudy.meadow.walk를 그대로 쓸 수 있다.
"""
import numpy as np

from .frozenlake import MAP_4x4, MOVES

CELLS = "".join(MAP_4x4)
TOY = 3                  # 장난감이 있는 칸
TOY_REWARD = 1.0         # 장난감을 처음 물 때
OWNER_WITH_TOY = 2.0     # 장난감을 물고 주인에게 닿을 때
OWNER_WITHOUT_TOY = 1.0  # 장난감 없이 주인에게 닿을 때(1.2와 같은 간식)


def state(cell, has_toy):
    """(칸, 장난감을 물었나) → 상태 번호."""
    return cell + 16 * int(has_toy)


def cell_of(s):
    """상태 번호 → (칸, 장난감을 물었나)."""
    return s % 16, s // 16


class FetchMeadow:
    """장난감 물어 오기 환경. rlstudy.frozenlake.FrozenLake와 같은 방식(reset, step, P)으로 쓴다."""

    def __init__(self, max_steps=100, seed=0):
        self.nS, self.nA = 32, 4
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.start = state(0, False)
        self.P = {s: {a: [self._outcome(s, a)] for a in range(self.nA)} for s in range(self.nS)}

    def _outcome(self, s, a):
        c, has = cell_of(s)
        if CELLS[c] in "HG":                     # 구덩이와 주인 칸: 판이 끝난 뒤의 칸(종료 상태)
            return (1.0, s, 0.0, True)
        r, col = divmod(c, 4)
        dr, dc = MOVES[a]
        c2 = min(max(r + dr, 0), 3) * 4 + min(max(col + dc, 0), 3)   # 울타리 쪽이면 제자리
        if CELLS[c2] == "H":
            return (1.0, state(c2, has), 0.0, True)
        if CELLS[c2] == "G":
            return (1.0, state(c2, has), OWNER_WITH_TOY if has else OWNER_WITHOUT_TOY, True)
        if c2 == TOY and not has:
            return (1.0, state(c2, True), TOY_REWARD, False)
        return (1.0, state(c2, has), 0.0, False)

    def reset(self):
        self.s, self.t = self.start, 0
        return self.s

    def step(self, a):
        _, s2, r, done = self.P[self.s][a][0]
        self.s, self.t = s2, self.t + 1
        truncated = (not done) and self.t >= self.max_steps
        return s2, r, done, truncated


def follow(env, cells_actions, start_cell=0):
    """행동 목록대로 걸어 (상태, 행동, 보상, 다음 상태) 목록을 돌려준다. 손계산 문제의 판을 다시 만드는 데 쓴다."""
    s = env.reset() if start_cell == 0 else state(start_cell, False)
    env.s = s
    traj = []
    for a in cells_actions:
        _, s2, r, done = env.P[s][a][0]
        traj.append((s, a, r, s2))
        s = s2
        if done:
            break
    return traj
