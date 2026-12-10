"""강아지 간식 실험: 행동 몇 개 가운데 간식을 가장 잘 주는 것을 찾는 문제(멀티암드 밴딧, multi-armed bandit).

행동마다 간식이 나올 확률이 정해져 있고, 에이전트는 그 확률을 모른 채 골라 보며 배운다.
"""
import numpy as np


def run_bandit(probs, steps, eps, seed=0, init=0.0):
    """ε-탐욕으로 steps번 고른다. (행동별 추정값, 행동별 횟수, 매 걸음 받은 보상)을 돌려준다."""
    rng = np.random.default_rng(seed)
    k = len(probs)
    Q, N = np.full(k, float(init)), np.zeros(k)
    rewards = np.zeros(steps)
    for t in range(steps):
        if rng.random() < eps:
            a = int(rng.integers(k))
        else:
            best = np.flatnonzero(Q == Q.max())
            a = int(rng.choice(best))
        r = float(rng.random() < probs[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]          # 점진적 평균
        rewards[t] = r
    return Q, N, rewards


def average_curve(probs, steps, eps, runs=2000, seed=0):
    """여러 번 되풀이한 평균: 걸음마다 받은 평균 보상, 최선의 행동을 고른 비율."""
    best = int(np.argmax(probs))
    R, B = np.zeros(steps), np.zeros(steps)
    for i in range(runs):
        rng = np.random.default_rng(seed + i)
        k = len(probs)
        Q, N = np.zeros(k), np.zeros(k)
        for t in range(steps):
            if rng.random() < eps:
                a = int(rng.integers(k))
            else:
                b = np.flatnonzero(Q == Q.max())
                a = int(rng.choice(b))
            r = float(rng.random() < probs[a])
            N[a] += 1
            Q[a] += (r - Q[a]) / N[a]
            R[t] += r
            B[t] += a == best
    return R / runs, B / runs
