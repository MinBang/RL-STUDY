"""정책 기반 방법의 가장 단순한 꼴: 표 방식 소프트맥스 정책과 REINFORCE 갱신(1.3 14절).

가치 기반 방법(점수표 Q를 배우고 가장 큰 쪽을 고른다)과 달리, 정책 기반 방법은 행동을 고를 확률을 직접 숫자로 적고
그 숫자를 고친다. 칸 s, 행동 a마다 '선호도' θ[s, a]를 두고, 소프트맥스로 확률을 만든다.

    π_θ(a | s) = exp(θ[s, a]) / Σ_b exp(θ[s, b])

REINFORCE(Williams, 1992)는 한 판이 끝나면 걸음마다 리턴 G_t를 계산하고(몬테카를로),
그 걸음에서 고른 행동의 확률이 G_t에 비례해 커지도록 선호도를 고친다.

    θ[s_t, ·] ← θ[s_t, ·] + α · G_t · ∇ log π_θ(a_t | s_t),   ∂ log π_θ(a | s) / ∂θ[s, b] = 1[b = a] − π_θ(b | s)

교과서(서튼과 바르토)는 여기에 γ^t를 한 번 더 곱해 쓰기도 한다. 이 꾸러미는 흔히 쓰는 꼴(γ^t 없이)을 따른다.
"""
import numpy as np


def softmax_policy(theta, s):
    """칸 s에서 네 행동을 고를 확률 π_θ(· | s)."""
    z = theta[s] - theta[s].max()          # 큰 수의 exp가 넘치지 않도록 빼 둔다(확률은 같다)
    e = np.exp(z)
    return e / e.sum()


def grad_log_pi(theta, s, a):
    """∇_θ[s, ·] log π_θ(a | s) = 원-핫(a) − π_θ(· | s)."""
    g = -softmax_policy(theta, s)
    g[a] += 1.0
    return g


def reinforce_update(theta, traj, gamma=0.9, alpha=0.1):
    """한 판의 기록 traj = [(s, a, r, s2), ...]로 선호도 θ를 고친다(제자리에서 바꾸고 돌려준다)."""
    G, returns = 0.0, []
    for _, _, r, _ in reversed(traj):
        G = r + gamma * G
        returns.append(G)
    returns.reverse()
    grads = [(s, grad_log_pi(theta, s, a)) for s, a, _, _ in traj]   # 그 판을 걸을 때의 정책으로 계산한다
    for (s, g), G_t in zip(grads, returns):
        theta[s] += alpha * G_t * g
    return theta


def sample_action(theta, s, rng):
    """π_θ(· | s)의 확률대로 행동 하나를 뽑는다."""
    return int(rng.choice(len(theta[s]), p=softmax_policy(theta, s)))
