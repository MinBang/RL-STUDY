"""1.4 README의 그림과 숫자를 만드는 스크립트(미끄럽지 않은 빙판길, 결정론적 환경).

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py            # 그림 10장(CPU 4개로 2분 안팎)
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py numbers    # 본문의 숫자

숫자는 모두 rlstudy.frozenlake의 함수(run_episode, random_policy, returns_of, q_learning_episode, mc_episode,
train, episodes_to_solve, value_iteration, policy_evaluation, q_from_v)로 계산합니다. 씨앗을 고정했으므로 다시
실행해도 같은 값이 나옵니다. 손계산과 손계산을 확인하는 그림은 γ = 0.9, '몇 판 만에 길을 익히나' 실험은
옛 원고와 같은 γ = 0.99입니다. 색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
빙판길 그리기(draw_lake)는 옛 1.2의 make_figures.py에 있던 함수를 기준으로 하고, 미끄럽지 않은 길이라는 표시로
얼음 칸 위에 옅은 눈 무늬(흰 점)를 더했습니다.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, MAP_4x4, METHODS, FrozenLake, episodes_to_solve,  # noqa: E402
                                greedy_from_q, policy_evaluation, q_from_v, q_learning_episode, random_policy,
                                returns_of, run_episode, train, value_iteration)

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL_FILL = "#efefef"
DATA, DATA_MID, DATA_LIGHT, DATA_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
BLUE, BLUE_SOFT = "#0e3d7e", "#dce6f3"
CELL_FILL = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
CELL_NAME = {"S": "출발", "F": "얼음", "H": "구멍", "G": "목표"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", "#0e3d7e"])
VEC = {0: (-1, 0), 1: (0, -1), 2: (1, 0), 3: (0, 1)}  # 행동 → 그림 좌표의 방향(위가 +y)
WOOD = "#8a6a4a"  # 일지·표지판(1.3 그림 1과 같은 색)
SHORT = {0: "L", 1: "D", 2: "R", 3: "U"}

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

GAMMA_HAND = 0.9                       # 손계산(0.9의 거듭제곱)
GAMMA = 0.99                           # '몇 판 만에 길을 익히나' 실험(옛 원고와 같음)
CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]
BASE_PATH = [0, 4, 8, 9, 13, 14, 15]   # 기준 한 판(1.2~1.4가 같이 쓴다)
BASE_ACTIONS = [1, 1, 2, 1, 2, 2]      # 아래 아래 오른쪽 아래 오른쪽 오른쪽
WALK_SEEDS = {"A": 68, "B": 5211, "C": 3932}   # 몬테카를로 예측을 손으로 해 보는 무작위 세 판
PRED_SEED = 0                          # 무작위로 많이 걸어 평균 내기
REAL_SEED = 4                          # Q 표가 채워지는 실제 학습(α = 1, γ = 0.9, ε = 0.1)
SOLVE_RUNS = 200                       # '몇 판 만에'를 되풀이한 횟수


def det_env(seed=0, **kw):
    return FrozenLake(slippery=False, seed=seed, **kw)


# ------------------------------------------------------------------ 계산
def walk(seed):
    """씨앗 seed로 무작위로 걸은 한 판: (궤적, 지난 칸들(끝 칸 포함))."""
    env = det_env()
    traj = run_episode(env, random_policy, np.random.default_rng(seed))
    s_last, a_last, _ = traj[-1]
    return traj, [s for s, _, _ in traj] + [env._move(s_last, a_last)]


def first_visit_returns(traj, gamma=GAMMA_HAND):
    """칸마다 그 판에서 처음 지난 걸음의 리턴: {칸: (걸음 번호 t, G_t)}."""
    out = {}
    for t, ((s, _, _), g) in enumerate(zip(traj, returns_of(traj, gamma))):
        out.setdefault(s, (t, g))
    return out


def hand_mc_table():
    """세 판의 첫 방문 리턴과 칸마다의 평균."""
    walks = {k: walk(sd) for k, sd in WALK_SEEDS.items()}
    fv = {k: first_visit_returns(tr) for k, (tr, _) in walks.items()}
    cells = sorted(set().union(*[set(d) for d in fv.values()]))
    avg = {s: np.mean([fv[k][s][1] for k in fv if s in fv[k]]) for s in cells}
    return walks, fv, avg


def random_value():
    """1.3의 정책 평가: 무작위 정책의 가치(γ = 0.9)."""
    return policy_evaluation(det_env(), np.full((16, 4), 0.25), GAMMA_HAND)


def mc_prediction(seed=PRED_SEED, checkpoints=(1000, 100_000)):
    """무작위로 걸으며 칸마다 첫 방문 리턴을 평균 낸다(몬테카를로 예측, γ = 0.9). {판 수: (평균, 모은 개수)}."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    total, count, out = np.zeros(16), np.zeros(16), {}
    for ep in range(1, max(checkpoints) + 1):
        for s, (_, g) in first_visit_returns(run_episode(env, random_policy, rng)).items():
            total[s] += g
            count[s] += 1
        if ep in checkpoints:
            out[ep] = (np.divide(total, count, out=np.zeros(16), where=count > 0), count.copy())
    return out


def optimal_hand():
    """1.3의 가치 반복(γ = 0.9): V*, Q*."""
    V, Q, _ = value_iteration(det_env(), GAMMA_HAND)
    return V, Q


def q_along_base(passes, alpha=1.0, gamma=GAMMA_HAND):
    """기준 한 판의 길을 passes번 그대로 걸었을 때 Q-학습의 표."""
    Q = np.zeros((16, 4))
    for _ in range(passes):
        for s, a, s2 in zip(BASE_PATH[:-1], BASE_ACTIONS, BASE_PATH[1:]):
            done = CELLS[s2] in "HG"
            target = float(CELLS[s2] == "G") + (0.0 if done else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
    return Q


def mc_along_base():
    """기준 한 판을 한 번 걸은 뒤 몬테카를로의 표(첫 방문, 평균 = 리턴 하나)."""
    Q = np.zeros((16, 4))
    traj = [(s, a, float(i == 5)) for i, (s, a) in enumerate(zip(BASE_PATH[:-1], BASE_ACTIONS))]
    for (s, a, _), g in zip(traj, returns_of(traj, GAMMA_HAND)):
        Q[s, a] = g
    return Q


def real_q_run(seed=REAL_SEED, episodes=10_000, keep=(106, 581, 2249, 10_000)):
    """실제 Q-학습(α = 1, γ = 0.9, ε = 0.1). 판마다 바뀐 칸을 적고, keep의 판에서 표를 찍어 둔다.
    돌려주는 값: (바뀐 기록 [(판, 성공?, 걸음 수, 궤적, [(s, a, 전 값, 새 값)])], {판: Q}, Q == Q*가 된 판)."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    _, Qs = optimal_hand()
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    log, snaps, equal_at = [], {}, None
    for ep in range(1, episodes + 1):
        before = Q.copy()
        traj = q_learning_episode(env, Q, N, rng, gamma=GAMMA_HAND, alpha=1.0)
        changed = [(int(s), int(a), before[s, a], Q[s, a]) for s, a in np.argwhere(np.abs(Q - before) > 1e-12)]
        if changed:
            log.append((ep, traj[-1][2] == 1.0, len(traj), traj, changed))
        if ep in keep:
            snaps[ep] = Q.copy()
        if equal_at is None and np.allclose(Q, Qs, atol=1e-12):
            equal_at = ep
    return log, snaps, equal_at


def first_snapshots(log, k=8):
    """처음으로 표가 바뀐 판부터 k번: [(판, 성공?, 걸음 수, 궤적, 바뀐 칸, 그 판 뒤의 표)]."""
    Q = np.zeros((16, 4))
    out = []
    for ep, ok, n, traj, changed in log[:k]:
        for s, a, _, new in changed:
            Q[s, a] = new
        out.append((ep, ok, n, traj, changed, Q.copy()))
    return out


def on_off_policy(seed=REAL_SEED, episodes=10_000):
    """γ = 0.9로 1만 판 배운 Q-학습(α = 1)과 몬테카를로의 표, 그리고 몬테카를로가 실제로 따른 ε-탐욕 정책의
    행동 가치 Q^ε(1.3의 정책 평가로 계산). 돌려주는 값: (Q-학습의 Q, 몬테카를로의 Q, V^ε, Q^ε)."""
    Qq, _ = train(det_env(seed), "q", episodes, seed=seed, gamma=GAMMA_HAND, alpha=1.0)
    Qm, _ = train(det_env(seed), "mc", episodes, seed=seed, gamma=GAMMA_HAND)
    probs = np.full((16, 4), 0.1 / 4)
    probs[np.arange(16), Qm.argmax(1)] += 0.9
    Ve = policy_evaluation(det_env(), probs, GAMMA_HAND)
    return Qq, Qm, Ve, q_from_v(det_env(), Ve, GAMMA_HAND)


def random_first_successes(runs=2000):
    """무작위로 걸어 처음 성공할 때까지 걸린 판 수(환경과 난수를 이어 쓰며 runs번 되풀이). 1.2와 같은 계산."""
    env, rng = det_env(0), np.random.default_rng(0)
    out = []
    for _ in range(runs):
        n = 1
        while run_episode(env, random_policy, rng)[-1][2] != 1.0:
            n += 1
        out.append(n)
    return np.array(out)


def solve_trace(method, seed, max_episodes=2000, checks=10, **kw):
    """rlstudy.frozenlake.episodes_to_solve와 똑같은 계산(같은 난수를 같은 순서로 쓴다)을 하면서,
    학습 중에 처음 성공한 판의 번호도 함께 돌려준다: (길을 익힌 판, 처음 성공한 판)."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    Q, N = np.zeros((env.nS, env.nA)), np.zeros((env.nS, env.nA))
    first = None
    for ep in range(1, max_episodes + 1):
        traj = METHODS[method](env, Q, N, rng, **kw)
        if first is None and traj[-1][2] == 1.0:
            first = ep
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(checks)):
            return ep, first
    return None, first


def _solve_job(args):
    name, method, kw = args
    res = np.array([solve_trace(method, s, **kw) for s in range(SOLVE_RUNS)], dtype=float)
    ref = [episodes_to_solve(det_env(s), method, seed=s, **kw) for s in range(SOLVE_RUNS)]
    assert np.array_equal(res[:, 0], np.array(ref, dtype=float)), "episodes_to_solve와 다르다"
    return name, res[:, 0], res[:, 1]


def solve_all():
    """'몇 판 만에 길을 익히나'(γ = 0.99, ε = 0.1): 몬테카를로, Q-학습 α = 0.1, Q-학습 α = 1."""
    jobs = [("mc", "mc", {}), ("q", "q", {}), ("q1", "q", {"alpha": 1.0})]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_solve_job, jobs))
    return {name: (solved, first) for name, solved, first in res}


def mc_right_after_first_success(seed=0):
    """씨앗 seed의 몬테카를로(γ = 0.99)가 처음 성공한 직후: (판 번호, 그 판의 궤적, Q[S], N[S])."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    for ep in range(1, 2001):
        traj = METHODS["mc"](env, Q, N, rng)
        if traj[-1][2] == 1.0:
            return ep, traj, Q[0].copy(), N[0].copy()
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(10)):
            return None


def stuck_after_first_success():
    """200번 가운데, 몬테카를로가 처음 성공한 직후의 탐욕 정책(가장 큰 값 하나)이 목표에 닿는 횟수와
    출발 칸에서 벽 쪽 행동(왼쪽·위)을 골라 제자리걸음하는 횟수."""
    env0 = det_env()
    reach = stuck_at_start = 0
    for seed in range(SOLVE_RUNS):
        env, rng = det_env(seed), np.random.default_rng(seed)
        Q, N = np.zeros((16, 4)), np.zeros((16, 4))
        for _ in range(2000):
            traj = METHODS["mc"](env, Q, N, rng)
            if traj[-1][2] == 1.0:
                s, seen = 0, set()
                while CELLS[s] not in "HG" and s not in seen:
                    seen.add(s)
                    s = env0._move(s, int(np.argmax(Q[s])))
                reach += CELLS[s] == "G"
                stuck_at_start += int(np.argmax(Q[0])) in (0, 3)
                break
            pol = greedy_from_q(Q)
            if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(10)):
                break
    return reach, stuck_at_start


# ------------------------------------------------------------------ 그리기 도구
HORIZONTAL = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
              else {"vert": False})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.35, **kw)


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


SNOW = [(0.18, 0.30), (0.34, 0.62), (0.62, 0.20), (0.80, 0.52), (0.52, 0.86), (0.86, 0.84), (0.14, 0.80)]


def snow(ax, x, y, size, s):
    """미끄럽지 않은 길의 표시: 얼음 칸 위의 옅은 눈 무늬(흰 점)."""
    k = s % 3
    for i, (u, v) in enumerate(SNOW):
        if (i + k) % 3 == 2:
            continue
        ax.add_patch(Circle((x + u * size, y + v * size), 0.028 * size, fc="white", ec="none", alpha=0.95, zorder=1))


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, letters=True, names=True, numbers=True, fs_letter=17, fs_name=9.5,
              with_snow=True, name_corner=False, name_cells="SFHG"):
    """4×4 빙판길(옛 1.2의 그림과 같은 모양). 칸 (r, c)는 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다."""
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        ax.add_patch(Rectangle((x, y), size, size, fc=CELL_FILL[ch], ec="white", lw=2.5 * min(size, 1) ** 0.5))
        if with_snow and ch in "SF":
            snow(ax, x, y, size, s)
        txt = "white" if ch in "HG" else INK
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=8.5,
                    color="#d0d0d0" if ch == "H" else ("white" if ch == "G" else INK_2), zorder=3)
        if letters:
            ax.text(x + 0.5 * size, y + (0.56 if names else 0.5) * size, ch, ha="center", va="center",
                    fontsize=fs_letter, color=txt, weight="bold", zorder=3)
        if names and ch in name_cells:
            if name_corner:  # 길 화살표(칸 가운데를 지난다)와 겹치지 않게 오른쪽 아래 구석에
                ax.text(x + 0.93 * size, y + 0.07 * size, CELL_NAME[ch], ha="right", va="bottom", fontsize=fs_name,
                        color=txt, zorder=3)
            else:
                ax.text(x + 0.5 * size, y + 0.22 * size, CELL_NAME[ch], ha="center", va="center", fontsize=fs_name,
                        color=txt, zorder=3)
    ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6))


def walker(ax, xy, r=0.13):
    """보리(보라 점)."""
    ax.add_patch(Circle(xy, r, fc=DATA, ec="white", lw=1.2, zorder=6))


def lake_axes(ax, pad=0.05):
    ax.set_xlim(-pad, 4 + pad)
    ax.set_ylim(-pad, 4 + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def terminal_tile(ax, s, x, y, small=False):
    """구멍·목표 칸(1.3의 그림과 같은 모양): 이름만 가운데에, 칸 번호는 왼쪽 위에."""
    ch = CELLS[s]
    ax.add_patch(Rectangle((x, y), 1, 1, fc=CELL_FILL[ch], ec="white", lw=2.0))
    ax.text(x + 0.5, y + 0.5, CELL_NAME[ch], ha="center", va="center", fontsize=10.5 if small else 11.5,
            color="white", weight="bold" if ch == "G" else "normal")
    ax.text(x + 0.07, y + 0.93, str(s), ha="left", va="top", fontsize=7.5, color="#d0d0d0" if ch == "H" else "white")


def draw_values(ax, values, vmax=1.0, fmt="{:.3f}", show=None, actions=None, value_fs=10.5, arrow_cols=None):
    """칸마다의 값을 파랑 진하기로 칠한 빙판길. show[s]가 False인 칸은 '—'로 비워 둔다."""
    lake_axes(ax)
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = c, 3 - r
        if ch in "HG":
            terminal_tile(ax, s, x, y)
            continue
        visible = show is None or show[s]
        frac = min(values[s] / vmax, 1.0) if visible else 0.0
        ax.add_patch(Rectangle((x, y), 1, 1, fc=VALUE_CMAP(frac) if visible else CELL_FILL[ch], ec="white", lw=2.0))
        dark = frac > 0.55
        ax.text(x + 0.07, y + 0.93, str(s), ha="left", va="top", fontsize=7.5, color="#d0d0d0" if dark else INK_2)
        if ch == "S":
            ax.text(x + 0.93, y + 0.93, "출발", ha="right", va="top", fontsize=7.5, color="#d0d0d0" if dark else INK_2)
        ty = y + (0.62 if actions is not None else 0.5)
        ax.text(x + 0.5, ty, fmt.format(values[s]) if visible else "—", ha="center", va="center", fontsize=value_fs,
                color="white" if dark else (INK if visible else INK_3))
        if actions is not None and visible:
            dx, dy = VEC[int(actions[s])]
            col = arrow_cols[s] if arrow_cols is not None else ("white" if dark else DATA)
            cy = y + 0.27
            arrow(ax, (x + 0.5 - 0.16 * dx, cy - 0.16 * dy), (x + 0.5 + 0.16 * dx, cy + 0.16 * dy), color=col,
                  lw=2.0, ms=12)
    ax.add_patch(Rectangle((0, 0), 4, 4, fill=False, ec=INK_2, lw=1.4))


# 칸을 네 삼각형으로 나눈 Q 표: 행동마다 (삼각형 꼭짓점, 글자 자리)
TRI = {0: ([(0, 0), (0, 1), (0.5, 0.5)], (0.2, 0.5)),
       1: ([(0, 0), (1, 0), (0.5, 0.5)], (0.5, 0.18)),
       2: ([(1, 0), (1, 1), (0.5, 0.5)], (0.8, 0.5)),
       3: ([(0, 1), (1, 1), (0.5, 0.5)], (0.5, 0.82))}


def qfmt(v, short=False):
    """Q 값 글자: 손계산 그림은 0.9의 거듭제곱을 그대로(0.59049), 칸이 빽빽한 그림은 1.3처럼 셋째 자리까지(0.590)."""
    if v == 0:
        return "0"
    if short:
        return f"{v:.3f}"
    return f"{v:.5f}".rstrip("0").rstrip(".")


def draw_qtable(ax, Q, vmax=1.0, highlight=(), fs=7.2, zeros=True, short=False):
    """Q 표 그림(1.3의 Q* 그림과 같은 모양): 얼음 칸 하나를 왼쪽·아래·오른쪽·위 네 삼각형으로 나눠, 행동마다의 Q를
    파랑 진하기와 숫자로 적는다. 칸 번호는 가운데 흰 동그라미에. highlight의 (칸, 행동)은 보라 테두리로 표시한다."""
    lake_axes(ax)
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = c, 3 - r
        if ch in "HG":
            terminal_tile(ax, s, x, y, small=True)
            continue
        for a, (pts, (tx, ty)) in TRI.items():
            v = Q[s, a]
            frac = min(v / vmax, 1.0)
            ax.add_patch(Polygon([(x + u, y + w) for u, w in pts], closed=True, fc=VALUE_CMAP(frac),
                                 ec="#d3dbe6" if v == 0 else "white", lw=0.9))
            if v != 0 or zeros:
                ax.text(x + tx, y + ty, qfmt(v, short), ha="center", va="center",
                        fontsize=fs if v != 0 else fs - 0.6,
                        color="white" if frac > 0.55 else (INK if v != 0 else INK_3),
                        weight="bold" if v != 0 else "normal", zorder=4)
        ax.add_patch(Circle((x + 0.5, y + 0.5), 0.09, fc="white", ec="#c8c8c8", lw=0.8, zorder=8))
        ax.text(x + 0.5, y + 0.5, str(s), ha="center", va="center", fontsize=6.3, color=INK_2, zorder=9)
    for s, a in highlight:
        r, c = divmod(s, 4)
        pts, _ = TRI[a]
        ax.add_patch(Polygon([(c + u, 3 - r + w) for u, w in pts], closed=True, fill=False, ec=DATA, lw=2.6,
                             zorder=6))
    ax.add_patch(Rectangle((0, 0), 4, 4, fill=False, ec=INK_2, lw=1.4, zorder=7))


def colorbar(fig, ax, vmax, label, shrink=1.0):
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02, shrink=shrink)
    cb.set_label(label, color=INK_2)
    cb.outline.set_edgecolor("#c8c8c8")
    return cb


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def path_arrows(ax, states, color=DATA, lw=1.8, ms=11, x0=0.0, y0=0.0, size=1.0, bump_r=0.17):
    """지난 칸들을 화살표로 잇는다. 벽에 막혀 제자리인 걸음은 그 칸의 벽 쪽에 작은 고리로 그린다."""
    for i, (s, s2) in enumerate(zip(states[:-1], states[1:])):
        if s == s2:
            continue
        arrow(ax, center(s, x0, y0, size), center(s2, x0, y0, size), color=color, lw=lw, ms=ms, shrinkA=5,
              shrinkB=5, zorder=5)


def bump(ax, s, a, color=DATA, size=1.0, x0=0.0, y0=0.0):
    """칸 s에서 행동 a로 벽에 부딪혀 제자리: 칸 가운데 조금 옆에서 벽까지 짧은 선, 끝에 막대."""
    cx, cy = center(s, x0, y0, size)
    dx, dy = VEC[a]
    px, py = abs(dy), abs(dx)  # 벽과 나란한 방향(왼쪽·아래로 비킨다)
    start = (cx - 0.17 * px * size + 0.08 * dx * size, cy - 0.17 * py * size + 0.08 * dy * size)
    end = (cx - 0.17 * px * size + 0.47 * dx * size, cy - 0.17 * py * size + 0.47 * dy * size)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-[, widthB=0.55, lengthB=0.0", mutation_scale=10,
                                 color=color, lw=1.6, ls=(0, (2, 1.5)), zorder=5))


# ------------------------------------------------------------------ 그림
def fig01_walk_diary():
    """비유: 지도 없이 빙판길을 걸으며 쓰는 보리의 산책 일지. 몬테카를로(다 걸은 뒤 정리) 대 Q-학습(한 걸음마다)."""
    fig, ax = plt.subplots(figsize=(13.6, 5.9))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(-0.45, 5.05)
    ax.set_aspect("equal")
    ax.axis("off")
    w, y0 = 0.8, 0.75

    def diary(x, width, title, foot):
        box(ax, x, 0.45, width, 3.75, fc="#fbfaf6", ec=WOOD, lw=1.3, r=0.05)
        ax.text(x + width / 2, 3.88, title, ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(x + width / 2, 0.75, foot, ha="center", va="center", fontsize=8.8, color=INK_2, linespacing=1.3)

    # 왼쪽: 몬테카를로
    x0 = 0.25
    draw_lake(ax, x0, y0, w, letters=False, names=False, numbers=True)
    for s, name in ((5, "구멍"), (7, "구멍"), (11, "구멍"), (12, "구멍")):
        cx, cy = center(s, x0, y0, w)
        ax.text(cx, cy, name, ha="center", va="center", fontsize=8, color="white")
    gx, gy = center(15, x0, y0, w)
    ax.text(gx, gy - 0.2, "간식", ha="center", va="center", fontsize=8.5, color="white", weight="bold")
    path_arrows(ax, BASE_PATH, x0=x0, y0=y0, size=w, ms=10)
    walker(ax, (gx, gy + 0.12), r=0.12)
    ax.text(x0 + 2 * w, y0 - 0.14, "다 건넜다! 돌아보며 한꺼번에 적는다", ha="center", va="top", fontsize=9.5, color=DATA,
            weight="bold")
    dx0 = 4.0
    diary(dx0, 2.55, "산책 일지 (몬테카를로)", "칸과 방향마다 '그 뒤 받은 리턴'을\n전에 적은 값과 평균")
    G = returns_of([(s, a, float(i == 5)) for i, (s, a) in enumerate(zip(BASE_PATH[:-1], BASE_ACTIONS))],
                   GAMMA_HAND)
    for i, (s, a, g) in enumerate(zip(BASE_PATH[:-1], BASE_ACTIONS, G)):
        name = "출발 칸" if s == 0 else f"{s}번 칸"
        ax.text(dx0 + 0.18, 3.42 - 0.38 * i, f"{name}, {ACTIONS[a]}", ha="left", va="center", fontsize=9.5,
                color=INK)
        ax.text(dx0 + 2.38, 3.42 - 0.38 * i, f"{g:.2f}", ha="right", va="center", fontsize=9.5, color=DATA,
                weight="bold")
    arrow(ax, (x0 + 4 * w + 0.05, y0 + 1.6), (dx0 - 0.06, y0 + 1.6), color=WOOD, lw=1.3, ms=11)
    ax.text(3.35, 4.75, "몬테카를로: 한 판을 다 걸은 뒤에 일지를 정리한다", ha="center", va="center", fontsize=12,
            color=INK, weight="bold")

    # 오른쪽: Q-학습
    x0 = 7.25
    draw_lake(ax, x0, y0, w, letters=False, names=False, numbers=True)
    for s in (5, 7, 11, 12):
        cx, cy = center(s, x0, y0, w)
        ax.text(cx, cy, "구멍", ha="center", va="center", fontsize=8, color="white")
    gx, gy = center(15, x0, y0, w)
    ax.text(gx, gy - 0.2, "간식", ha="center", va="center", fontsize=8.5, color="white", weight="bold")
    path_arrows(ax, BASE_PATH[:5], x0=x0, y0=y0, size=w, ms=10, color=DATA_LIGHT)
    c13, c14 = center(13, x0, y0, w), center(14, x0, y0, w)
    arrow(ax, c13, (c14[0] - 0.12, c14[1]), color=DATA, lw=2.6, ms=13, shrinkA=6, shrinkB=1, zorder=5)
    walker(ax, (c14[0] - 0.02, c14[1]), r=0.12)
    bx, by = c14[0] + 0.12, c14[1] + 0.26
    box(ax, bx - 0.17, by - 0.1, 0.34, 0.2, "1", fc="white", ec=WOOD, fs=8.5, lw=1.2, r=0.03)
    ax.text(x0 + 2 * w, y0 - 0.14, "14번 칸에 닿자, 14번 칸의 가장 큰 값(1)을 본다", ha="center", va="top",
            fontsize=9.5, color=WOOD, weight="bold")
    dx0 = 10.95
    diary(dx0, 2.6, "산책 일지 (Q-학습)", "한 걸음마다\n바로 고쳐 적는다")
    lines = [("13번 칸, 오른쪽", INK, "bold"), ("전에 적은 값  0", INK_2, "normal"),
             ("14번 칸의 가장 큰 값 1을 보고", INK_2, "normal"), ("0 + 0.9 × 1 = 0.9", INK, "normal"),
             ("그대로 덮어쓴다(α = 1)", INK, "normal"), ("→  0.9", DATA, "bold")]
    for i, (t, col, wt) in enumerate(lines):
        ax.text(dx0 + 1.3, 3.42 - 0.38 * i, t, ha="center", va="center", fontsize=9.3, color=col, weight=wt)
    arrow(ax, (x0 + 4 * w + 0.05, y0 + 1.6), (dx0 - 0.06, y0 + 1.6), color=WOOD, lw=1.3, ms=11)
    ax.text(10.4, 4.75, "Q-학습: 한 걸음마다 다음 칸의 값을 보고 고쳐 적는다", ha="center", va="center", fontsize=12,
            color=INK, weight="bold")
    ax.plot([6.95, 6.95], [0.05, 4.5], color="#dddddd", lw=1.0)
    ax.text(6.8, -0.25, "보리에게는 지도가 없다. 직접 걸어 보며 칸과 방향마다 '앞으로 얼마나 잘 될까'(Q)를 일지에 적는다. "
            "보라 점이 보리, 흰 점은 얼음을 덮은 눈.", ha="center", va="center", fontsize=10.2, color=INK)
    save(fig, "fig01_walk_diary.png")


def fig02_three_walks(walks, fv):
    """무작위로 걸은 세 판과, 칸마다 처음 지난 걸음의 리턴(γ = 0.9)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.3), gridspec_kw={"wspace": 0.08})
    titles = {"A": "판 A", "B": "판 B", "C": "판 C"}
    for ax, k in zip(axes, "ABC"):
        traj, states = walks[k]
        lake_axes(ax, pad=0.08)
        draw_lake(ax, letters=False, names=True, numbers=True, fs_name=8.5, name_corner=True, name_cells="SHG")
        path_arrows(ax, states)
        for (s, a, _), s2 in zip(traj, states[1:]):
            if s == s2:
                bump(ax, s, a)
        end = states[-1]
        ok = CELLS[end] == "G"
        ex, ey = center(end)
        if not ok:
            ax.text(ex, ey + 0.08, "×", ha="center", va="center", fontsize=26, color=ACCENT, weight="bold", zorder=6)
        for s, (t, g) in fv[k].items():
            x, y = s % 4, 3 - s // 4
            ax.text(x + 0.95, y + 0.94, f"{g:.3f}" if g else "0", ha="right", va="top", fontsize=9.2,
                    color=DATA if g else INK_2, weight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=DATA if g else "#c8c8c8", lw=0.8))
        n = len(traj)
        res = "목표에 닿음(보상 1)" if ok else f"{end}번 구멍에 빠짐(보상 0)"
        acts = " ".join(ACTIONS[a] for _, a, _ in traj)
        ax.set_title(f"{titles[k]} (씨앗 {WALK_SEEDS[k]}): {n}걸음, {res}", fontsize=11, pad=22, color=INK)
        ax.text(2, 4.17, acts, ha="center", va="bottom", fontsize=8.3, color=INK_2)
    fig.text(0.5, 0.1, "보라 화살표: 보리가 지난 길. 벽까지 가는 짧은 점선: 벽에 부딪혀 제자리. 칸 오른쪽 위 숫자: 그 판에서 그 칸을 처음 지난 걸음의 "
             "리턴($\\gamma$ = 0.9). 다시 지난 걸음은 세지 않는다(첫 방문)", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig02_three_walks.png")


def fig03_mc_prediction(avg3, preds, Vr):
    """세 판의 평균 → 1,000판 → 10만 판 → 1.3의 정책 평가로 계산한 참값."""
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.6), gridspec_kw={"wspace": 0.07})
    v3, show3 = np.zeros(16), np.zeros(16, bool)
    for s, v in avg3.items():
        v3[s], show3[s] = v, True
    panels = [("손으로 평균 낸 세 판(그림 2)", v3, show3)]
    for n, (vals, cnt) in preds.items():
        panels.append((f"무작위로 {'10만 판' if n == 100_000 else f'{n:,}판'} 걸은 평균", vals, cnt > 0))
    panels.append(("1.3의 정책 평가(참값)", Vr, None))
    for ax, (title, vals, show) in zip(axes, panels):
        draw_values(ax, vals, vmax=1.0, fmt="{:.4f}", show=show, value_fs=10)
        ax.set_title(title, fontsize=11, pad=6)
    colorbar(fig, axes, 1.0, "무작위 정책의 가치 $V(s)$ ($\\gamma$ = 0.9)", shrink=0.85)
    fig.text(0.45, 0.06, "칸의 숫자: 그 칸을 처음 지난 걸음의 리턴을 모아 낸 평균. '—'는 아직 한 번도 지나지 않은 칸. "
             f"1,000판과 10만 판은 씨앗 {PRED_SEED}", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig03_mc_prediction.png")


def fig04_gpi_sampled():
    """평가 ↔ 개선의 고리(GPI). 1.3은 지도로 계산했고, 이 장의 두 방법은 해 본 판으로 어림한다."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), gridspec_kw={"wspace": 0.12})
    panels = [
        ("1.3 지도로 계산하기", "정책 반복,\n가치 반복",
         "평가\n벨만 방정식에\n지도(전이 규칙)를\n넣어 계산", "개선\n탐욕\n$\\mathrm{argmax}_a\\, Q(s,a)$", INK_2,
         "지도가 필요하다"),
        ("몬테카를로 제어", "한 판이\n끝날 때마다",
         "평가\n겪은 리턴을\n평균 내어\n$Q \\approx Q^{\\pi}$", "개선\nε-탐욕\n(대개 탐욕,\n가끔 무작위)", DATA,
         "지도 없이, 걸어 본 판만으로"),
        ("Q-학습", "한 걸음마다",
         "평가\n$r + \\gamma\\, \\max\\, Q(s',\\cdot)$\n쪽으로 고친다\n(탐욕 정책의 가치)", "개선\nε-탐욕\n(대개 탐욕,\n가끔 무작위)",
         DATA, "지도 없이, 걸어 본 걸음만으로"),
    ]
    for ax, (title, sub, ev, im, col, foot) in zip(axes, panels):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        box(ax, 3.2, 5.7, 3.6, 1.0, "정책 $\\pi$", fc=DATA_SOFT, ec=DATA, fs=11.5)
        box(ax, 3.2, 1.4, 3.6, 1.2, "행동 가치 $Q$\n(칸·방향마다의 표)", fc=BLUE_SOFT, ec=BLUE, fs=10.5)
        ax.add_patch(FancyArrowPatch((6.3, 5.62), (6.3, 2.68), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                     mutation_scale=16, color=col, lw=1.8))
        ax.add_patch(FancyArrowPatch((3.7, 2.68), (3.7, 5.62), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                     mutation_scale=16, color=col, lw=1.8))
        ax.text(8.8, 4.15, ev, ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.35)
        ax.text(1.5, 4.15, im, ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.35)
        ax.text(5.0, 7.5, title, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
        ax.text(5.0, 4.15, sub, ha="center", va="center", fontsize=10, color=col, weight="bold", linespacing=1.3)
        ax.text(5.0, 0.55, foot, ha="center", va="center", fontsize=10, color=col)
    save(fig, "fig04_gpi_sampled.png")


def fig05_mc_vs_td_target():
    """같은 기준 한 판에서 4번 칸의 값을 고칠 때, 몬테카를로의 목표와 시간차 학습의 목표."""
    fig, ax = plt.subplots(figsize=(13.4, 4.9))
    ax.set_xlim(-0.3, 13.3)
    ax.set_ylim(-0.4, 4.6)
    ax.axis("off")
    xs = [0.6 + 2.0 * i for i in range(7)]
    y = 2.1
    for i, (x, s) in enumerate(zip(xs, BASE_PATH)):
        ch = CELLS[s]
        fc = CELL_FILL[ch] if ch != "S" else NEUTRAL_FILL
        ec = DATA if s == 4 else ("white" if ch == "G" else "#b8c6d6")
        ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.45), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=fc, ec=ec, lw=2.6 if s == 4 else 1.2))
        label = {0: "0\n출발", 15: "15\n목표"}.get(s, f"{s}")
        ax.text(x, y, label, ha="center", va="center", fontsize=11, color="white" if ch == "G" else INK,
                weight="bold", linespacing=1.15)
        ax.text(x, y - 0.62, f"$s_{i}$", ha="center", va="center", fontsize=10, color=INK_2)
    for i, (x, a) in enumerate(zip(xs[:-1], BASE_ACTIONS)):
        arrow(ax, (x + 0.5, y), (xs[i + 1] - 0.5, y), color=INK_2, lw=1.3, ms=11)
        r = 1 if i == 5 else 0
        ax.text((x + xs[i + 1]) / 2, y + 0.2, ACTIONS[a], ha="center", va="bottom", fontsize=9, color=INK_2)
        ax.text((x + xs[i + 1]) / 2, y - 0.2, f"$r_{i}$ = {r}", ha="center", va="top", fontsize=9,
                color=GOOD if r else INK_2, weight="bold" if r else "normal")
    # 몬테카를로 목표(위)
    top = 3.25
    ax.plot([xs[1], xs[1], xs[6], xs[6]], [y + 0.55, top, top, y + 0.55], color=DATA, lw=1.6)
    ax.text((xs[1] + xs[6]) / 2, top + 0.12, "몬테카를로의 목표: 4번 칸부터 판이 끝날 때까지 실제로 받은 리턴\n"
            "$G_1$ = 0 + 0.9×0 + 0.81×0 + 0.729×0 + 0.6561×1 = 0.6561   →  판이 끝나야 안다",
            ha="center", va="bottom", fontsize=10.2, color=DATA, linespacing=1.45)
    # 시간차 목표(아래)
    bot = 0.85
    ax.plot([xs[1], xs[1], xs[2], xs[2]], [y - 0.85, bot, bot, y - 0.85], color=BLUE, lw=1.6)
    ax.text(xs[1] - 0.3, bot - 0.15, "시간차 학습의 목표: 한 걸음의 보상 + 할인한 8번 칸의 추정값\n"
            "$r_1 + \\gamma\\, V(8)$ = 0 + 0.9 × (일지에 적어 둔 8번 칸의 값)   →  한 걸음 뒤에 바로 안다",
            ha="left", va="top", fontsize=10.2, color=BLUE, linespacing=1.45)
    ax.text(xs[0] - 0.55, 4.45, "기준 한 판($\\gamma$ = 0.9)에서 4번 칸의 값을 고치려 할 때", ha="left", va="center",
            fontsize=11.5, color=INK, weight="bold")
    save(fig, "fig05_mc_vs_td_target.png")


def fig06_q_table_by_hand(snaps):
    """실제 학습(씨앗 4, α = 1, γ = 0.9)에서 Q 표가 처음 바뀐 여덟 판. 판마다 한 칸씩 거꾸로 번진다."""
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 8.9), gridspec_kw={"wspace": 0.06, "hspace": 0.3})
    for ax, (ep, ok, n, traj, changed, Q) in zip(axes.flat, snaps):
        hl = [(s, a) for s, a, _, _ in changed]
        draw_qtable(ax, Q, highlight=hl, zeros=False, fs=6.5)   # 0.59049·0.729가 삼각형 테두리에 닿지 않게
        s, a, old, new = changed[0]
        res = "성공" if ok else "구멍에 빠짐"
        ax.set_title(f"판 {ep} ({n}걸음, {res})", fontsize=11.2, pad=20, color=INK if ok else ACCENT)
        s2 = det_env()._move(s, a)
        if CELLS[s2] == "G":
            calc = f"Q({s}, {ACTIONS[a]}) = 1 + 0 = 1"
        else:
            calc = f"Q({s}, {ACTIONS[a]}) = 0 + 0.9 × {qfmt(round(new / GAMMA_HAND, 10))} = {qfmt(new)}"
        ax.text(2, 4.08, calc, ha="center", va="bottom", fontsize=9.6, color=DATA, weight="bold")
    fig.text(0.5, 0.075, "칸 하나를 네 삼각형(왼쪽·아래·오른쪽·위)으로 나눈 Q 표(가운데 동그라미는 칸 번호). 숫자가 없는 삼각형은 0. 보라 테두리는 그 판에서 바뀐 칸. "
             "그 사이의 판들에서는 아무 칸도 바뀌지 않았다", ha="center", fontsize=9.8, color=INK_2)
    save(fig, "fig06_q_table_by_hand.png")


def fig07_mc_vs_q_one_pass(Qs):
    """기준 한 판을 한 번 걸은 뒤: 몬테카를로는 길 전체, Q-학습은 목표 바로 앞 한 칸. 오른쪽은 1.3의 Q*."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.3), gridspec_kw={"wspace": 0.07})
    base = list(zip(BASE_PATH[:-1], BASE_ACTIONS))
    panels = [("몬테카를로: 기준 한 판을 한 번 걸은 뒤", mc_along_base(), base, False),
              ("Q-학습(α = 1): 같은 한 판을 한 번 걸은 뒤", q_along_base(1), [(14, 2)], False),
              ("1.3에서 계산한 $Q^*$ ($\\gamma$ = 0.9)", Qs, [], True)]
    for ax, (title, Q, hl, zeros) in zip(axes, panels):
        draw_qtable(ax, Q, highlight=hl, zeros=zeros, fs=6.8, short=True)
        ax.set_title(title, fontsize=11.2, pad=6)
    fig.text(0.5, 0.07, "보라 테두리: 한 판을 걸은 뒤 숫자가 적힌 칸. 몬테카를로가 한 판 만에 적은 여섯 칸은 오른쪽 $Q^*$의 같은 칸과 "
             "숫자가 똑같다(0.59049, 0.6561, 0.729, 0.81, 0.9, 1을 1.3의 그림 9처럼 셋째 자리까지 적었다)", ha="center", fontsize=9.8, color=INK_2)
    save(fig, "fig07_mc_vs_q_one_pass.png")


def fig08_q_fills_up(snaps, equal_at):
    """실제 학습(씨앗 4)을 더 이어 가면: 길 위는 금방, 길에서 먼 칸은 탐험으로 천천히 채워져 Q*와 같아진다."""
    eps = sorted(snaps)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.3), gridspec_kw={"wspace": 0.07})
    _, Qs = optimal_hand()
    for ax, ep in zip(axes, eps):
        Q = snaps[ep]
        same = int(np.isclose(Q, Qs, atol=1e-12).sum())
        draw_qtable(ax, Q, zeros=False, fs=6.8, short=True)
        note = " (모두 같다)" if ep == equal_at else ""
        ax.set_title(f"판 {ep:,}: $Q^*$와 같은 칸 {same}/64{note}", fontsize=11, pad=6)
    fig.text(0.5, 0.07, f"씨앗 {REAL_SEED}, α = 1, $\\gamma$ = 0.9, ε = 0.1. 0인 칸은 숫자를 비웠다(구멍으로 가는 행동은 $Q^*$도 0). "
             "길에서 먼 2·3번 칸은 탐험으로 가끔 들를 때만 고쳐진다", ha="center", fontsize=9.8, color=INK_2)
    save(fig, "fig08_q_fills_up.png")


def fig09_on_off_policy(V, Qq, Qm, Qe):
    """1만 판 배운 뒤(γ = 0.9): Q-학습은 V*에, 몬테카를로는 ε-탐욕 정책의 가치에 다가간다."""
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.9), gridspec_kw={"wspace": 0.07})
    pi = Qm.argmax(1)
    panels = [("1.3의 $V^*$ (최적 정책의 가치)", V, None),
              ("Q-학습(α = 1), 1만 판 뒤", Qq.max(1), Qq.argmax(1)),
              ("몬테카를로, 1만 판 뒤", Qm.max(1), pi),
              ("몬테카를로의 화살표를 ε-탐욕으로 따를 때", Qe[np.arange(16), pi], pi)]
    for ax, (title, vals, acts) in zip(axes, panels):
        draw_values(ax, vals, vmax=1.0, fmt="{:.3f}", actions=acts, value_fs=10)
        ax.set_title(f"{title}\n출발 칸 {vals[0]:.3f}", fontsize=10.8, pad=6)
    colorbar(fig, axes, 1.0, "가치 (칸마다 화살표 방향의 Q)", shrink=0.85)
    fig.text(0.45, 0.03, f"씨앗 {REAL_SEED}, $\\gamma$ = 0.9, 행동은 두 방법 모두 ε-탐욕(ε = 0.1). 화살표는 칸마다 값이 가장 큰 행동. "
             "맨 오른쪽은 그 화살표를 ε-탐욕(ε = 0.1)으로 따를 때 화살표 방향의 Q를 1.3의 정책 평가로 계산한 것",
             ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig09_on_off_policy.png")


def fig10_episodes_to_solve(rand_first, res):
    """몇 판 만에 길을 익히나(왼쪽)와, 첫 성공 뒤 몇 판이 더 걸렸나(오른쪽). γ = 0.99, ε = 0.1."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
    rng = np.random.default_rng(0)

    def strip(ax, y, xs, color):
        jitter = rng.uniform(-0.17, 0.17, len(xs))
        ax.scatter(xs, y + jitter, s=7, color=color, alpha=0.35, lw=0)
        ax.boxplot([xs], positions=[y], widths=0.5, showfliers=False, patch_artist=True, **HORIZONTAL,
                   boxprops=dict(fc="none", ec=INK, lw=1.2), medianprops=dict(color=INK, lw=2.2),
                   whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
        med = np.median(xs)
        ax.text(med, y + 0.33, f"중앙값 {med:g}판", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")

    rows = [(rand_first, INK_3, "무작위로 걷기\n처음 성공까지"),
            (res["mc"][0], DATA_MID, "몬테카를로\n길을 익히기까지"),
            (res["q"][0], DATA, "Q-학습(α = 0.1)\n길을 익히기까지"),
            (res["q1"][0], DATA, "Q-학습(α = 1)\n길을 익히기까지")]
    for i, (xs, col, _) in enumerate(rows):
        strip(a1, 3 - i, xs, col)
    a1.set_yticks([3, 2, 1, 0])
    a1.set_yticklabels([r[2] for r in rows], fontsize=10)
    a1.set_xlim(0, 400)
    a1.set_ylim(-0.6, 3.75)
    cut = sum(int((r[0] > 400).sum()) for r in rows)
    a1.set_xlabel(f"판 수 (400판이 넘는 {cut}개는 그리지 않음)")
    a1.set_title("몇 판 만에 길을 익히나 (무작위 2,000번, 학습은 방법마다 200번)", loc="left", fontsize=11.5)
    style_axes(a1)
    a1.grid(axis="y", visible=False)

    gm, gq = res["mc"][0] - res["mc"][1], res["q"][0] - res["q"][1]
    strip(a2, 1, gm, DATA_MID)
    strip(a2, 0, gq, DATA)
    a2.set_yticks([1, 0])
    a2.set_yticklabels(["몬테카를로", "Q-학습(α = 0.1)"], fontsize=10)
    a2.set_xlim(-5, 250)
    a2.set_ylim(-0.6, 1.75)
    cut = int((gm > 250).sum() + (gq > 250).sum())
    a2.set_xlabel(f"처음 성공한 뒤 더 걸린 판 수 (250판이 넘는 {cut}개는 그리지 않음)")
    a2.set_title("첫 성공 뒤에도 몇 판이 더 걸린다", loc="left", fontsize=11.5)
    style_axes(a2)
    a2.grid(axis="y", visible=False)
    save(fig, "fig10_episodes_to_solve.png")


# ------------------------------------------------------------------ 본문의 숫자
def numbers():
    np.set_printoptions(precision=4, suppress=True)
    V, Qs = optimal_hand()
    print("== 1.3의 V*, Q*(γ = 0.9)\n", V.reshape(4, 4))
    walks, fv, avg = hand_mc_table()
    print("== 2절: 무작위로 걸은 세 판(γ = 0.9)")
    for k, (traj, states) in walks.items():
        print(f"   판 {k} (씨앗 {WALK_SEEDS[k]}): {len(traj)}걸음, 칸 {states}, 행동",
              [ACTIONS[a] for _, a, _ in traj], "보상", [r for _, _, r in traj])
        print("      걸음마다의 리턴", [round(g, 4) for g in returns_of(traj, GAMMA_HAND)])
        print("      첫 방문 리턴", {s: (t, round(g, 4)) for s, (t, g) in fv[k].items()})
    print("   세 판 평균", {s: round(v, 4) for s, v in avg.items()})
    Vr = random_value()
    print("== 무작위 정책의 참값(1.3의 정책 평가, γ = 0.9)\n", Vr.reshape(4, 4))
    preds = mc_prediction()
    for n, (vals, cnt) in preds.items():
        print(f"   씨앗 {PRED_SEED}, {n:,}판 평균\n", vals.reshape(4, 4), "\n   모은 개수", cnt.reshape(4, 4))
    for n in (1000, 100_000):
        v14 = [mc_prediction(sd, (n,))[n][0][14] for sd in range(5)]
        print(f"   씨앗 0~4, {n:,}판 뒤 V(14) 범위 {min(v14):.3f} ~ {max(v14):.3f}")
    print("== 3절: ε-탐욕 ε = 0.1, 행동 4개: 탐욕 행동", 0.9 + 0.1 / 4, "다른 행동 각각", 0.1 / 4,
          " 여섯 걸음 모두 탐욕 행동", round((0.9 + 0.1 / 4) ** 6, 4))
    print("== 6절: 기준 한 판을 k번 걸은 Q-학습(α = 1, γ = 0.9)")
    for k in range(1, 7):
        Q = q_along_base(k)
        print(f"   {k}번:", {(s, ACTIONS[a]): round(Q[s, a], 5) for s, a in zip(np.nonzero(Q)[0], np.nonzero(Q)[1])})
    print("   α = 0.1로 한 번:", q_along_base(1, alpha=0.1)[14, 2], " 두 번:", q_along_base(2, alpha=0.1)[[13, 14], 2])
    log, snaps, equal_at = real_q_run()
    print(f"== 6절: 실제 Q-학습(씨앗 {REAL_SEED}, α = 1, γ = 0.9, ε = 0.1): 표가 바뀐 판")
    for ep, ok, n, traj, changed in log[:10]:
        print(f"   판 {ep}: {'성공' if ok else '실패'}, {n}걸음, 길 {[(s, ACTIONS[a]) for s, a, _ in traj]}")
        print("        바뀐 칸", [(s, ACTIONS[a], round(o, 5), round(nw, 5)) for s, a, o, nw in changed])
    for ep, Q in snaps.items():
        print(f"   판 {ep}: Q*와 같은 칸 {int(np.isclose(Q, Qs, atol=1e-12).sum())}/64, V = V*인가",
              bool(np.allclose(Q.max(1), V)))
    print("   Q == Q*가 된 판", equal_at)
    eq_seeds = []
    for sd in range(8):
        env, rng = det_env(sd), np.random.default_rng(sd)
        Q, N = np.zeros((16, 4)), np.zeros((16, 4))
        for ep in range(1, 100_001):
            q_learning_episode(env, Q, N, rng, gamma=GAMMA_HAND, alpha=1.0)
            if np.allclose(Q, Qs, atol=1e-12):
                break
        eq_seeds.append(ep)
    print("   씨앗 0~7에서 Q == Q*가 된 판", eq_seeds)
    Qq, Qm, Ve, Qe = on_off_policy()
    pi = Qm.argmax(1)
    print(f"== 7절: 1만 판 뒤(씨앗 {REAL_SEED}, γ = 0.9)\n   Q-학습 max Q\n", Qq.max(1).reshape(4, 4),
          "\n   Q == Q*", bool(np.allclose(Qq, Qs)))
    print("   몬테카를로 max Q\n", Qm.max(1).reshape(4, 4), "\n   몬테카를로의 탐욕 행동", [ACTIONS[a] for a in pi])
    print("   ε-탐욕 정책의 V\n", Ve.reshape(4, 4), "\n   ε-탐욕 정책의 화살표 방향 Q\n",
          Qe[np.arange(16), pi].reshape(4, 4))
    env, rng = det_env(REAL_SEED), np.random.default_rng(REAL_SEED)
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    for _ in range(10_000):
        METHODS["mc"](env, Q, N, rng, gamma=GAMMA_HAND)
    print("   몬테카를로가 1만 판 동안 칸마다 리턴을 모은 수(첫 방문)", N.sum(1).reshape(4, 4))
    print("   14번 칸 확인: 0.925 × 1 + 0.025 × 0.9 × (V(13) + V(14) + V(10)) =",
          round(0.925 + 0.025 * 0.9 * (Ve[13] + Ve[14] + Ve[10]), 4))

    rf = random_first_successes()
    print(f"== 8절: 무작위로 처음 성공까지(2,000번): 중앙값 {np.median(rf)}판, 평균 {rf.mean():.1f}판")
    res = solve_all()
    for name, (solved, first) in res.items():
        gap = solved - first
        print(f"   {name}: 길을 익힌 판 중앙값 {np.median(solved)}(평균 {solved.mean():.2f}, 사분위 "
              f"{np.percentile(solved, 25):g}~{np.percentile(solved, 75):g}, 최대 {solved.max():g}), "
              f"첫 성공 중앙값 {np.median(first)}(평균 {first.mean():.1f}), "
              f"첫 성공 뒤 더 걸린 판 중앙값 {np.median(gap)}(평균 {gap.mean():.1f}), 첫 성공 판에 바로 익힘 "
              f"{int(np.sum(gap == 0))}번")
    same = res["q"][0] == res["q1"][0]
    print(f"   Q-학습 α = 0.1과 α = 1이 같은 판에서 익힌 씨앗: {int(same.sum())}/200, 다른 씨앗",
          [(int(i), res['q'][0][i], res['q1'][0][i]) for i in np.flatnonzero(~same)])
    ep, traj, qS, nS = mc_right_after_first_success(0)
    print(f"   몬테카를로, 씨앗 0: {ep}번째 판에 처음 성공, {len(traj)}걸음", [(s, ACTIONS[a]) for s, a, _ in traj])
    print("      그 직후 Q[S] =", dict(zip(ACTIONS, qS.round(3))), " N[S] =", dict(zip(ACTIONS, nS)))
    print("      리턴(γ = 0.99)", [round(g, 3) for g in returns_of(traj, GAMMA)][:3])
    print("   몬테카를로, 첫 성공 직후 탐욕 정책: (목표에 닿음, 출발 칸에서 벽 쪽)", stuck_after_first_success())


if __name__ == "__main__":
    if "numbers" in sys.argv:
        numbers()
    else:
        V, Qs = optimal_hand()
        fig01_walk_diary()
        walks, fv, avg = hand_mc_table()
        fig02_three_walks(walks, fv)
        fig03_mc_prediction(avg, mc_prediction(), random_value())
        fig04_gpi_sampled()
        fig05_mc_vs_td_target()
        log, snaps, equal_at = real_q_run()
        fig06_q_table_by_hand(first_snapshots(log, 8))
        fig07_mc_vs_q_one_pass(Qs)
        fig08_q_fills_up(snaps, equal_at)
        Qq, Qm, _, Qe = on_off_policy()
        fig09_on_off_policy(V, Qq, Qm, Qe)
        res = solve_all()
        fig10_episodes_to_solve(random_first_successes(), res)
