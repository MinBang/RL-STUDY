"""1.4 README의 그림과 숫자를 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py            # 그림 7장(CPU 4개로 5분 안팎)
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py numbers    # 본문의 숫자

숫자는 모두 rlstudy.frozenlake의 함수(mc_episode, q_learning_episode, train, episodes_to_solve, value_iteration,
policy_evaluation, returns_of, run_episode, success_rate)로 계산합니다. 씨앗을 고정했으므로 다시 실행해도 같은 값이
나옵니다. 색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, MAP_4x4, METHODS, FrozenLake, episodes_to_solve,  # noqa: E402
                                greedy_from_q, policy_evaluation, random_policy, returns_of, run_episode,
                                success_rate, train, value_iteration)

OUT = Path(__file__).resolve().parent

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL_FILL = "#efefef"
DATA, DATA_MID, DATA_LIGHT, DATA_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
BLUE, BLUE_SOFT = "#0e3d7e", "#dce6f3"
TILE = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", "#0e3d7e"])
ARROW_D = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # 행동 → (x, y) 방향. 격자 그림의 y축은 아래로 자란다
WOOD = "#8a6a4a"  # 표지판(1.3 그림 1과 같은 색)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

GAMMA = 0.99
CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]
PATH = [0, 4, 8, 9, 10, 14, 15]                 # 미끄럽지 않은 길의 가장 짧은 길 하나(6걸음)
PATH_ACTIONS = [1, 1, 2, 2, 1, 2]               # 아래 아래 오른쪽 오른쪽 아래 오른쪽
SEEDS = range(5)                                # 미끄러운 길의 씨앗
SOLVE_RUNS = 200                                # 미끄럽지 않은 길에서 '몇 판 만에'를 되풀이한 횟수


# ------------------------------------------------------------------ 계산
def optimal():
    """1.3의 가치 반복(γ=0.99): V*, Q*, 최적 행동."""
    V, Q, _ = value_iteration(FrozenLake(slippery=True), GAMMA)
    return V, Q, Q.argmax(1)


def mc_prediction(episodes=10_000, max_steps=1000):
    """지도 없이 '해 보고 평균 내기'로 최적 정책의 V(S)를 어림한다(몬테카를로 예측).
    1.3의 V*는 걸음 수 제한이 없다고 보고 계산한 값이므로, 이 실험만 한 판의 걸음 제한을 1,000으로 넉넉히 둔다.
    씨앗마다 [한 판씩의 리턴 G_0] 배열을 돌려준다."""
    _, _, pi = optimal()
    policy = lambda s, rng: int(pi[s])  # noqa: E731
    out = []
    for seed in SEEDS:
        env, rng = FrozenLake(slippery=True, seed=seed, max_steps=max_steps), np.random.default_rng(seed)
        out.append(np.array([returns_of(run_episode(env, policy, rng), GAMMA)[0] for _ in range(episodes)]))
    return out


def random_first_successes(runs=2000):
    """미끄럽지 않은 길을 무작위로 걸어 처음 성공할 때까지 걸린 판 수(환경과 난수를 이어 쓰며 runs번 되풀이)."""
    env, rng = FrozenLake(slippery=False, seed=0), np.random.default_rng(0)
    out = []
    for _ in range(runs):
        n = 1
        while run_episode(env, random_policy, rng)[-1][2] != 1.0:
            n += 1
        out.append(n)
    return np.array(out)


def solve_trace(method, seed, max_episodes=2000, checks=10):
    """rlstudy.frozenlake.episodes_to_solve와 똑같은 계산(같은 난수를 같은 순서로 쓴다)을 하면서,
    학습 중에 처음 성공한 판의 번호도 함께 돌려준다: (길을 익힌 판, 처음 성공한 판)."""
    env = FrozenLake(slippery=False, seed=seed)
    rng = np.random.default_rng(seed)
    Q, N = np.zeros((env.nS, env.nA)), np.zeros((env.nS, env.nA))
    first = None
    for ep in range(1, max_episodes + 1):
        traj = METHODS[method](env, Q, N, rng)
        if first is None and traj[-1][2] == 1.0:
            first = ep
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(checks)):
            return ep, first
    return None, first


def solve_all(method):
    res = np.array([solve_trace(method, s) for s in range(SOLVE_RUNS)], dtype=float)
    return res[:, 0], res[:, 1]


def mc_right_after_first_success(seed=0):
    """씨앗 seed의 몬테카를로가 처음 성공한 직후: (판 번호, 그 판의 궤적, Q[S], N[S])."""
    env, rng = FrozenLake(slippery=False, seed=seed), np.random.default_rng(seed)
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    for ep in range(1, 2001):
        traj = METHODS["mc"](env, Q, N, rng)
        if traj[-1][2] == 1.0:
            return ep, traj, Q[0].copy(), N[0].copy()
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(10)):
            return None


def stuck_after_first_success():
    """200번 가운데, 몬테카를로가 처음 성공한 직후의 탐욕 정책(무승부 없음)이 목표에 닿는 횟수와
    출발 칸에서 벽으로 가는 행동(왼쪽·위)을 골라 제자리걸음하는 횟수."""
    env0 = FrozenLake(slippery=False)
    reach = stuck_at_start = 0
    for seed in range(SOLVE_RUNS):
        env, rng = FrozenLake(slippery=False, seed=seed), np.random.default_rng(seed)
        Q, N = np.zeros((16, 4)), np.zeros((16, 4))
        for ep in range(1, 2001):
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


def q_along_path(passes):
    """미끄럽지 않은 길에서 PATH를 탐험 없이 passes번 그대로 건넜을 때 Q-학습의 표(α=0.1, γ=0.99)."""
    Q = np.zeros((16, 4))
    for _ in range(passes):
        for s, a, s2 in zip(PATH[:-1], PATH_ACTIONS, PATH[1:]):
            done = CELLS[s2] in "HG"
            r = float(CELLS[s2] == "G")
            target = r + (0.0 if done else GAMMA * Q[s2].max())
            Q[s, a] += 0.1 * (target - Q[s, a])
    return Q


def _slippery_job(args):
    method, seed = args
    Q, curve = train(FrozenLake(slippery=True, seed=seed), method, 10_000, seed=seed, eval_every=500,
                     eval_episodes=1000)
    return method, seed, Q, curve


def slippery_runs():
    """미끄러운 길에서 1만 판 학습(씨앗 5개). 500판마다 탐욕 정책의 성공률을 1,000판으로 잰다.
    평가는 학습과 다른 난수를 쓰므로, 1,000판마다 잰 값은 eval_every=1000으로 돌린 것과 같다."""
    jobs = [(m, s) for m in ("mc", "q") for s in SEEDS]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_slippery_job, jobs))
    return {(m, s): (Q, np.array(curve)) for m, s, Q, curve in res}


# ------------------------------------------------------------------ 그리기 도구
# 가로 상자 그림: matplotlib 3.10부터는 orientation, 그전에는 vert를 쓴다
HORIZONTAL = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
              else {"vert": False})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, a, b, color=INK_2, lw=1.4, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.35, **kw)


def grid_axes(ax):
    ax.set_xlim(-0.04, 4.04)
    ax.set_ylim(4.04, -0.04)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_grid(ax, values=None, vmax=1.0, fmt="{:.3f}", actions=None, arrow_colors=None, value_fs=10.5,
              index=True, blank_zero=False, value_top=False):
    """4×4 빙판길(1.3의 그림과 같은 모양). values가 있으면 S·F 칸을 파랑 진하기로 칠하고 값을 적는다."""
    grid_axes(ax)
    for s in range(16):
        r, c = divmod(s, 4)
        ch = CELLS[s]
        use_v = values is not None and ch in "SF" and not (blank_zero and values[s] == 0)
        fc = VALUE_CMAP(values[s] / vmax) if use_v else TILE[ch]
        ax.add_patch(Rectangle((c, r), 1, 1, fc=fc, ec="#c8c8c8" if ch in "SF" else "white", lw=0.8))
        dark = ch == "H" or (values is not None and ch in "SF" and values[s] / vmax > 0.55)
        if index:
            ax.text(c + 0.07, r + 0.08, str(s), ha="left", va="top", fontsize=7, color="#d0d0d0" if dark else INK_3)
        if ch == "H":
            ax.text(c + 0.5, r + 0.5, "구멍", ha="center", va="center", fontsize=10, color="white")
        elif ch == "G":
            ax.text(c + 0.5, r + 0.5, "목표", ha="center", va="center", fontsize=10, color=INK, weight="bold")
        elif ch == "S":
            ax.text(c + 0.93, r + 0.08, "출발", ha="right", va="top", fontsize=7, color="#d0d0d0" if dark else INK_2)
        if values is not None and ch in "SF" and not (blank_zero and values[s] == 0):
            y = r + (0.36 if actions is not None or value_top else 0.5)
            ax.text(c + 0.5, y, fmt.format(values[s]), ha="center", va="center", fontsize=value_fs,
                    color="white" if dark else INK)
        if actions is not None and ch in "SF":
            dx, dy = ARROW_D[int(actions[s])]
            cy = r + 0.7
            col = arrow_colors[s] if arrow_colors is not None else ("white" if dark else DATA)
            arrow(ax, (c + 0.5 - 0.17 * dx, cy - 0.17 * dy), (c + 0.5 + 0.17 * dx, cy + 0.17 * dy), color=col,
                  lw=2.0, ms=13)
    ax.add_patch(Rectangle((0, 0), 4, 4, fc="none", ec=INK_3, lw=1.0))


def colorbar(fig, ax, vmax, label, shrink=1.0):
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, shrink=shrink)
    cb.set_label(label, color=INK_2)
    cb.outline.set_edgecolor("#c8c8c8")
    return cb


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 그림
def fig01_explorer_diary():
    """비유: 지도 없이 호수를 건너는 탐험가의 일지. 몬테카를로(다 건넌 뒤 정리) 대 Q-학습(한 걸음마다 고쳐 적기)."""
    fig, ax = plt.subplots(figsize=(13.2, 5.5))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(-0.6, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    w, y0 = 0.8, 0.7

    def lake(x0, upto):
        for s in range(16):
            r, c = divmod(s, 4)
            ax.add_patch(Rectangle((x0 + c * w, y0 + (3 - r) * w), w, w, fc=TILE[CELLS[s]],
                                   ec="#c8c8c8" if CELLS[s] in "SF" else "white", lw=0.8))
            if CELLS[s] == "H":
                ax.text(x0 + (c + 0.5) * w, y0 + (3 - r + 0.5) * w, "구멍", ha="center", va="center", fontsize=8,
                        color="white")
        ax.add_patch(Rectangle((x0, y0), 4 * w, 4 * w, fc="none", ec=INK_3, lw=1.0))
        ax.text(x0 + 3.5 * w, y0 + 0.2 * w, "목표", ha="center", va="center", fontsize=9, color=INK, weight="bold")
        ax.text(x0 + 0.5 * w, y0 + 3.8 * w, "출발", ha="center", va="center", fontsize=8.5, color=INK_2)

        def ctr(s):
            r, c = divmod(s, 4)
            return x0 + (c + 0.5) * w, y0 + (3 - r + 0.5) * w
        for s, s2 in zip(PATH[:upto], PATH[1:upto + 1]):
            arrow(ax, ctr(s), ctr(s2), color=DATA, lw=1.8, ms=10, shrinkA=6, shrinkB=6)
        return ctr

    def explorer(x, y):
        ax.add_patch(Circle((x, y), 0.14, fc=DATA, ec="white", lw=1.5, zorder=5))

    def diary(x, width, lines, foot):
        box(ax, x, 0.5, width, 3.6, fc="#fbfaf6", ec=WOOD, lw=1.3, r=0.05)
        ax.text(x + width / 2, 3.78, "탐험 일지", ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(x + width / 2, 0.78, foot, ha="center", va="center", fontsize=8.5, color=INK_2, linespacing=1.3)

    # 왼쪽: 몬테카를로
    x0 = 0.2
    ctr = lake(x0, 6)
    gx, gy = ctr(15)
    explorer(gx, gy + 0.1)
    ax.text(gx, y0 - 0.12, "다 건넜다", ha="center", va="top", fontsize=9, color=DATA, weight="bold")
    ax.add_patch(FancyArrowPatch((x0 + 4 * w + 0.08, y0 + 0.35), (x0 + 4 * w + 0.08, y0 + 4 * w - 0.25),
                                 connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=12,
                                 color=INK_2, lw=1.3, ls="--"))
    ax.text(x0 + 4 * w + 0.55, y0 + 2 * w, "돌아보며\n한꺼번에\n적기", ha="left", va="center", fontsize=9,
            color=INK_2, linespacing=1.3)
    dx0 = 4.85
    diary(dx0, 2.0, None, "칸마다 '그 뒤 받은 리턴'을\n전에 적은 값과 평균")
    G = returns_of([(s, a, float(i == 5)) for i, (s, a) in enumerate(zip(PATH[:-1], PATH_ACTIONS))], GAMMA)
    for i, (s, a, g) in enumerate(zip(PATH[:-1], PATH_ACTIONS, G)):
        name = "출발 칸" if s == 0 else f"{s}번 칸"
        ax.text(dx0 + 0.15, 3.3 - 0.4 * i, f"{name}, {ACTIONS[a]}", ha="left", va="center", fontsize=9.5,
                color=INK)
        ax.text(dx0 + 1.85, 3.3 - 0.4 * i, f"{g:.2f}", ha="right", va="center", fontsize=9.5, color=DATA,
                weight="bold")
    ax.text(3.45, 4.65, "몬테카를로: 한 번 다 건넌 뒤에 일지를 정리한다", ha="center", va="center", fontsize=12,
            color=INK, weight="bold")

    # 오른쪽: Q-학습
    x0 = 7.2
    ctr = lake(x0, 4)
    c10, c14 = ctr(10), ctr(14)
    arrow(ax, c10, (c14[0], c14[1] + 0.36), color=DATA, lw=2.6, ms=13, shrinkA=6, shrinkB=1)
    explorer(c14[0], c14[1] + 0.2)
    bx, by = c14[0], c14[1] - 0.22
    ax.plot([bx, bx], [y0 + 0.03, by - 0.12], color=WOOD, lw=2.2, solid_capstyle="round", zorder=4)
    box(ax, bx - 0.25, by - 0.12, 0.5, 0.24, "0.86", fc="white", ec=WOOD, fs=8.5, lw=1.2, r=0.04)
    ax.text(x0 + 2 * w, y0 - 0.12, "표지판: 14번 칸에 대해 일지에 적어 둔 가장 좋은 값", ha="center", va="top",
            fontsize=8.5, color=WOOD)
    dx0 = 10.75
    diary(dx0, 2.35, None, "한 걸음마다\n바로 고쳐 적는다")
    lines = [("10번 칸, 아래", INK, "bold"), ("전에 적은 값  0.40", INK_2, "normal"),
             ("표지판 0.86을 보고", INK_2, "normal"), ("0 + 0.99 × 0.86 = 0.85", INK, "normal"),
             ("그쪽으로 10%만 다가감", INK, "normal"), ("→  0.45", DATA, "bold")]
    for i, (t, col, wt) in enumerate(lines):
        ax.text(dx0 + 1.175, 3.3 - 0.4 * i, t, ha="center", va="center", fontsize=9.5, color=col, weight=wt)
    arrow(ax, (bx + 0.27, by), (dx0 - 0.05, 2.15), color=WOOD, lw=1.2, ms=10,
          connectionstyle="arc3,rad=0.25")
    ax.text(9.95, 4.65, "Q-학습: 한 걸음마다 앞 칸의 표지판을 보고 고쳐 적는다", ha="center", va="center",
            fontsize=12, color=INK, weight="bold")
    ax.plot([6.95, 6.95], [0.0, 4.4], color="#dddddd", lw=1.0)
    ax.text(6.6, -0.45, "지도(전이 확률)는 없다. 직접 건너 보며 칸과 방향마다 '앞으로 얼마나 잘 될까'(Q)를 일지에 적는다.",
            ha="center", va="center", fontsize=10.5, color=INK)
    save(fig, "fig01_explorer_diary.png")


def fig02_mc_average(preds):
    """몬테카를로 예측: 한 판의 리턴은 들쭉날쭉하지만(오른쪽), 평균은 1.3의 V*(S)에 다가간다(왼쪽)."""
    V, _, _ = optimal()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.25})
    n = np.arange(1, len(preds[0]) + 1)
    for i, G in enumerate(preds):
        a1.plot(n, np.cumsum(G) / n, color=DATA if i == 0 else DATA_LIGHT, lw=1.8 if i == 0 else 1.2,
                label="씨앗 0" if i == 0 else ("씨앗 1~4" if i == 1 else None), zorder=3 if i == 0 else 2)
    a1.axhline(V[0], color=GOOD, ls="--", lw=1.6, zorder=1)
    a1.text(9000, 0.12, f"점선: 1.3에서 지도로 계산한 $V^*(S)$ = {V[0]:.3f}", color=INK, fontsize=10, ha="right",
            va="center")
    a1.set_xscale("log")
    a1.set_xlim(1, len(n))
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.set_ylim(0, 1)
    a1.set_xlabel("해 본 판 수 (로그 눈금)")
    a1.set_ylabel("출발 칸 리턴의 평균")
    a1.set_title("지금까지 겪은 리턴의 평균", loc="left", fontsize=11.5)
    a1.legend(frameon=False, loc="upper right", fontsize=9.5)
    style_axes(a1)

    G = preds[0]
    zero = np.mean(G == 0)
    bins = np.linspace(0, 1, 41)
    counts, _ = np.histogram(G[G > 0], bins=bins)
    a2.bar(bins[:-1] + 0.0125, 100 * counts / len(G), width=0.024, color=DATA_MID, edgecolor="white", lw=0.5)
    a2.bar([0.0], [100 * zero], width=0.024, color=ACCENT)
    a2.text(0.03, 100 * zero, f"리턴 0 (실패)  {100 * zero:.0f}%", color=ACCENT, fontsize=10, ha="left", va="top",
            weight="bold")
    a2.text(0.06, 100 * zero * 0.62, "성공한 판도 몇 걸음 만에 닿았느냐에\n따라 대부분 0.3~0.9로 흩어진다", ha="left",
            va="center", fontsize=9.5, color=INK_2)
    a2.set_xlim(-0.04, 1.0)
    a2.set_xlabel("한 판의 리턴 $G_0$")
    a2.set_ylabel("판의 비율 (%)")
    a2.set_title(f"한 판 한 판의 리턴 (씨앗 0, {len(G):,}판)", loc="left", fontsize=11.5)
    style_axes(a2)
    save(fig, "fig02_mc_average.png")


def fig03_gpi_sampled():
    """평가 ↔ 개선의 고리(GPI). 1.3은 지도로 계산했고, 이 장의 두 방법은 해 본 경험으로 어림한다."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), gridspec_kw={"wspace": 0.12})
    panels = [
        ("1.3 지도로 계산하기", "정책 반복,\n가치 반복",
         "평가\n벨만 방정식에\n전이 확률을 넣어\n$Q^{\\pi}$ 계산", "개선\n탐욕\n$\\mathrm{argmax}_a\\, Q(s,a)$", INK_2,
         "전이 확률(지도)이 필요하다"),
        ("몬테카를로 제어", "한 판이\n끝날 때마다",
         "평가\n겪은 리턴을\n평균 내어\n$Q \\approx Q^{\\pi}$", "개선\nε-탐욕\n(대개 탐욕,\n가끔 무작위)", DATA,
         "지도 없이, 해 본 경험만으로"),
        ("Q-학습", "한 걸음마다",
         "평가\n$r + \\gamma\\, \\max\\, Q(s',\\cdot)$\n쪽으로 조금\n(탐욕 정책의 가치)", "개선\nε-탐욕\n(대개 탐욕,\n가끔 무작위)",
         DATA, "지도 없이, 해 본 경험만으로"),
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
    save(fig, "fig03_gpi_sampled.png")


def fig04_backup_grid():
    """같은 길을 건넌 뒤 일지(Q 표)에 숫자가 적힌 칸: 몬테카를로는 길 전체, Q-학습은 목표 바로 앞 한 칸부터."""
    G = returns_of([(s, a, float(i == 5)) for i, (s, a) in enumerate(zip(PATH[:-1], PATH_ACTIONS))], GAMMA)
    mc_vals = np.zeros(16)
    for s, g in zip(PATH[:-1], G):
        mc_vals[s] = g
    panels = [("몬테카를로: 한 번 건넌 뒤", mc_vals, "{:.3f}"),
              ("Q-학습: 한 번 건넌 뒤", q_along_path(1).max(1), "{:.3f}"),
              ("Q-학습: 같은 길을 세 번 건넌 뒤", q_along_path(3).max(1), "{:.3f}")]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0), gridspec_kw={"wspace": 0.1})
    for k, (ax, (title, vals, fmt)) in enumerate(zip(axes, panels)):
        draw_grid(ax, values=vals, vmax=1.0, fmt=fmt, value_fs=10, blank_zero=True, value_top=True)
        for s, a in zip(PATH[:-1], PATH_ACTIONS):
            r, c = divmod(s, 4)
            dx, dy = ARROW_D[a]
            on = vals[s] > 0
            col = "white" if vals[s] > 0.55 else (DATA if on else DATA_LIGHT)
            arrow(ax, (c + 0.5 - 0.17 * dx, r + 0.7 - 0.17 * dy), (c + 0.5 + 0.17 * dx, r + 0.7 + 0.17 * dy),
                  color=col, lw=2.0, ms=13)
            if not on:
                ax.text(c + 0.5, r + 0.36, "0", ha="center", va="center", fontsize=10, color=INK_3)
        note = "끝에서 받은 보상이\n길 전체에 한꺼번에" if k == 0 else "보상이 한 번 건널 때마다\n한 칸씩 거꾸로 번진다"
        ax.text(2.5, 0.55, note, ha="center", va="center", fontsize=10, color=INK, linespacing=1.35)
        ax.set_title(title, fontsize=11.5, pad=6)
    fig.text(0.5, 0.06, "길: 출발 → 아래 → 아래 → 오른쪽 → 오른쪽 → 아래 → 오른쪽 (미끄럽지 않은 길, $\\gamma$ = 0.99, Q-학습 α = 0.1). "
             "칸의 숫자는 그 칸에서 길을 따라 간 행동의 값",
             ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig04_backup_grid.png")


def fig05_episodes_to_solve(rand_first, mc, q, mc_first, q_first):
    """미끄럽지 않은 길: 몇 판 만에 길을 익히나(왼쪽)와, 첫 성공 뒤 몇 판이 더 걸렸나(오른쪽)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.25})
    rng = np.random.default_rng(0)

    def strip(ax, y, xs, color, label, note):
        jitter = rng.uniform(-0.17, 0.17, len(xs))
        ax.scatter(xs, y + jitter, s=7, color=color, alpha=0.35, lw=0)
        ax.boxplot([xs], positions=[y], widths=0.5, showfliers=False, patch_artist=True, **HORIZONTAL,
                   boxprops=dict(fc="none", ec=INK, lw=1.2), medianprops=dict(color=INK, lw=2.2),
                   whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
        med = np.median(xs)
        ax.text(med, y + 0.36, f"중앙값 {med:g}판", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")
        return label + "\n" + note

    labels = [strip(a1, 2, rand_first, INK_3, "무작위로 걷기", "처음 성공까지"),
              strip(a1, 1, mc, DATA_MID, "몬테카를로", "길을 익히기까지"),
              strip(a1, 0, q, DATA, "Q-학습", "길을 익히기까지")]
    a1.set_yticks([2, 1, 0])
    a1.set_yticklabels(labels, fontsize=10)
    a1.set_xlim(0, 400)
    a1.set_ylim(-0.6, 2.75)
    cut = sum(int((x > 400).sum()) for x in (rand_first, mc, q))
    a1.set_xlabel(f"판 수 (400판이 넘는 {cut}개는 그리지 않음)")
    a1.set_title("몇 판 만에 길을 익히나 (무작위 2,000번, 학습 200번)", loc="left", fontsize=11.5)
    style_axes(a1)
    a1.grid(axis="y", visible=False)

    gm, gq = mc - mc_first, q - q_first
    strip(a2, 1, gm, DATA_MID, "", "")
    strip(a2, 0, gq, DATA, "", "")
    a2.set_yticks([1, 0])
    a2.set_yticklabels(["몬테카를로", "Q-학습"], fontsize=10)
    a2.set_xlim(-5, 250)
    a2.set_ylim(-0.6, 1.75)
    cut = int((gm > 250).sum() + (gq > 250).sum())
    a2.set_xlabel(f"처음 성공한 뒤 더 걸린 판 수 (250판이 넘는 {cut}개는 그리지 않음)")
    a2.set_title("첫 성공 뒤에도 몇 판이 더 걸린다", loc="left", fontsize=11.5)
    style_axes(a2)
    a2.grid(axis="y", visible=False)
    save(fig, "fig05_episodes_to_solve.png")


def fig06_slippery_curves(runs):
    """미끄러운 길의 학습 곡선: 500판마다 탐욕 정책의 성공률(씨앗 5개)과 1.3의 최적 성공률."""
    best = 0.74258  # 1.3: 가치 반복으로 구한 최적 정책의 성공률(100,000판, 씨앗 2)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (m, name, col) in zip(axes, [("mc", "몬테카를로", DATA_MID), ("q", "Q-학습", DATA)]):
        curves = np.array([runs[(m, s)][1] for s in SEEDS])
        x = curves[0, :, 0]
        for s in SEEDS:
            ax.plot(x, curves[s, :, 1], color=col, lw=1.0, alpha=0.45, marker="o", ms=2.5)
        mean = curves[:, :, 1].mean(0)
        ax.plot(x, mean, color=col, lw=2.6, label="씨앗 5개 평균")
        ax.axhline(best, color=GOOD, ls="--", lw=1.6)
        ax.text(10_000, best + 0.045, f"점선: 최적(1.3 가치 반복) {100 * best:.1f}%", ha="right", va="bottom",
                fontsize=10, color=INK)
        ax.plot([], [], color=col, lw=1.0, alpha=0.45, label="씨앗 하나")
        fin = curves[:, -1, 1]
        ax.text(10_000, 0.12 if m == "mc" else 0.3, f"1만 판 뒤 평균 {100 * mean[-1]:.1f}%\n(씨앗마다 "
                f"{100 * fin.min():.1f}~{100 * fin.max():.1f}%)", ha="right", va="center", fontsize=10, color=INK,
                weight="bold")
        ax.set_title(name, loc="left", fontsize=12)
        ax.set_xlim(0, 10_300)
        ax.set_ylim(0, 0.92)
        ax.set_xlabel("학습한 판 수")
        ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        style_axes(ax)
    axes[0].set_ylabel("탐욕 정책의 성공률 (1,000판으로 잼)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    save(fig, "fig06_slippery_curves.png")


def fig07_learned_q(runs):
    """미끄러운 길에서 1만 판 학습한 표(씨앗 0)와 1.3의 최적 가치·최적 행동."""
    V, Qs, pi = optimal()
    vmax = 0.9
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.0), gridspec_kw={"wspace": 0.1})
    panels = [("1.3 가치 반복 (지도를 앎)", V, pi),
              ("몬테카를로, 1만 판 뒤", runs[("mc", 0)][0].max(1), runs[("mc", 0)][0].argmax(1)),
              ("Q-학습, 1만 판 뒤", runs[("q", 0)][0].max(1), runs[("q", 0)][0].argmax(1))]
    for ax, (title, vals, acts) in zip(axes, panels):
        cols = {}
        for s in NONTERMINAL:
            same = Qs[s, acts[s]] >= Qs[s].max() - 1e-9
            cols[s] = ACCENT if not same else ("white" if vals[s] / vmax > 0.4 else DATA)
        draw_grid(ax, values=vals, vmax=vmax, fmt="{:.3f}", actions=acts, arrow_colors=cols)
        ax.set_title(f"{title}\n출발 칸의 값 {vals[0]:.3f}", fontsize=11.5, pad=6)
    colorbar(fig, axes, vmax, "가치 (칸마다 가장 큰 Q)", shrink=0.8)
    fig.text(0.45, 0.07, "화살표는 칸마다 값이 가장 큰 행동. 주황 화살표는 최적 행동과 다른 곳(최적과 값이 같은 행동은 최적으로 셈)",
             ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig07_learned_q.png")


# ------------------------------------------------------------------ 본문의 숫자
def numbers():
    np.set_printoptions(precision=3, suppress=True)
    V, Qs, pi = optimal()
    print("== 핵심 수식 ①의 숫자 예시: 6걸음·8걸음 성공의 리턴", round(GAMMA ** 5, 3), round(GAMMA ** 7, 3))
    print("   점진적 평균", 0.0, round(GAMMA ** 5 / 2, 3), round(GAMMA ** 5 / 2 + (GAMMA ** 7 - GAMMA ** 5 / 2) / 3, 3))
    print("== 핵심 수식 ②·③의 숫자 예시")
    print("   TD: 0.40 + 0.1 × (0 + 0.99 × 0.86 − 0.40) =", round(0.40 + 0.1 * (0.99 * 0.86 - 0.40), 4))
    for k in (1, 2, 3):
        Q = q_along_path(k)
        print(f"   Q-학습, 같은 길 {k}번:", {s: round(Q[s].max(), 4) for s in PATH[:-1] if Q[s].max() > 0})

    preds = mc_prediction()
    print("== 몬테카를로 예측: 최적 정책, 출발 칸 리턴의 평균(씨앗 5개, 걸음 제한 1,000)")
    for n in (1, 10, 100, 1000, 10_000):
        avgs = [G[:n].mean() for G in preds]
        print(f"   {n:>6}판: {min(avgs):.3f} ~ {max(avgs):.3f}")
    print("   씨앗 0: 실패(리턴 0) 비율", np.mean(preds[0] == 0), "성공 리턴의 범위", preds[0][preds[0] > 0].min().round(3),
          preds[0][preds[0] > 0].max().round(3))
    probs = np.full((16, 4), 0.1 / 4)
    probs[np.arange(16), pi] += 0.9
    Ve = policy_evaluation(FrozenLake(slippery=True), probs, GAMMA)
    print("== ε-탐욕(ε=0.1)으로 최적 행동을 따를 때의 V\n", Ve.reshape(4, 4))
    print("== V*\n", V.reshape(4, 4))

    rf = random_first_successes()
    print(f"== 무작위로 처음 성공까지(2,000번): 중앙값 {np.median(rf)}판, 평균 {rf.mean():.1f}판")
    for m in ("mc", "q"):
        solved, first = solve_all(m)
        ref = [episodes_to_solve(FrozenLake(slippery=False, seed=s), m, seed=s) for s in range(SOLVE_RUNS)]
        assert np.array_equal(solved, np.array(ref, dtype=float)), "episodes_to_solve와 다르다"
        gap = solved - first
        print(f"== {m}: 길을 익힌 판 중앙값 {np.median(solved)}(평균 {solved.mean():.1f}, 사분위 "
              f"{np.percentile(solved, 25):g}~{np.percentile(solved, 75):g}), 첫 성공 중앙값 {np.median(first)}, "
              f"첫 성공 뒤 더 걸린 판 중앙값 {np.median(gap)}(평균 {gap.mean():.1f}), 첫 성공 판에 바로 익힘 "
              f"{np.mean(gap == 0):.3f}")
    ep, traj, qS, nS = mc_right_after_first_success(0)
    print(f"== 몬테카를로, 씨앗 0: {ep}번째 판에 처음 성공, {len(traj)}걸음", [(s, ACTIONS[a]) for s, a, _ in traj])
    print("   그 직후 Q[S] =", dict(zip(ACTIONS, qS.round(3))), " N[S] =", dict(zip(ACTIONS, nS)))
    print("== 몬테카를로, 첫 성공 직후 탐욕 정책: (목표에 닿음, 출발 칸에서 벽으로)", stuck_after_first_success())

    runs = slippery_runs()
    print("== 미끄러운 길, 1만 판(씨앗 5개)")
    for m in ("mc", "q"):
        c = np.array([runs[(m, s)][1] for s in SEEDS])
        at = dict((int(e), i) for i, e in enumerate(c[0, :, 0]))
        for n in (1000, 5000, 10_000):
            v = c[:, at[n], 1]
            print(f"   {m} {n}판: 평균 {v.mean():.4f} ({v.min():.3f}~{v.max():.3f})", v)
        print(f"   {m} 출발 칸 max Q:", [round(runs[(m, s)][0][0].max(), 3) for s in SEEDS])
        print(f"   {m} 씨앗 0의 max Q\n", runs[(m, 0)][0].max(1).reshape(4, 4))
        for s in SEEDS:
            acts = runs[(m, s)][0].argmax(1)
            wrong = [(c_, ACTIONS[acts[c_]], ACTIONS[pi[c_]]) for c_ in NONTERMINAL
                     if Qs[c_, acts[c_]] < Qs[c_].max() - 1e-9]
            print(f"   {m} 씨앗 {s}: 최적과 다른 칸", wrong)
    if "slow" in sys.argv:
        print("== 1만 판 학습한 탐욕 정책의 성공률(100,000판, 씨앗 2)")
        for m in ("mc", "q"):
            print(m, [success_rate(FrozenLake(slippery=True), greedy_from_q(runs[(m, s)][0]), 100_000, seed=2)
                      for s in SEEDS])


if __name__ == "__main__":
    if "numbers" in sys.argv:
        numbers()
    else:
        fig01_explorer_diary()
        fig02_mc_average(mc_prediction())
        fig03_gpi_sampled()
        fig04_backup_grid()
        rand_first = random_first_successes()
        mc, mc_first = solve_all("mc")
        q, q_first = solve_all("q")
        fig05_episodes_to_solve(rand_first, mc, q, mc_first, q_first)
        runs = slippery_runs()
        fig06_slippery_curves(runs)
        fig07_learned_q(runs)
