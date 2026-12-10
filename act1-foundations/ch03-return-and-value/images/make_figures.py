"""1.3 README의 그림과 숫자를 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch03-return-and-value/images/make_figures.py            # 그림 7장
    python act1-foundations/ch03-return-and-value/images/make_figures.py numbers    # 본문의 숫자(성공률은 몇 분 걸린다)

숫자는 모두 rlstudy.frozenlake의 함수(value_iteration, policy_evaluation, q_from_v, returns_of,
success_rate, run_episode)로 계산합니다. 색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import sys
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, MAP_4x4, FrozenLake, greedy_from_q, policy_evaluation,  # noqa: E402
                                q_from_v, random_policy, returns_of, run_episode, success_rate, value_iteration)

OUT = Path(__file__).resolve().parent

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL_FILL = "#efefef"
DATA, DATA_MID, DATA_LIGHT, DATA_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
GOOD = "#00b894"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
TILE = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", "#0e3d7e"])
ARROW_D = {0: (-1, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1)}  # 행동 → (x, y) 방향. 그림의 y축은 아래로 자란다

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

GAMMA = 0.99
ENV = FrozenLake(slippery=True)
CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]


# ------------------------------------------------------------------ 계산
def first_success(policy, seed):
    """씨앗 seed로 정책을 돌려, 처음 성공한 판의 번호와 그 궤적 [(상태, 행동, 보상)]을 돌려준다."""
    env, rng = FrozenLake(slippery=True, seed=seed), np.random.default_rng(seed)
    for ep in range(1, 100_001):
        traj = run_episode(env, policy, rng)
        if traj[-1][2] == 1.0:
            return ep, traj


def random_probs():
    return np.full((16, 4), 0.25)


def policy_iteration(gamma=GAMMA):
    """무작위 정책에서 출발해 '평가(policy_evaluation) → 개선(q_from_v의 argmax)'을 정책이 바뀌지 않을 때까지 되풀이한다.
    [(라운드, 평가한 정책의 확률표, 그 V, 개선해 얻은 결정론적 정책)] 목록을 돌려준다."""
    probs, rounds = random_probs(), []
    for k in range(1, 50):
        V = policy_evaluation(ENV, probs, gamma)
        new = q_from_v(ENV, V, gamma).argmax(1)
        rounds.append((k, probs, V, new))
        if np.array_equal(np.eye(4)[new], probs):
            return rounds
        probs = np.eye(4)[new]


def value_iteration_history(gamma=GAMMA, tol=1e-10):
    """rlstudy.frozenlake.value_iteration과 같은 계산을 하면서, 반복마다의 V와 Q를 모아 둔다."""
    V, hist = np.zeros(16), []
    while True:
        Q = q_from_v(ENV, V, gamma)
        V2 = Q.max(1)
        hist.append((V2, Q))
        if np.abs(V2 - V).max() < tol:
            return hist
        V = V2


def arrival_distribution(probs, horizon=100, target="G"):
    """정책(probs[s, a])으로 출발 칸에서 걸을 때, t번째 걸음에 목표(target="G") 또는 구멍("H")에 닿을
    정확한 확률(t = 1, …, horizon)."""
    d, out = np.zeros(16), []
    d[ENV.start] = 1.0
    for _ in range(horizon):
        d2, g = np.zeros(16), 0.0
        for s in NONTERMINAL:
            for a in range(4):
                for p, s2, r, done in ENV.P[s][a]:
                    w = d[s] * probs[s, a] * p
                    if CELLS[s2] == target:
                        g += w
                    elif not done:
                        d2[s2] += w
        out.append(g)
        d = d2
    return np.array(out)


def reach_probability(probs, horizon=100):
    """horizon걸음 안에 목표에 닿을 정확한 확률. 판을 무한히 많이 했을 때의 성공률이다."""
    return arrival_distribution(probs, horizon).sum()


# ------------------------------------------------------------------ 그리기 도구
def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, a, b, color=INK_2, lw=1.4, ms=12, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.3)


def grid_axes(ax):
    ax.set_xlim(-0.04, 4.04)
    ax.set_ylim(4.04, -0.04)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_grid(ax, values=None, vmax=None, fmt="{:.3f}", actions=None, index=True, value_fs=11, arrow_color=DATA,
              faded=False, label_terminal=True):
    """4×4 빙판길. values가 있으면 S·F 칸을 파랑 진하기로 칠하고 값을 적는다. actions가 있으면 칸마다 화살표를 그린다."""
    grid_axes(ax)
    vmax = vmax or (max(values) if values is not None else 1.0)
    for s in range(16):
        r, c = divmod(s, 4)
        ch = CELLS[s]
        if values is not None and ch in "SF":
            fc = VALUE_CMAP(values[s] / vmax)
        else:
            fc = TILE[ch]
        alpha = 0.35 if faded else 1.0
        ax.add_patch(Rectangle((c, r), 1, 1, fc=fc, ec="#c8c8c8" if ch in "SF" else "white", lw=0.8, alpha=alpha))
        dark = ch == "H" or (values is not None and ch in "SF" and values[s] / vmax > 0.55)
        if index:
            ax.text(c + 0.07, r + 0.08, str(s), ha="left", va="top", fontsize=7,
                    color="#d0d0d0" if dark else INK_3, alpha=alpha)
        if ch == "H" and label_terminal:
            ax.text(c + 0.5, r + 0.5, "구멍", ha="center", va="center", fontsize=10, color="white", alpha=alpha)
        elif ch == "G" and label_terminal:
            ax.text(c + 0.5, r + 0.5, "목표", ha="center", va="center", fontsize=10, color=INK, weight="bold",
                    alpha=alpha)
        elif ch == "S" and label_terminal:
            ax.text(c + 0.93, r + 0.08, "출발", ha="right", va="top", fontsize=7,
                    color="#d0d0d0" if dark else INK_2, alpha=alpha)
        if values is not None and ch in "SF":
            y = r + (0.36 if actions is not None else 0.5)
            ax.text(c + 0.5, y, fmt.format(values[s]), ha="center", va="center", fontsize=value_fs,
                    color="white" if dark else INK)
        if actions is not None and ch in "SF":
            dx, dy = ARROW_D[int(actions[s])]
            cy = r + (0.7 if values is not None else 0.5)
            col = arrow_color if values is None else ("white" if dark else INK)
            arrow(ax, (c + 0.5 - 0.17 * dx, cy - 0.17 * dy), (c + 0.5 + 0.17 * dx, cy + 0.17 * dy), color=col,
                  lw=2.0, ms=13)
    ax.add_patch(Rectangle((0, 0), 4, 4, fc="none", ec=INK_3, lw=1.0))


# ------------------------------------------------------------------ 그림
def fig01_signposts():
    """비유: 칸마다 세운 표지판(왼쪽)과 '나중에 받는 간식은 덜 반갑다'(오른쪽)."""
    V, _, _ = value_iteration(ENV, GAMMA)
    fig = plt.figure(figsize=(11.5, 4.9))
    ax = fig.add_axes([0.0, 0.0, 0.46, 0.92])
    draw_grid(ax, index=False)
    for s in NONTERMINAL:
        r, c = divmod(s, 4)
        ax.plot([c + 0.5, c + 0.5], [r + 0.88, r + 0.52], color="#8a6a4a", lw=2.6, solid_capstyle="round", zorder=3)
        box(ax, c + 0.17, r + 0.2, 0.66, 0.34, f"{V[s]:.2f}", fc="white", ec="#8a6a4a", fs=12, lw=1.4, r=0.05)
    ax.set_title("빙판길 칸마다 세운 표지판\n'여기서 출발하면 얼마나 기대할 수 있나'", fontsize=12, color=INK, pad=6)

    ax2 = fig.add_axes([0.52, 0.0, 0.48, 0.92])
    ax2.set_xlim(0, 10.4)
    ax2.set_ylim(0, 6)
    ax2.set_aspect("equal", adjustable="box")
    ax2.axis("off")
    ax2.set_title("나중에 받는 간식은 덜 반갑다 ($\\gamma$ = 0.9)", fontsize=12, color=INK, pad=6)
    steps = [0, 1, 2, 3, 10]
    xs = [1.0, 3.0, 5.0, 7.0, 9.4]
    for k, x in zip(steps, xs):
        v = 0.9 ** k
        ax2.add_patch(Circle((x, 3.6), 0.85 * np.sqrt(v), fc=GOOD, ec="white", lw=1.5))
        ax2.text(x, 3.6, "간식", ha="center", va="center", fontsize=9 if k < 10 else 7, color=INK)
        when = "지금" if k == 0 else f"{k}걸음 뒤"
        ax2.text(x, 2.2, when, ha="center", va="center", fontsize=11, color=INK)
        ax2.text(x, 1.55, f"{v:.2f}" if k else "1", ha="center", va="center", fontsize=12, color=INK, weight="bold")
    ax2.text(8.2, 3.6, "…", ha="center", va="center", fontsize=16, color=INK_2)
    for x0, x1 in zip(xs[:3], xs[1:4]):
        arrow(ax2, (x0 + 0.25, 5.0), (x1 - 0.25, 5.0), color=INK_2, lw=1.0, ms=9)
        ax2.text((x0 + x1) / 2, 5.15, "×0.9", ha="center", va="bottom", fontsize=10, color=INK_2)
    ax2.text(5.2, 0.55, "같은 간식 하나도 한 걸음 늦어질 때마다 0.9배로 깎아 센다", ha="center", va="center",
             fontsize=10.5, color=INK_2)
    save(fig, "fig01_signposts.png")


def fig02_discount():
    """할인 곡선 γ^k와, 매 걸음 1씩 받을 때 리턴의 누적."""
    k = np.arange(0, 101)
    series = [(1.0, INK_2, "--"), (0.99, DATA, "-"), (0.9, DATA_MID, "-"), (0.5, DATA_LIGHT, "-")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"wspace": 0.42})
    for g, col, ls in series:
        a1.plot(k, g ** k, color=col, lw=2, ls=ls)
    a1.text(101, 1.0, "$\\gamma$ = 1", color=INK, va="center", fontsize=10)
    a1.text(101, 0.99 ** 100, "$\\gamma$ = 0.99", color=INK, va="center", fontsize=10)
    a1.text(16, 0.9 ** 16 + 0.04, "$\\gamma$ = 0.9", color=INK, va="bottom", fontsize=10)
    a1.text(3.2, 0.5 ** 3 + 0.03, "$\\gamma$ = 0.5", color=INK, va="bottom", fontsize=10)
    for kk, name, y in [(5, "6걸음 성공", 1.12), (9, "10걸음 성공", 1.04), (32, "33걸음 성공", 1.04)]:
        a1.axvline(kk, ymax=y / 1.2, color="#d0d0d0", lw=1, zorder=0)
        a1.text(kk + 0.8, y, name, fontsize=9, color=INK_2, ha="left", va="bottom", rotation=0)
        for g in (0.9, 0.99):
            a1.plot([kk], [g ** kk], "o", ms=6, color=DATA if g == 0.99 else DATA_MID, mec="white", mew=1.2, zorder=5)
    a1.set_xlim(0, 100)
    a1.set_ylim(0, 1.2)
    a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel("보상이 몇 걸음 뒤에 오나 ($k$)")
    a1.set_ylabel("지금 값으로 친 비율 ($\\gamma^k$)")
    a1.set_title("$k$걸음 뒤의 보상 1은 지금 $\\gamma^k$로 센다", loc="left")

    K = np.arange(1, 301)
    for g, col, ls in series[:3]:
        a2.plot(K, np.cumsum(g ** np.arange(len(K))), color=col, lw=2, ls=ls)
    a2.axhline(10, color=DATA_MID, lw=0.8, ls=":")
    a2.axhline(100, color=DATA, lw=0.8, ls=":")
    a2.text(302, 300, "$\\gamma$ = 1: 끝없이 커진다", color=INK, va="center", fontsize=10)
    a2.text(302, 100 * (1 - 0.99 ** 300), "$\\gamma$ = 0.99 → 100", color=INK, va="center", fontsize=10)
    a2.text(302, 10, "$\\gamma$ = 0.9 → 10", color=INK, va="center", fontsize=10)
    a2.set_xlim(0, 300)
    a2.set_ylim(0, 320)
    a2.set_xlabel("걸음 수")
    a2.set_ylabel("리턴(할인된 보상의 합)")
    a2.set_title("매 걸음 보상 1을 끝없이 받으면", loc="left")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#ececec", lw=0.8)
        a.set_axisbelow(True)
    save(fig, "fig02_discount_curve.png")


def fig03_settlement():
    """한 판의 정산: 무작위로 걸어 처음 성공한 판(씨앗 0)의 궤적과, 끝에서부터 거꾸로 계산한 G_t."""
    ep, traj = first_success(random_policy, 0)
    states = [s for s, _, _ in traj] + [15]
    T = len(traj)
    G9, G99 = returns_of(traj, 0.9), returns_of(traj, 0.99)

    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0.0, 0.08, 0.27, 0.8])
    draw_grid(ax)
    pairs = [(min(a, b), max(a, b)) for a, b in zip(states[:-1], states[1:]) if a != b]
    seen = {}

    def tag(x, y, t):
        ax.text(x, y, str(t), ha="center", va="center", fontsize=8, color="white", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.2", fc=DATA, ec="white", lw=0.8))

    for t in range(T):
        a, b = states[t], states[t + 1]
        (ra, ca), (rb, cb) = divmod(a, 4), divmod(b, 4)
        if a == b:   # 벽에 부딪혀 제자리: 칸 안에 작은 고리
            cx, cy = ca + 0.5, ra + 0.5
            ax.add_patch(FancyArrowPatch((cx - 0.22, cy - 0.12), (cx - 0.02, cy - 0.12), connectionstyle="arc3,rad=-1.7",
                                         arrowstyle="-|>", mutation_scale=10, color=DATA, lw=1.4))
            tag(cx - 0.12, cy - 0.38, t)
            continue
        key = (min(a, b), max(a, b))
        n, total = seen.get(key, 0), pairs.count(key)
        seen[key] = n + 1
        off = (n - (total - 1) / 2) * 0.24
        dx, dy = cb - ca, rb - ra
        px, py = -dy * off, dx * off            # 진행 방향에 수직으로 비켜 그린다
        p0 = (ca + 0.5 + 0.22 * dx + px, ra + 0.5 + 0.22 * dy + py)
        p1 = (cb + 0.5 - 0.22 * dx + px, rb + 0.5 - 0.22 * dy + py)
        arrow(ax, p0, p1, color=DATA, lw=1.6, ms=11)
        tag((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, t)
    stays = [str(t) for t in range(T) if states[t] == states[t + 1]]
    ax.text(2, 4.2, "동그라미 숫자는 걸음 번호 $t$" + (f" ({', '.join(stays)}번 걸음은 벽에 부딪혀 제자리)" if stays else ""),
            ha="center", va="top", fontsize=9, color=INK_2)
    ax.set_title(f"무작위로 걸어 처음 건넌 판({ep}번째 판, {T}걸음)", fontsize=11, color=INK, pad=4)

    a2 = fig.add_axes([0.33, 0.1, 0.67, 0.62])
    t = np.arange(T)
    w = 0.38
    b1 = a2.bar(t - w / 2, G9, w, color=DATA, label="$\\gamma$ = 0.9")
    b2 = a2.bar(t + w / 2, G99, w, color=DATA_LIGHT, label="$\\gamma$ = 0.99")
    for rect, g in zip(b1, G9):
        a2.text(rect.get_x() + rect.get_width() / 2, g + 0.02, f"{g:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=INK)
    for rect, g in zip(b2, G99):
        a2.text(rect.get_x() + rect.get_width() / 2, g + 0.02, f"{g:.2f}", ha="center", va="bottom", fontsize=8.5,
                color=INK_2)
    a2.set_xticks(t)
    a2.set_xticklabels([f"$t$={i}\n칸 {s}\n{ACTIONS[a]}" for i, (s, a, _) in enumerate(traj)], fontsize=9)
    a2.set_ylim(0, 1.18)
    a2.set_xlim(-0.6, T - 0.4)
    a2.set_ylabel("리턴 $G_t$")
    a2.legend(loc="upper left", frameon=False, fontsize=10, ncol=2)
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(axis="y", color="#ececec", lw=0.8)
    a2.set_axisbelow(True)

    a3 = fig.add_axes([0.33, 0.76, 0.67, 0.2])
    a3.set_xlim(-0.6, T - 0.4)
    a3.set_ylim(0, 1)
    a3.axis("off")
    for i, (_, _, r) in enumerate(traj):
        box(a3, i - 0.32, 0.08, 0.64, 0.42, f"{r:g}", fc=GOOD if r > 0 else NEUTRAL_FILL,
            ec=GOOD if r > 0 else "#c8c8c8", fs=11, weight="bold" if r > 0 else "normal", r=0.08)
    a3.text(-0.55, 0.29, "보상 $r_t$", ha="right", va="center", fontsize=10, color=INK_2)
    a3.text(T - 1, 0.62, "목표!", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")
    arrow(a3, (T - 1.6, 0.78), (0.2, 0.78), color=INK_2, lw=1.2, ms=12)
    a3.text((T - 1.6 + 0.2) / 2, 0.84, "끝에서부터 거꾸로 정산: $G_t = r_t + \\gamma G_{t+1}$", ha="center",
            va="bottom", fontsize=10.5, color=INK)
    save(fig, "fig03_return_settlement.png")


def fig04_random_value():
    """무작위 정책의 V(왼쪽)와, 그 Q로 고른 탐욕 정책(오른쪽). 주황 테두리는 최적 정책과 다른 칸."""
    Vr = policy_evaluation(ENV, random_probs(), GAMMA)
    pi1 = q_from_v(ENV, Vr, GAMMA).argmax(1)
    _, Qs, _ = value_iteration(ENV, GAMMA)
    fig = plt.figure(figsize=(11, 5.0))
    a1 = fig.add_axes([0.0, 0.06, 0.42, 0.84])
    cax = fig.add_axes([0.425, 0.12, 0.013, 0.72])
    a2 = fig.add_axes([0.54, 0.06, 0.42, 0.84])
    draw_grid(a1, values=Vr, vmax=Vr.max(), fmt="{:.3f}")
    a1.set_title("무작위 정책의 상태 가치 $V^{\\pi_0}$ ($\\gamma$ = 0.99)", fontsize=11.5, pad=6)
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, Vr.max()))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_edgecolor("#c8c8c8")
    draw_grid(a2, actions=pi1)
    for s in NONTERMINAL:
        if abs(Qs[s, pi1[s]] - Qs[s].max()) > 1e-9:
            r, c = divmod(s, 4)
            a2.add_patch(Rectangle((c + 0.03, r + 0.03), 0.94, 0.94, fc="none", ec=ACCENT, lw=2.5))
    a2.text(2, 4.2, "주황 테두리: 최적 정책(8절)과 다른 단 하나의 칸", ha="center", va="top", fontsize=9.5, color=INK_2)
    a2.set_title("그 $Q^{\\pi_0}$로 고른 탐욕 정책 $\\pi_1$", fontsize=11.5, pad=6)
    save(fig, "fig04_random_policy_value.png")


def fig05_gpi(rates):
    """정책 평가 ↔ 정책 개선의 고리(왼쪽)와, 무작위 정책에서 출발한 정책 반복의 라운드별 성공률(오른쪽)."""
    rounds = policy_iteration()
    fig = plt.figure(figsize=(12.5, 4.8))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    ax.set_xlim(-1.2, 11.2)
    ax.set_ylim(0, 7)
    ax.axis("off")
    box(ax, 3.0, 5.2, 4.0, 1.2, "정책 $\\pi$\n(칸마다 어느 행동을 고르나)", fc=DATA_SOFT, ec=DATA, fs=11)
    box(ax, 3.0, 1.2, 4.0, 1.2, "가치 $V^{\\pi}$, $Q^{\\pi}$\n(칸마다 세운 표지판)", fc="#dce6f3", ec="#0e3d7e", fs=11)
    ax.add_patch(FancyArrowPatch((7.1, 5.6), (7.1, 2.0), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                 mutation_scale=16, color=INK_2, lw=1.6))
    ax.add_patch(FancyArrowPatch((2.9, 2.0), (2.9, 5.6), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                 mutation_scale=16, color=DATA, lw=1.6))
    ax.text(9.9, 3.8, "평가\n벨만 기대 방정식으로\n$V^{\\pi}$, $Q^{\\pi}$ 계산", ha="center", va="center", fontsize=10.5,
            color=INK)
    ax.text(0.1, 3.8, "개선\n$\\pi'(s) = \\mathrm{argmax}_a\\, Q^{\\pi}(s,a)$\n(탐욕 정책)", ha="center", va="center",
            fontsize=10.5, color=INK)
    ax.text(5.0, 3.8, "되풀이하면\n$\\pi^{*}$, $V^{*}$에서 멈춘다", ha="center", va="center", fontsize=11, color=INK,
            weight="bold")
    ax.text(5.0, 0.35, "일반화된 정책 반복(GPI)", ha="center", va="center", fontsize=11, color=INK_2)

    a2 = fig.add_axes([0.56, 0.16, 0.42, 0.7])
    names = ["$\\pi_0$\n무작위", "$\\pi_1$\n개선 1번", "$\\pi_2$\n개선 2번\n(= $\\pi^*$)"]
    vals = [rates["random"], rates["pi1"], rates["pi2"]]
    vs = [r[2][0] for r in rounds[:3]]
    bars = a2.bar(range(3), [100 * v for v in vals], 0.55, color=[DATA_LIGHT, DATA_MID, DATA])
    for i, (rect, v, vS) in enumerate(zip(bars, vals, vs)):
        a2.text(rect.get_x() + rect.get_width() / 2, 100 * v + 1.5, f"{100 * v:.1f}%", ha="center", va="bottom",
                fontsize=12, color=INK, weight="bold")
        a2.text(rect.get_x() + rect.get_width() / 2, 100 * v + 9, f"$V(S)$ = {vS:.3f}", ha="center", va="bottom",
                fontsize=9.5, color=INK_2)
    a2.set_xticks(range(3))
    a2.set_xticklabels(names, fontsize=10)
    a2.set_ylim(0, 100)
    a2.set_ylabel("성공률(%, 100,000판)")
    a2.set_title("무작위 정책에서 출발한 정책 반복", loc="left", fontsize=11.5)
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(axis="y", color="#ececec", lw=0.8)
    a2.set_axisbelow(True)
    save(fig, "fig05_gpi.png")


def fig06_value_iteration():
    """가치 반복이 진행되며 값이 목표에서 출발 칸 쪽으로 퍼져 나가는 모습. 마지막 칸은 수렴한 V*와 최적 행동."""
    hist = value_iteration_history()
    n = len(hist)
    picks = [1, 3, 6, 20, 100, n]
    vmax = hist[-1][0].max()
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.6), gridspec_kw={"wspace": 0.12, "hspace": 0.24})
    for ax, k in zip(axes.flat, picks):
        V, Q = hist[k - 1]
        last = k == n
        draw_grid(ax, values=V, vmax=vmax, fmt="{:.3f}", actions=Q.argmax(1) if last else None, value_fs=10.5)
        title = f"{k}번째 반복(수렴)과 최적 행동" if last else f"{k}번째 반복"
        ax.set_title(title + f"\n출발 칸의 가치 $V(S)$ = {V[0]:.3f}", fontsize=11, pad=5)
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("가치 $V$", color=INK_2)
    cb.outline.set_edgecolor("#c8c8c8")
    save(fig, "fig06_value_iteration.png")


def fig07_slip_safety():
    """미끄러운 빙판의 규칙(왼쪽)과, 칸 4에서 '아래'(가운데)와 '왼쪽'(오른쪽)을 골랐을 때 갈 수 있는 곳."""
    V, Q, _ = value_iteration(ENV, GAMMA)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6), gridspec_kw={"wspace": 0.15, "width_ratios": [1.25, 1, 1]})

    ax = axes[0]
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(1.75, -1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fc=TILE["F"], ec="#c8c8c8", lw=1))
    ax.text(0, 0, "지금\n칸", ha="center", va="center", fontsize=10, color=INK)
    arrow(ax, (0.5, 0), (1.35, 0), color=DATA, lw=2.4, ms=16)
    ax.text(0.95, -0.12, "고른 방향", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.text(0.95, 0.12, "1/3", ha="center", va="top", fontsize=11, color=INK, weight="bold")
    arrow(ax, (0, -0.5), (0, -1.35), color=DATA_MID, lw=2.0, ms=14)
    arrow(ax, (0, 0.5), (0, 1.35), color=DATA_MID, lw=2.0, ms=14)
    ax.text(0.1, -1.0, "1/3", ha="left", va="center", fontsize=11, color=INK, weight="bold")
    ax.text(0.1, 1.0, "1/3", ha="left", va="center", fontsize=11, color=INK, weight="bold")
    ax.text(-0.12, -1.0, "옆으로\n미끄러짐", ha="right", va="center", fontsize=9, color=INK_2)
    ax.text(-0.12, 1.0, "옆으로\n미끄러짐", ha="right", va="center", fontsize=9, color=INK_2)
    ax.plot([-0.6, -1.3], [0, 0], color=INK_3, lw=2, ls=":")
    ax.text(-1.0, 0.0, "✕", ha="center", va="center", fontsize=15, color=ACCENT, weight="bold")
    ax.text(-0.95, 0.22, "정반대\n0", ha="center", va="top", fontsize=9.5, color=INK)
    ax.set_title("미끄러운 빙판의 규칙\n고른 방향의 정반대로는 절대 가지 않는다", fontsize=11, pad=6)

    def local(ax, a, name):
        """칸 4 둘레(왼쪽 두 열, 위 세 줄)만 크게 그리고, 행동 a를 골랐을 때 갈 수 있는 곳을 화살표로 그린다."""
        ax.set_xlim(-0.04, 2.04)
        ax.set_ylim(3.3, -0.04)
        ax.set_aspect("equal")
        ax.axis("off")
        for s2 in (0, 1, 4, 5, 8, 9):
            r2, c2 = divmod(s2, 4)
            ch = CELLS[s2]
            ax.add_patch(Rectangle((c2, r2), 1, 1, fc=TILE[ch], ec="#c8c8c8" if ch in "SF" else "white", lw=0.8))
            ax.text(c2 + 0.07, r2 + 0.08, str(s2), ha="left", va="top", fontsize=8,
                    color="#d0d0d0" if ch == "H" else INK_3)
            if ch == "H":
                ax.text(c2 + 0.5, r2 + 0.4, "구멍", ha="center", va="center", fontsize=11, color="white")
            elif s2 == 4:
                ax.text(c2 + 0.95, r2 + 0.08, f"$V^*$ = {V[s2]:.3f}", ha="right", va="top", fontsize=9.5, color=INK_2)
            else:
                ax.text(c2 + 0.5, r2 + (0.3 if r2 == 0 else 0.84), f"$V^*$ = {V[s2]:.3f}", ha="center", va="center",
                        fontsize=9.5, color=INK_2)
        ax.add_patch(Rectangle((0, 0), 2, 3, fc="none", ec=INK_3, lw=1.0))
        ax.add_patch(Rectangle((0.03, 1.03), 0.94, 0.94, fc="none", ec=DATA, lw=2.5))
        o = (0.35, 1.5)
        ax.add_patch(Circle(o, 0.06, fc=DATA, ec="white", lw=1, zorder=6))
        terms = []
        for p, s2, rwd, done in ENV.P[4][a]:
            r2, c2 = divmod(s2, 4)
            hole = CELLS[s2] == "H"
            if s2 == 4:   # 왼쪽 벽에 막혀 제자리
                arrow(ax, o, (0.07, 1.5), color=DATA, lw=2.2, ms=13, shrinkA=5, shrinkB=0)
                ax.plot([0.04, 0.04], [1.36, 1.64], color=INK, lw=3)
                ax.text(0.44, 1.6, "벽에 막혀\n제자리 1/3", ha="left", va="top", fontsize=9.5, color=INK, weight="bold")
            elif hole:
                arrow(ax, o, (1.35, 1.5), color=ACCENT, lw=2.2, ms=14, shrinkA=5, shrinkB=0)
                ax.text(1.5, 1.72, "빠진다 1/3", ha="center", va="center", fontsize=10, color=INK, weight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", fc=ACCENT_SOFT, ec=ACCENT, lw=1.2))
            else:
                y1 = 0.62 if r2 < 1 else 2.38
                arrow(ax, o, (0.35, y1), color=DATA, lw=2.2, ms=14, shrinkA=5, shrinkB=0)
                ax.text(0.42, 0.8 if r2 < 1 else 2.2, "1/3", ha="left", va="center", fontsize=10, color=INK,
                        weight="bold")
            terms.append(0.0 if hole else V[s2])
        order = sorted(terms, reverse=True)
        expr = " + ".join(f"{t:.3f}" if t else "0" for t in order)
        ax.text(1.0, 3.1, f"0.99 × ({expr}) ÷ 3 = {Q[4, a]:.3f}", ha="center", va="center", fontsize=10, color=INK)
        ax.set_title(f"칸 4에서 '{name}'을 고르면\n$Q^*$(4, {name}) = {Q[4, a]:.3f}", fontsize=11, pad=6)

    local(axes[1], 1, "아래")
    local(axes[2], 0, "왼쪽")
    save(fig, "fig07_slip_safety.png")


# ------------------------------------------------------------------ 본문의 숫자
SUCCESS = {  # `python make_figures.py numbers`로 계산한 성공률(100,000판). 무작위는 씨앗 1, 나머지는 씨앗 2. 그림 5가 쓴다
    "random": 0.01403, "pi1": 0.73194, "pi2": 0.74258,
}


def numbers():
    np.set_printoptions(precision=3, suppress=True)
    print("== 6걸음·10걸음·33걸음 성공의 리턴 G_0 = γ^(L-1)")
    for L in (6, 10, 33):
        print(L, [round(g ** (L - 1), 3) for g in (0.9, 0.99, 1.0)])
    ep, traj = first_success(random_policy, 0)
    print(f"== 정산표: 씨앗 0으로 무작위로 걸어 처음 성공한 판 = {ep}번째 판, {len(traj)}걸음")
    for t, ((s, a, r), g9, g99) in enumerate(zip(traj, returns_of(traj, 0.9), returns_of(traj, 0.99))):
        print(t, s, ACTIONS[a], r, round(g9, 3), round(g99, 3))
    Vr = policy_evaluation(ENV, random_probs(), GAMMA)
    Qr = q_from_v(ENV, Vr, GAMMA)
    print("== 무작위 정책의 V (γ=0.99)\n", Vr.reshape(4, 4).round(3))
    print("== 무작위 정책의 Q\n", Qr.round(3))
    print("벨만 기대 방정식 확인(칸 14): Q의 평균 %.4f, 이웃으로 계산 %.4f, V %.4f" % (
        Qr[14].mean(), 0.25 * (0.99 * Vr[13] + 0.99 * Vr[14] + 1.0 + 0.99 * Vr[10]), Vr[14]))
    print("== 정책 반복")
    for k, probs, V, new in policy_iteration():
        print(k, round(V[0], 4), [ACTIONS[a] for a in new])
    hist = value_iteration_history()
    print("== 가치 반복: 반복 횟수", len(hist))
    for k in (1, 3, 5, 6, 20, 46, 100, len(hist)):
        print(k, "V(S) = %.4f" % hist[k - 1][0][0])
    for g in (0.9, 0.99, 0.9999):
        V, Q, sw = value_iteration(ENV, g)
        print("γ", g, "반복", sw, "V(S) %.3f" % V[0], [ACTIONS[a] if CELLS[s] in "SF" else "·" for s, a in enumerate(Q.argmax(1))])
    print("== 100걸음 안에 목표에 닿을 정확한 확률(전이 확률로 계산)")
    print("무작위 %.4f" % reach_probability(random_probs()))
    for g in (0.9, 0.99, 0.9999):
        _, Q, _ = value_iteration(ENV, g)
        print("γ", g, "최적 정책 %.4f" % reach_probability(np.eye(4)[Q.argmax(1)]),
              "(걸음 제한이 없으면 %.4f)" % reach_probability(np.eye(4)[Q.argmax(1)], 100_000))
    print("π1 %.4f" % reach_probability(np.eye(4)[Qr.argmax(1)]))
    W = np.zeros(16)   # 100걸음 안에 닿을 확률을 직접 최대로 하는 정책(걸음마다 다른 행동도 허용)의 확률
    for _ in range(100):
        W = np.array([max(sum(p * (1.0 if r > 0 else (0.0 if d else W[s2])) for p, s2, r, d in ENV.P[s][a])
                          for a in range(4)) if s in NONTERMINAL else 0.0 for s in range(16)])
    print("어떤 정책으로도 넘을 수 없는 100걸음 성공 확률 %.4f" % W[ENV.start])
    t = np.arange(1, 101)
    for name, probs in [("무작위", random_probs()), ("최적(γ=0.99)", np.eye(4)[value_iteration(ENV, GAMMA)[1].argmax(1)])]:
        pg = arrival_distribution(probs)
        med = t[np.searchsorted(np.cumsum(pg) / pg.sum(), 0.5)]
        print(f"{name}: 성공한 판의 걸음 수 평균 {(t * pg).sum() / pg.sum():.1f}, 중앙값 {med}, "
              f"6걸음 안에 성공 {pg[:6].sum():.4f}, 100걸음 안의 E[0.99^(T-1)] = {(0.99 ** (t - 1) * pg).sum():.4f}")
    opt = np.eye(4)[value_iteration(ENV, GAMMA)[1].argmax(1)]
    g100, h100 = reach_probability(opt), arrival_distribution(opt, 100, "H").sum()
    print(f"최적 정책, 100걸음 안에: 성공 {g100:.4f}, 구멍 {h100:.4f}, 잘림 {1 - g100 - h100:.4f}")
    Vs, Qs, _ = value_iteration(ENV, GAMMA)
    last_bad = max([k for k, (_, Q) in enumerate(hist, 1)
                    if any(abs(Qs[s, Q[s].argmax()] - Qs[s].max()) > 1e-9 for s in NONTERMINAL)] or [0])
    print("가치 반복의 탐욕 정책이 최적이 된 반복:", last_bad + 1)
    if "fast" in sys.argv:
        return
    print("== 성공률(100,000판). 무작위는 씨앗 1, 나머지는 씨앗 2")
    print("무작위", success_rate(FrozenLake(slippery=True), random_policy, 100_000, seed=1))
    print("π1 = 무작위 정책의 Q에 탐욕", success_rate(FrozenLake(slippery=True), greedy_from_q(Qr), 100_000, seed=2))
    for g in (0.9, 0.99, 0.9999):
        _, Q, _ = value_iteration(ENV, g)
        print("γ", g, "최적 정책", success_rate(FrozenLake(slippery=True), greedy_from_q(Q), 100_000, seed=2))


if __name__ == "__main__":
    if "numbers" in sys.argv:
        numbers()
    else:
        fig01_signposts()
        fig02_discount()
        fig03_settlement()
        fig04_random_value()
        fig05_gpi(SUCCESS)
        fig06_value_iteration()
        fig07_slip_safety()
