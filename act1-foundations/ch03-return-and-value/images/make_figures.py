"""1.3 README의 그림과 숫자를 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch03-return-and-value/images/make_figures.py            # 그림 10장
    python act1-foundations/ch03-return-and-value/images/make_figures.py numbers    # 본문의 숫자(성공률까지 30초쯤)

이 장의 빙판길은 모두 미끄럽지 않은 길(결정론적 환경, FrozenLake(slippery=False))입니다.
숫자는 rlstudy.frozenlake의 함수(value_iteration, policy_evaluation, q_from_v, returns_of,
success_rate, run_episode)로 계산하고, 훑기마다의 값만 같은 계산을 이 파일에서 한 번씩 따로 돌려 모읍니다.
손계산은 γ = 0.9, 코드와 같은 값을 보일 때는 γ = 0.99입니다. 색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
빙판길 그리기(draw_lake)는 1.2의 그림과 생김새(칸 크기, 색, 칸 번호, S/G 표시)를 맞췄고,
미끄럽지 않은 길이라는 표시로 얼음 칸에 옅은 눈 무늬(흰 점)를 얹었습니다.
"""
import sys
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, DOWN, LEFT, MAP_4x4, RIGHT, UP, FrozenLake,  # noqa: E402
                                greedy_from_q, policy_evaluation, q_from_v, random_policy, returns_of,
                                run_episode, success_rate, value_iteration)

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL_FILL = "#efefef"
AGENT, AGENT_MID, AGENT_LIGHT, AGENT_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
REWARD, REWARD_SOFT = "#00b894", "#d4f3ec"
DANGER, DANGER_SOFT = "#f47230", "#fde3d6"
VALUE_DARK = "#0e3d7e"
CELL_FILL = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
CELL_NAME = {"S": "출발", "F": "얼음", "H": "구멍", "G": "목표"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", VALUE_DARK])
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)
SHORT = {LEFT: "L", DOWN: "D", RIGHT: "R", UP: "U"}

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

ENV = FrozenLake(slippery=False)          # 미끄럽지 않은 길
CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]
G_HAND, G_CODE = 0.9, 0.99

# 기준 한 판(1.2~1.4가 같이 쓴다): 0 →아래 4 →아래 8 →오른쪽 9 →아래 13 →오른쪽 14 →오른쪽 15
REFERENCE = [DOWN, DOWN, RIGHT, DOWN, RIGHT, RIGHT]
# 돌아간 성공 판(8걸음): 9번 칸에서 10번 칸으로 갔다가 되돌아온다. 0-4-8-9-10-9-13-14-15
DETOUR = [DOWN, DOWN, RIGHT, RIGHT, LEFT, DOWN, RIGHT, RIGHT]
# 직접 계산해 보기 2의 두 판: 벽에 한 번 막힌 판(7걸음), 구멍에 빠진 판(2걸음)
BUMP = [UP, DOWN, DOWN, RIGHT, DOWN, RIGHT, RIGHT]
HOLE = [DOWN, RIGHT]
# 5절의 정책 π_A(보리의 걷는 규칙): 기준 길 + 1번은 왼쪽(되돌아감), 3번은 위(벽만 민다)
POLICY_A = {0: DOWN, 1: LEFT, 2: DOWN, 3: UP, 4: DOWN, 6: DOWN, 8: RIGHT, 9: DOWN, 10: DOWN, 13: RIGHT, 14: RIGHT}


# ------------------------------------------------------------------ 계산
def play(actions, env=ENV):
    """미끄럽지 않은 길에서 행동 열을 그대로 해 본다. [(칸, 행동, 보상)]과 지나간 칸 목록을 돌려준다."""
    s = env.reset()
    traj, states = [], [s]
    for a in actions:
        s2, r, done, trunc = env.step(a)
        traj.append((s, a, r))
        states.append(s2)
        s = s2
        if done or trunc:
            break
    return traj, states


def random_probs():
    return np.full((16, 4), 0.25)


def det_probs(policy):
    """{칸: 행동} 꼴의 결정론적 정책을 확률표 probs[s, a]로 바꾼다(구멍·목표는 아무 행동이나 상관없다)."""
    probs = np.zeros((16, 4))
    probs[:, LEFT] = 1.0
    for s, a in policy.items():
        probs[s] = np.eye(4)[a]
    return probs


def evaluation_history(probs, gamma=G_HAND, tol=1e-12):
    """rlstudy.frozenlake.policy_evaluation과 같은 계산(동시 갱신)을 하면서 훑기마다의 V를 모은다. hist[k] = V_k."""
    V, hist = np.zeros(16), [np.zeros(16)]
    while True:
        V2 = (probs * q_from_v(ENV, V, gamma)).sum(1)
        hist.append(V2)
        if np.abs(V2 - V).max() < tol:
            return hist
        V = V2


def value_iteration_history(gamma=G_HAND, tol=1e-10):
    """rlstudy.frozenlake.value_iteration과 같은 계산을 하면서 훑기마다의 V를 모은다. hist[k] = V_k."""
    V, hist = np.zeros(16), [np.zeros(16)]
    while True:
        V2 = q_from_v(ENV, V, gamma).max(1)
        hist.append(V2)
        if np.abs(V2 - V).max() < tol:
            return hist
        V = V2


def ties(Q, s, eps=1e-12):
    """칸 s에서 Q가 가장 큰 행동들(동점이면 여럿)."""
    return [a for a in range(4) if Q[s, a] >= Q[s].max() - eps]


def policy_iteration(gamma=G_HAND):
    """무작위 정책에서 출발해 평가(policy_evaluation) → 개선(q_from_v(...).argmax(1))을 정책이 바뀌지 않을 때까지.
    [(라운드, 평가한 정책의 확률표, 그 V, 개선해 얻은 정책)]을 돌려준다."""
    probs, rounds = random_probs(), []
    for k in range(1, 50):
        V = policy_evaluation(ENV, probs, gamma)
        new = q_from_v(ENV, V, gamma).argmax(1)
        rounds.append((k, probs, V, new))
        if np.array_equal(np.eye(4)[new][NONTERMINAL], probs[NONTERMINAL]):
            return rounds
        probs = np.eye(4)[new]


def fmt_value(v):
    """0은 '0', 소수 다섯째 자리 안에서 딱 떨어지면 그대로(0.05625, 0.59049), 아니면 넷째 자리까지."""
    if abs(v) < 1e-12:
        return "0"
    r5 = round(v, 5)
    if abs(v - r5) < 1e-12:
        return f"{r5:.5f}".rstrip("0").rstrip(".")
    return f"{v:.4f}"


# ------------------------------------------------------------------ 그리기 도구
def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, z=2,
        ls=1.35):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=ls, zorder=z + 0.1)


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


def lake_axes(ax, pad=0.05, bottom=0.0, top=0.0):
    ax.set_xlim(-pad, 4 + pad)
    ax.set_ylim(-pad - bottom, 4 + pad + top)
    ax.set_aspect("equal")
    ax.axis("off")


SNOW = np.random.default_rng(7).uniform(0.12, 0.88, size=(16, 6, 2))   # 칸마다 눈 점 여섯 개의 자리(고정)


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, values=None, vmax=1.0, fmt=fmt_value, labels="full", numbers=True,
              snow=None, fs_letter=17, fs_name=9.5, fs_value=11, value_y=0.5, fs_number=8.5, faded=False,
              start_label=True):
    """4×4 빙판길(1.2와 같은 생김새). 칸 (r, c)는 x = x0 + c·size, y = y0 + (3 − r)·size에 놓는다(0행이 맨 위).
    values가 있으면 출발·얼음 칸을 파랑 진하기로 칠하고 값을 적는다.
    labels: "full"이면 S/F/H/G 글자와 이름, "short"이면 출발·구멍·목표만 작게, None이면 없음.
    snow: 얼음 칸에 옅은 눈 무늬(미끄럽지 않은 길). 기본은 values가 없을 때만."""
    if snow is None:
        snow = values is None
    alpha = 0.35 if faded else 1.0
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        if values is not None and ch in "SF":
            fc = VALUE_CMAP(min(values[s] / vmax, 1.0))
        else:
            fc = CELL_FILL[ch]
        ax.add_patch(Rectangle((x, y), size, size, fc=fc, ec="white", lw=2.5 * min(size, 1) ** 0.5, alpha=alpha))
        dark = ch == "H" or (values is not None and ch in "SF" and values[s] / vmax > 0.55)
        if snow and ch in "SF" and values is None:
            for px, py in SNOW[s]:
                ax.add_patch(Circle((x + px * size, y + py * size), 0.028 * size, fc="white", ec="#c9dcef",
                                    lw=0.4, alpha=alpha, zorder=1.5))
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=fs_number, alpha=alpha,
                    color="#d0d0d0" if dark else ("white" if ch == "G" else INK_2), zorder=3)
        txt = "white" if ch in "HG" else INK
        if labels == "full" and values is None:
            ax.text(x + 0.5 * size, y + 0.56 * size, ch, ha="center", va="center", fontsize=fs_letter, color=txt,
                    weight="bold", alpha=alpha, zorder=3)
            ax.text(x + 0.5 * size, y + 0.22 * size, CELL_NAME[ch], ha="center", va="center", fontsize=fs_name,
                    color=txt, alpha=alpha, zorder=3)
        elif labels is not None:
            if ch == "H":
                ax.text(x + 0.5 * size, y + 0.5 * size, "구멍", ha="center", va="center", fontsize=fs_name,
                        color="white", alpha=alpha, zorder=3)
            elif ch == "G":
                ax.text(x + 0.5 * size, y + 0.5 * size, "목표", ha="center", va="center", fontsize=fs_name,
                        color="white", weight="bold", alpha=alpha, zorder=3)
            elif ch == "S" and start_label:
                ax.text(x + 0.93 * size, y + 0.93 * size, "출발", ha="right", va="top", fontsize=fs_number,
                        color="#d0d0d0" if dark else INK_2, alpha=alpha, zorder=3)
        if values is not None and ch in "SF":
            ax.text(x + 0.5 * size, y + value_y * size, fmt(values[s]), ha="center", va="center", fontsize=fs_value,
                    color="white" if dark else (INK_3 if abs(values[s]) < 1e-12 else INK), alpha=alpha, zorder=3)
    ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6, alpha=alpha))


def draw_actions(ax, s, acts, x0=0.0, y0=0.0, size=1.0, color=AGENT, cy=0.5, length=0.2, lw=2.0, ms=13,
                 tie_len=0.3):
    """칸 s에 행동 화살표. 행동이 하나면 칸 가운데를 지나는 화살표, 여럿(동점)이면 가운데 점에서 밖으로 뻗는 화살표."""
    r, c = divmod(s, 4)
    cx, cyy = x0 + (c + 0.5) * size, y0 + (3 - r + cy) * size
    if len(acts) == 1:
        dx, dy = VEC[acts[0]]
        arrow(ax, (cx - length * size * dx, cyy - length * size * dy), (cx + length * size * dx, cyy + length * size * dy),
              color=color, lw=lw, ms=ms, zorder=4)
        return
    ax.add_patch(Circle((cx, cyy), 0.03 * size, fc=color, ec="none", zorder=4))
    for a in acts:
        dx, dy = VEC[a]
        arrow(ax, (cx + 0.03 * size * dx, cyy + 0.03 * size * dy),
              (cx + tie_len * size * dx, cyy + tie_len * size * dy), color=color, lw=lw * 0.65, ms=ms * 0.7, zorder=4,
              shrinkA=0, shrinkB=0)


def step_tag(ax, x, y, t, fs=8.5, fc=AGENT):
    ax.text(x, y, str(t), ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=7,
            bbox=dict(boxstyle="circle,pad=0.18", fc=fc, ec="white", lw=0.8))


def draw_path(ax, states, x0=0.0, y0=0.0, size=1.0, color=AGENT, fs=8.5, lw=2.0, ms=13, start_t=0):
    """지나간 칸 목록을 화살표로 잇고 걸음 번호 t를 붙인다. 같은 두 칸을 오가면 비켜 그리고, 제자리는 작은 고리."""
    seen = {}
    for t, (a, b) in enumerate(zip(states[:-1], states[1:]), start=start_t):
        (xa, ya), (xb, yb) = center(a, x0, y0, size), center(b, x0, y0, size)
        if a == b:                                  # 벽에 막혀 제자리
            ax.add_patch(FancyArrowPatch((xa - 0.2 * size, ya + 0.16 * size), (xa + 0.02 * size, ya + 0.16 * size),
                                         connectionstyle="arc3,rad=-1.6", arrowstyle="-|>", mutation_scale=ms * 0.8,
                                         color=color, lw=lw * 0.8, zorder=5))
            step_tag(ax, xa - 0.09 * size, ya + 0.42 * size, t, fs=fs)
            continue
        key = (min(a, b), max(a, b))
        n = seen.get(key, 0)
        seen[key] = n + 1
        dx, dy = (xb - xa) / size, (yb - ya) / size
        off = 0.0 if n == 0 else 0.2
        if n == 0 and any(set(p) == set(key) for p in zip(states[t - start_t + 2:-1], states[t - start_t + 3:])):
            off = -0.2                              # 같은 길을 되돌아올 예정이면 첫 길도 비켜 그린다
        px, py = -dy * off * size, dx * off * size
        p0 = (xa + 0.14 * dx * size + px, ya + 0.14 * dy * size + py)
        p1 = (xb - 0.14 * dx * size + px, yb - 0.14 * dy * size + py)
        arrow(ax, p0, p1, color=color, lw=lw, ms=ms, zorder=5)
        step_tag(ax, p0[0] + 0.3 * (p1[0] - p0[0]), p0[1] + 0.3 * (p1[1] - p0[1]), t, fs=fs)


def walker(ax, xy, r=0.12, label="보리", fs=9):
    ax.add_patch(Circle(xy, r, fc=AGENT, ec="white", lw=1.2, zorder=6))
    if label:
        ax.text(xy[0], xy[1] - r - 0.04, label, ha="center", va="top", fontsize=fs, color=AGENT, weight="bold",
                zorder=6)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 그림 1
def fig01_signposts():
    """비유: 칸마다 세운 표지판(왼쪽, V*의 값)과 '간식은 빨리 받을수록 반갑다'(오른쪽)."""
    V, _, _ = value_iteration(ENV, G_HAND)
    fig = plt.figure(figsize=(12.5, 5.4))
    ax = fig.add_axes([0.0, 0.0, 0.44, 0.9])
    lake_axes(ax, bottom=0.1)
    draw_lake(ax, labels="short", fs_name=11)
    for s in NONTERMINAL:
        x, y = center(s)
        ax.plot([x, x], [y - 0.38, y - 0.06], color="#8a6a4a", lw=2.6, solid_capstyle="round", zorder=4)
        box(ax, x - 0.34, y - 0.08, 0.68, 0.34, f"{V[s]:.3f}", fc="white", ec="#8a6a4a", fs=11.5, lw=1.4, r=0.05, z=5)
    ax.add_patch(Circle((0.8, 3.24), 0.08, fc=AGENT, ec="white", lw=1.2, zorder=6))
    ax.text(0.8, 3.13, "보리", ha="center", va="top", fontsize=8.5, color=AGENT, weight="bold", zorder=6)
    ax.text(3.5, 0.2, "간식", ha="center", va="center", fontsize=9, color="white", zorder=5)
    ax.set_title("칸마다 세운 표지판\n'여기서 출발해 잘 걸으면 간식이 지금 값으로 얼마인가' ($\\gamma$ = 0.9)",
                 fontsize=11.5, color=INK, pad=6)

    ax2 = fig.add_axes([0.5, 0.0, 0.5, 0.9])
    ax2.set_xlim(0, 12.4)
    ax2.set_ylim(0, 6)
    ax2.set_aspect("equal", adjustable="box")
    ax2.axis("off")
    ax2.set_title("간식은 빨리 받을수록 반갑다", fontsize=12, color=INK, pad=6)
    xs = [1.0 + 2.05 * k for k in range(6)]
    for k, x in enumerate(xs):
        v = 0.9 ** k
        ax2.add_patch(Circle((x, 3.6), 0.8 * np.sqrt(v), fc=REWARD, ec="white", lw=1.5))
        ax2.text(x, 3.6, "간식", ha="center", va="center", fontsize=9.5, color="white", weight="bold")
        ax2.text(x, 2.3, "지금" if k == 0 else f"{k}걸음 뒤", ha="center", va="center", fontsize=11, color=INK)
        ax2.text(x, 1.65, fmt_value(v), ha="center", va="center", fontsize=12, color=INK, weight="bold")
    for x0_, x1_ in zip(xs[:-1], xs[1:]):
        arrow(ax2, (x0_ + 0.3, 5.0), (x1_ - 0.3, 5.0), color=INK_2, lw=1.0, ms=9)
        ax2.text((x0_ + x1_) / 2, 5.15, "×0.9", ha="center", va="bottom", fontsize=10, color=INK_2)
    ax2.text(6.2, 0.75, "같은 간식 하나도 한 걸음 늦어질 때마다 0.9배로 깎아 센다.\n"
             "6걸음째에 받는 간식(5걸음 뒤)은 지금 받는 간식의 0.59049배다.",
             ha="center", va="center", fontsize=10.5, color=INK_2, linespacing=1.5)
    save(fig, "fig01_signposts.png")


# ------------------------------------------------------------------ 그림 2
def fig02_return_settlement():
    """기준 한 판의 정산: 길(왼쪽), 걸음마다의 보상(오른쪽 위), 끝에서부터 거꾸로 계산한 G_t(오른쪽 아래)."""
    traj, states = play(REFERENCE)
    T = len(traj)
    G = returns_of(traj, G_HAND)
    fig = plt.figure(figsize=(13.5, 5.4))
    ax = fig.add_axes([0.0, 0.04, 0.3, 0.84])
    lake_axes(ax, bottom=0.35)
    draw_lake(ax, labels="short", fs_name=10)
    draw_path(ax, states)
    ax.text(2, -0.18, "동그라미 숫자는 걸음 번호 $t$", ha="center", va="top", fontsize=9.5, color=INK_2)
    ax.set_title("기준 한 판: 0 → 4 → 8 → 9 → 13 → 14 → 15 (6걸음)", fontsize=11, color=INK, pad=6)

    a3 = fig.add_axes([0.37, 0.74, 0.62, 0.22])
    a3.set_xlim(-0.6, T - 0.4)
    a3.set_ylim(0, 1)
    a3.axis("off")
    for i, (_, _, r) in enumerate(traj):
        box(a3, i - 0.3, 0.06, 0.6, 0.4, f"{r:g}", fc=REWARD if r > 0 else NEUTRAL_FILL,
            ec=REWARD if r > 0 else "#c8c8c8", fs=12, weight="bold" if r > 0 else "normal",
            color="white" if r > 0 else INK, r=0.08)
    a3.text(-0.5, 0.26, "보상 $r_t$", ha="right", va="center", fontsize=10.5, color=INK_2)
    a3.text(T - 1, 0.56, "간식!", ha="center", va="bottom", fontsize=10.5, color=INK, weight="bold")
    arrow(a3, (T - 1.55, 0.74), (0.0, 0.74), color=INK_2, lw=1.2, ms=12)
    a3.text((T - 1.55) / 2, 0.8, "끝에서부터 거꾸로 정산: $G_t = r_t + \\gamma\\, G_{t+1}$", ha="center", va="bottom",
            fontsize=11, color=INK)

    a2 = fig.add_axes([0.37, 0.1, 0.62, 0.58])
    t = np.arange(T)
    bars = a2.bar(t, G, 0.56, color=AGENT, zorder=3)
    for rect, g in zip(bars, G):
        a2.text(rect.get_x() + rect.get_width() / 2, g + 0.025, fmt_value(g), ha="center", va="bottom", fontsize=10.5,
                color=INK, weight="bold")
    for i in range(T - 1):
        y = G[i] / 2
        arrow(a2, (i + 0.66, y - 0.05), (i + 0.34, y - 0.05), color=INK_3, lw=1.0, ms=9)
        a2.text(i + 0.5, y, "×0.9", ha="center", va="bottom", fontsize=9.5, color=INK_2)
    a2.axhline(1.0, color=INK_3, lw=1.0, ls="--", zorder=1)
    a2.text(-0.45, 1.02, "$\\gamma$ = 1(할인 없음)이면 모든 걸음의 리턴이 1", ha="left", va="bottom", fontsize=9.5,
            color=INK_2)
    a2.set_xticks(t)
    a2.set_xticklabels([f"$t$ = {i}\n칸 {s}\n{ACTIONS[a]}" for i, (s, a, _) in enumerate(traj)], fontsize=9.5)
    a2.set_ylim(0, 1.32)
    a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a2.set_xlim(-0.6, T - 0.4)
    a2.set_ylabel("리턴 $G_t$ ($\\gamma$ = 0.9)")
    tidy(a2)
    save(fig, "fig02_return_settlement.png")


# ------------------------------------------------------------------ 그림 3
def fig03_fast_vs_slow():
    """6걸음 판과 8걸음 판(왼쪽 둘)과, k걸음 뒤의 보상 1을 지금 γ^k로 세는 곡선(오른쪽)."""
    fig = plt.figure(figsize=(15, 5.3))
    for i, (acts, title, L) in enumerate([(REFERENCE, "(가) 기준 한 판: 6걸음", 6),
                                          (DETOUR, "(나) 돌아간 판: 8걸음", 8)]):
        ax = fig.add_axes([0.0 + 0.235 * i, 0.06, 0.22, 0.82])
        lake_axes(ax, bottom=0.75)
        traj, states = play(acts)
        assert len(traj) == L and traj[-1][2] == 1.0
        draw_lake(ax, labels="short", fs_name=10)
        draw_path(ax, states, fs=8)
        g0 = returns_of(traj, G_HAND)[0]
        ax.text(2, -0.2, f"$G_0 = 0.9^{L - 1}$ = {g0:.3f}", ha="center", va="top", fontsize=12, color=INK,
                weight="bold")
        ax.text(2, -0.58, "($\\gamma$ = 1이면 1)", ha="center", va="top", fontsize=10, color=INK_2)
        ax.set_title(title, fontsize=11.5, color=INK, pad=6)

    a = fig.add_axes([0.53, 0.16, 0.45, 0.7])
    k = np.arange(0, 31)
    for g, col, ls in [(1.0, INK_2, "--"), (0.99, AGENT, "-"), (0.9, AGENT_MID, "-"), (0.5, AGENT_LIGHT, "-")]:
        a.plot(k, g ** k, color=col, lw=2, ls=ls)
    a.text(30.5, 1.0, "$\\gamma$ = 1", color=INK, va="center", fontsize=10)
    a.text(30.5, 0.99 ** 30, "$\\gamma$ = 0.99", color=INK, va="center", fontsize=10)
    a.text(30.5, 0.9 ** 30 + 0.02, "$\\gamma$ = 0.9", color=INK, va="center", fontsize=10)
    a.text(2.2, 0.3, "$\\gamma$ = 0.5", color=INK, va="bottom", fontsize=10)
    for kk, name in [(5, "(가) 6걸음"), (7, "(나) 8걸음")]:
        a.plot([kk, kk], [0, 0.9 ** kk], color="#d0d0d0", lw=1, zorder=0)
        a.plot([kk], [0.9 ** kk], "o", ms=8, color=AGENT_MID, mec="white", mew=1.3, zorder=5)
        a.text(kk + 0.5, 0.9 ** kk + 0.035, f"{name}\n{0.9 ** kk:.3f}", fontsize=9.5, color=INK, ha="left",
               va="bottom")
    a.set_xlim(0, 30)
    a.set_ylim(0, 1.12)
    a.set_xlabel("간식이 몇 걸음 뒤에 오나 ($k$)")
    a.set_ylabel("지금 값으로 친 비율 ($\\gamma^k$)")
    a.set_title("$k$걸음 뒤의 보상 1은 지금 $\\gamma^k$로 센다", loc="left", fontsize=11.5)
    tidy(a)
    save(fig, "fig03_fast_vs_slow.png")


# ------------------------------------------------------------------ 그림 4
def fig04_policy_values():
    """정책 π_A의 화살표(왼쪽)와, 목표에서부터 거꾸로 채운 그 가치 V^{π_A}(오른쪽, γ = 0.9)."""
    V = policy_evaluation(ENV, det_probs(POLICY_A), G_HAND)
    fig = plt.figure(figsize=(11.5, 5.6))
    a1 = fig.add_axes([0.0, 0.08, 0.44, 0.82])
    a2 = fig.add_axes([0.52, 0.08, 0.44, 0.82])
    cax = fig.add_axes([0.965, 0.2, 0.012, 0.6])
    for ax in (a1, a2):
        lake_axes(ax, bottom=0.5)
    draw_lake(a1, labels="short", fs_name=10)
    for s, a in POLICY_A.items():
        draw_actions(a1, s, [a], length=0.22)
    a1.set_title("보리의 걷는 규칙(정책) $\\pi_A$", fontsize=11.5, pad=6)
    a1.text(2, -0.15, "칸마다 고르는 행동을 화살표로 그렸다", ha="center", va="top", fontsize=9.5, color=INK_2)

    draw_lake(a2, values=V, vmax=1.0, labels="short", value_y=0.62, fs_name=10)
    for s, a in POLICY_A.items():
        draw_actions(a2, s, [a], cy=0.3, length=0.13, color=INK if V[s] < 0.55 else "white", lw=1.6, ms=10)
    for s in (1, 3):
        r, c = divmod(s, 4)
        a2.add_patch(Rectangle((c + 0.04, 3 - r + 0.04), 0.92, 0.92, fc="none", ec=DANGER, lw=2.6, zorder=6))
    a2.text(2, -0.15, "주황 테두리 1번: 0번으로 되돌아가 한 걸음 손해\n주황 테두리 3번: 벽만 밀어 목표에 닿지 못한다",
            ha="center", va="top", fontsize=9.5, color=INK_2, linespacing=1.5)
    a2.set_title("그 정책의 가치 $V^{\\pi_A}$ ($\\gamma$ = 0.9)", fontsize=11.5, pad=6)
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_edgecolor("#c8c8c8")
    save(fig, "fig04_policy_values.png")


# ------------------------------------------------------------------ 그림 5
def fig05_bellman_backup():
    """벨만 방정식의 한 칸 계산(백업). 왼쪽: 무작위 정책의 14번 칸(네 갈래의 평균). 오른쪽: 최적 가치의 9번 칸(최댓값)."""
    Vr = policy_evaluation(ENV, random_probs(), G_HAND)
    Vs, _, _ = value_iteration(ENV, G_HAND)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"wspace": 0.08})

    def panel(ax, s, V, mode, title):
        ax.set_xlim(0, 10)
        ax.set_ylim(-0.4, 7.4)
        ax.axis("off")
        ax.set_title(title, fontsize=12, pad=4)
        box(ax, 4.1, 5.7, 1.8, 1.1, f"{s}번 칸\n" + ("$V^{\\pi}$" if mode == "mean" else "$V^{*}$") + f"({s}) = ?",
            fc=AGENT_SOFT, ec=AGENT, fs=11)
        xs = [1.25, 3.75, 6.25, 8.75]
        vals = []
        for i, a in enumerate((LEFT, DOWN, RIGHT, UP)):
            (_, s2, r, done), = ENV.P[s][a]
            hole, goal = CELLS[s2] == "H", CELLS[s2] == "G"
            q = r + (0.0 if done else G_HAND * V[s2])
            # 손으로 따라 할 수 있게, 평균 쪽은 그림에 적은 넷째 자리 값으로 곱한다(0.9 × 0.1304 = 0.11736)
            vals.append(r + (0.0 if done else G_HAND * round(V[s2], 4)) if mode == "mean" else q)
            best = mode == "max" and q >= max(r2 + (0.0 if d2 else G_HAND * V[t2])
                                              for b in range(4) for (_, t2, r2, d2) in ENV.P[s][b]) - 1e-12
            col = DANGER if hole else (AGENT if (mode == "mean" or best) else INK_3)
            arrow(ax, (5.0, 5.65), (xs[i], 4.5), color=col, lw=2.2 if (best or mode == "mean") else 1.4, ms=14)
            lab = ACTIONS[a] + (" (1/4)" if mode == "mean" else "")
            ax.text(xs[i], 4.22, lab, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
            if hole:
                name, fc, ec, tc = f"{s2}번 구멍\n판이 끝남", CELL_FILL["H"], CELL_FILL["H"], "white"
            elif goal:
                name, fc, ec, tc = "15번 목표\n보상 1, 끝", REWARD, REWARD, "white"
            else:
                tag = "벽에 막혀 제자리\n" if s2 == s else ""
                name = f"{tag}{s2}번 칸\n" + (f"$V^{{\\pi}}$ = {V[s2]:.4f}" if mode == "mean"
                                              else f"$V^{{*}}$ = {fmt_value(V[s2])}")
                fc, ec, tc = CELL_FILL["F"], "#c8c8c8", INK
            box(ax, xs[i] - 1.1, 2.55, 2.2, 1.35, name, fc=fc, ec=ec, color=tc, fs=9.8)
            if goal:
                calc = "1 + 0\n= 1"
            elif hole:
                calc = "0 + 0\n= 0"
            else:
                calc = f"0 + 0.9 × {V[s2]:.4f}\n= {G_HAND * round(V[s2], 4):.5f}" if mode == "mean" else \
                    f"0 + 0.9 × {fmt_value(V[s2])}\n= {fmt_value(G_HAND * V[s2])}"
            ax.text(xs[i], 2.15, calc, ha="center", va="top", fontsize=10, color=INK, linespacing=1.4,
                    weight="bold" if best else "normal")
        if mode == "mean":
            parts = " + ".join("1" if abs(v - 1) < 1e-12 else f"{v:.5f}" for v in vals)
            res = f"평균: ({parts}) ÷ 4 = {np.mean(vals):.4f} = $V^{{\\pi}}$({s})"
        else:
            res = f"최댓값: max(" + ", ".join(fmt_value(v) for v in vals) + f") = {fmt_value(max(vals))} = $V^{{*}}$({s})"
        box(ax, 0.3, -0.25, 9.4, 0.8, res, fc="white", ec=AGENT if mode == "mean" else REWARD, fs=10.5, lw=1.4)

    panel(axes[0], 14, Vr, "mean", "벨만 기대 방정식: 무작위 정책, 14번 칸\n네 행동을 1/4씩 고르니 네 갈래의 평균")
    panel(axes[1], 9, Vs, "max", "벨만 최적 방정식: 9번 칸\n가장 좋은 행동 하나를 고르니 네 갈래의 최댓값")
    save(fig, "fig05_bellman_backup.png")


# ------------------------------------------------------------------ 그림 6
def fig06_policy_evaluation():
    """서튼·바르토 예제 4.1처럼: 무작위 정책을 훑기 k번 평가한 V_k(위)와 그 V_k에 대한 탐욕 정책(아래)."""
    hist = evaluation_history(random_probs())
    n = len(hist) - 1
    picks = [0, 1, 2, 3, 5, n]
    vmax = hist[-1].max()
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.6), gridspec_kw={"wspace": 0.06, "hspace": 0.1})
    for j, k in enumerate(picks):
        V = hist[k]
        top, bot = axes[0, j], axes[1, j]
        lake_axes(top)
        lake_axes(bot)
        draw_lake(top, values=V, vmax=vmax, labels="short", fs_value=8.4, fs_number=6.5, fs_name=8.5)
        Q = q_from_v(ENV, V, G_HAND)
        draw_lake(bot, labels="short", numbers=True, fs_number=6.5, fs_name=8.5, snow=False, start_label=False)
        for s in NONTERMINAL:
            draw_actions(bot, s, ties(Q, s), lw=1.9, ms=12, tie_len=0.36)
        top.set_title("$k$ = ∞" + f"\n({n}번 훑어 수렴)" if k == n else f"$k$ = {k}\n", fontsize=12, pad=4)
    axes[0, 0].text(-0.25, 2, "무작위 정책의 가치 $V_k$", rotation=90, ha="right", va="center", fontsize=11.5,
                    color=INK)
    axes[1, 0].text(-0.25, 2, "$V_k$에 대한 탐욕 정책", rotation=90, ha="right", va="center", fontsize=11.5,
                    color=INK)
    axes[1, 4].text(2, -0.12, "여기서 화살표가 모두 정해진다", ha="center", va="top", fontsize=9.5, color=AGENT,
                    weight="bold")
    axes[1, 0].text(2, -0.12, "갈래가 여럿인 칸은 동점", ha="center", va="top", fontsize=9.5, color=INK_2)
    save(fig, "fig06_policy_evaluation.png")


# ------------------------------------------------------------------ 그림 7
def fig07_policy_improvement_gpi(rates):
    """정책 평가 ↔ 정책 개선의 고리(왼쪽)와, 무작위 정책에서 출발한 정책 반복의 성공률(오른쪽)."""
    rounds = policy_iteration()
    fig = plt.figure(figsize=(13, 4.9))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    ax.set_xlim(-1.4, 11.4)
    ax.set_ylim(0, 7)
    ax.axis("off")
    box(ax, 3.0, 5.2, 4.0, 1.2, "정책 $\\pi$\n(칸마다 어느 행동을 고르나)", fc=AGENT_SOFT, ec=AGENT, fs=11)
    box(ax, 3.0, 1.2, 4.0, 1.2, "가치 $V^{\\pi}$, $Q^{\\pi}$\n(칸마다 세운 표지판)", fc="#dce6f3", ec=VALUE_DARK, fs=11)
    ax.add_patch(FancyArrowPatch((7.1, 5.6), (7.1, 2.0), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                 mutation_scale=16, color=INK_2, lw=1.6))
    ax.add_patch(FancyArrowPatch((2.9, 2.0), (2.9, 5.6), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                 mutation_scale=16, color=AGENT, lw=1.6))
    ax.text(9.9, 3.8, "평가\n벨만 기대 방정식을\n훑기로 되풀이해\n$V^{\\pi}$, $Q^{\\pi}$ 계산", ha="center", va="center",
            fontsize=10.5, color=INK, linespacing=1.4)
    ax.text(0.1, 3.8, "개선\n$\\pi'(s) = \\mathrm{argmax}_a\\, Q^{\\pi}(s,a)$\n(탐욕 정책)", ha="center", va="center",
            fontsize=10.5, color=INK, linespacing=1.4)
    ax.text(5.0, 3.8, "되풀이하면\n$\\pi^{*}$, $V^{*}$에서 멈춘다", ha="center", va="center", fontsize=11, color=INK,
            weight="bold")
    ax.text(5.0, 0.35, "일반화된 정책 반복(GPI)", ha="center", va="center", fontsize=11, color=INK_2)

    a2 = fig.add_axes([0.56, 0.17, 0.42, 0.7])
    names = ["$\\pi_0$: 무작위", "$\\pi_1$: 개선 1번", "개선 2번"]
    vals = [rates["random"], rates["pi1"]]
    vs = [r[2][0] for r in rounds]
    bars = a2.bar(range(2), [100 * v for v in vals], 0.55, color=[AGENT_LIGHT, AGENT])
    for rect, v, vS in zip(bars, vals, vs):
        a2.text(rect.get_x() + rect.get_width() / 2, 100 * v + 2, f"{100 * v:.1f}%", ha="center", va="bottom",
                fontsize=12.5, color=INK, weight="bold")
        a2.text(rect.get_x() + rect.get_width() / 2, 100 * v + 11, f"$V(S)$ = {fmt_value(vS)}", ha="center",
                va="bottom", fontsize=10, color=INK_2)
    a2.text(2, 50, "바뀐 칸이 없다\n→ 멈춤\n($\\pi_1$이 최적 정책)", ha="center", va="center", fontsize=10.5,
            color=INK, linespacing=1.6, bbox=dict(boxstyle="round,pad=0.5", fc=REWARD_SOFT, ec=REWARD, lw=1.2))
    a2.set_xticks(range(3))
    a2.set_xticklabels(names, fontsize=10.5)
    a2.set_xlim(-0.5, 2.6)
    a2.set_ylim(0, 128)
    a2.set_yticks([0, 20, 40, 60, 80, 100])
    a2.set_ylabel("성공률(%)")
    a2.set_title("무작위 정책에서 출발한 정책 반복($\\gamma$ = 0.9)", loc="left", fontsize=11.5)
    tidy(a2)
    save(fig, "fig07_policy_improvement_gpi.png")


# ------------------------------------------------------------------ 그림 8
def fig08_value_iteration():
    """가치 반복 훑기 1~6회(γ = 0.9). 목표의 보상이 훑기 한 번에 한 칸씩 거꾸로 퍼진다. 마지막 판에 최적 행동."""
    hist = value_iteration_history()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 9.2), gridspec_kw={"wspace": 0.1, "hspace": 0.2})
    for k, ax in zip(range(1, 7), axes.flat):
        V, prev = hist[k], hist[k - 1]
        lake_axes(ax)
        last = k == 6
        draw_lake(ax, values=V, vmax=1.0, labels="short", value_y=0.64 if last else 0.5, fs_value=10.5,
                  start_label=not last)
        new = [s for s in NONTERMINAL if prev[s] == 0 and V[s] > 0]
        for s in new:
            r, c = divmod(s, 4)
            ax.add_patch(Rectangle((c + 0.05, 3 - r + 0.05), 0.9, 0.9, fc="none", ec=REWARD, lw=3.0, zorder=6))
        if last:
            Q = q_from_v(ENV, V, G_HAND)
            for s in NONTERMINAL:
                draw_actions(ax, s, ties(Q, s), cy=0.3, length=0.14, color="white" if V[s] > 0.55 else INK, lw=1.8,
                             ms=11, tie_len=0.2)
        names = ", ".join(f"{s}번" for s in new)
        ax.set_title(f"훑기 {k}회" + (" (완성)" if last else "") + f"\n새로 값이 생긴 칸: {names}", fontsize=11.5,
                     pad=5)
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("가치 $V$", color=INK_2)
    cb.outline.set_edgecolor("#c8c8c8")
    fig.text(0.45, 0.06, "청록 테두리: 이번 훑기에 처음 0이 아닌 값을 받은 칸.  7회째 훑기에서는 바뀌는 칸이 없어 멈춘다.",
             ha="center", va="center", fontsize=10.5, color=INK_2)
    save(fig, "fig08_value_iteration.png")


# ------------------------------------------------------------------ 그림 9
def fig09_q_star():
    """최적 행동 가치 Q*(s, a)(γ = 0.9). 칸을 네 삼각형(왼쪽·아래·오른쪽·위)으로 나눠 값을 적는다."""
    V, Q, _ = value_iteration(ENV, G_HAND)
    fig = plt.figure(figsize=(11.5, 7.2))
    ax = fig.add_axes([0.0, 0.0, 0.66, 0.92])
    lake_axes(ax)
    draw_lake(ax, values=np.zeros(16), vmax=1.0, labels="short", numbers=False, fs_name=13, start_label=False)

    def tri(x, y, a, w=1.0):
        cx, cy = x + w / 2, y + w / 2
        return {LEFT: [(x, y), (x, y + w)], DOWN: [(x, y), (x + w, y)], RIGHT: [(x + w, y), (x + w, y + w)],
                UP: [(x, y + w), (x + w, y + w)]}[a] + [(cx, cy)]

    for s in NONTERMINAL:
        r, c = divmod(s, 4)
        x, y = c, 3 - r
        cx, cy = x + 0.5, y + 0.5
        best = ties(Q, s)
        for a in range(4):
            v = Q[s, a]
            ax.add_patch(Polygon(tri(x, y, a), closed=True, fc=VALUE_CMAP(v), ec="white", lw=1.4, zorder=2))
            dx, dy = VEC[a]
            ax.text(cx + 0.31 * dx, cy + 0.31 * dy, f"{v:.3f}" if v > 0 else "0", ha="center", va="center",
                    fontsize=9, color="white" if v > 0.55 else INK, weight="bold" if a in best else "normal", zorder=3)
            if a in best:     # 가장 큰 행동: 삼각형 안쪽에 청록 테두리
                pts = np.array(tri(x, y, a))
                g = pts.mean(0)
                ax.add_patch(Polygon(g + 0.8 * (pts - g), closed=True, fc="none", ec=REWARD, lw=2.0, zorder=4))
        ax.add_patch(Circle((cx, cy), 0.075, fc="white", ec="#c8c8c8", lw=0.8, zorder=5))
        ax.text(cx, cy, str(s), ha="center", va="center", fontsize=7.5, color=INK_2, zorder=6)
    for s in (5, 7, 11, 12, 15):
        r, c = divmod(s, 4)
        ax.text(c + 0.06, 3 - r + 0.94, str(s), ha="left", va="top", fontsize=8,
                color="#d0d0d0" if CELLS[s] == "H" else "white", zorder=3)
    ax.add_patch(Rectangle((0, 0), 4, 4, fill=False, ec=INK_2, lw=1.6, zorder=5))
    ax.set_title("최적 행동 가치 $Q^{*}(s, a)$ ($\\gamma$ = 0.9): 칸마다 네 팻말", fontsize=12, pad=6)

    a2 = fig.add_axes([0.69, 0.25, 0.3, 0.55])
    a2.set_xlim(-0.1, 3.5)
    a2.set_ylim(-1.7, 1.7)
    a2.set_aspect("equal")
    a2.axis("off")
    for a in range(4):
        a2.add_patch(Polygon(tri(0, -0.6, a, 1.2), closed=True, fc="#f4f7fb", ec="#c8c8c8", lw=1.0))
        dx, dy = VEC[a]
        a2.text(0.6 + 0.37 * dx, 0.37 * dy, ACTIONS[a], ha="center", va="center", fontsize=9, color=INK)
    a2.add_patch(Circle((0.6, 0.0), 0.075, fc="white", ec="#c8c8c8", lw=0.8))
    a2.text(0.6, 0.0, "s", ha="center", va="center", fontsize=7.5, color=INK_2)
    a2.text(1.45, 0.75, "칸 하나를 네 삼각형으로 나눠\n그쪽으로 한 걸음 간 뒤\n최적으로 걸을 때의 값", ha="left",
            va="center", fontsize=9.5, color=INK_2, linespacing=1.4)
    a2.text(1.45, -0.45, "가운데 동그라미: 칸 번호\n청록 테두리: 그 칸에서\n값이 가장 큰 행동(둘이면 동점)",
            ha="left", va="center", fontsize=9.5, color=INK_2, linespacing=1.4)
    a2.text(-0.05, -1.45, "$Q^{*}(s, a) = r(s, a) + 0.9 \\times V^{*}(f(s, a))$", ha="left", va="center",
            fontsize=10.5, color=INK)
    save(fig, "fig09_q_star.png")


# ------------------------------------------------------------------ 그림 10
def fig10_discount_compare(rate_gamma1):
    """할인율 γ = 0, 0.9, 0.99, 1의 최적 가치와 탐욕 정책(동점이면 갈래를 모두 그린다)."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.9), gridspec_kw={"wspace": 0.08})
    notes = {0.0: "14번 칸 말고는 모든 행동이 0으로 같다\n→ 길잡이가 없다",
             0.9: "목표에 가까울수록 크다($0.9^{d-1}$)\n→ 최단 길(성공률 100%)",
             0.99: "숫자만 1에 가까워지고 순서는 같다\n→ 같은 최단 길(성공률 100%)",
             1.0: f"출발·얼음 칸이 모두 1\n→ 서두를 이유가 없어 헤맨다({100 * rate_gamma1:.1f}%)"}
    for ax, g in zip(axes, (0.0, 0.9, 0.99, 1.0)):
        V, Q, _ = value_iteration(ENV, g)
        lake_axes(ax, bottom=0.62)
        draw_lake(ax, values=V, vmax=1.0, labels="short", value_y=0.66, fs_value=10.5, start_label=False,
                  fmt=lambda v: f"{v:.3f}" if v else "0")
        for s in NONTERMINAL:
            draw_actions(ax, s, ties(Q, s), cy=0.3, length=0.14, color="white" if V[s] > 0.55 else INK, lw=1.7,
                         ms=11, tie_len=0.2)
        ax.set_title(f"$\\gamma$ = {g:g}", fontsize=13, pad=5)
        bad = g in (0.0, 1.0)
        ax.text(2, -0.12, notes[g], ha="center", va="top", fontsize=10, color=INK, linespacing=1.45,
                bbox=dict(boxstyle="round,pad=0.4", fc=DANGER_SOFT if bad else REWARD_SOFT,
                          ec=DANGER if bad else REWARD, lw=1.1))
    save(fig, "fig10_discount_compare.png")


# ------------------------------------------------------------------ 본문의 숫자
RATES = {  # `make_figures.py numbers`로 잰 성공률. 무작위는 100,000판(씨앗 1), γ = 1은 10,000판(씨앗 2). 그림 7·10이 쓴다
    "random": 0.01417, "pi1": 1.0, "gamma1": 0.7341,
}


def numbers():
    np.set_printoptions(precision=5, suppress=True, linewidth=140)
    print("== 0.9의 거듭제곱:", [round(0.9 ** k, 7) for k in range(8)])
    for name, acts in [("기준 한 판", REFERENCE), ("돌아간 판", DETOUR), ("벽에 막힌 판", BUMP), ("구멍에 빠진 판", HOLE),
                       ("최단 길 ③", [RIGHT, RIGHT, DOWN, DOWN, DOWN, RIGHT])]:
        traj, states = play(acts)
        print(f"== {name}: 칸 {states}, 보상 {[r for _, _, r in traj]}")
        print("   G_t(γ=0.9) ", [round(g, 7) for g in returns_of(traj, 0.9)])
        print("   G_t(γ=0.99)", [round(g, 4) for g in returns_of(traj, 0.99)], " G_t(γ=1)", returns_of(traj, 1.0))
    print("== 끝없는 보상 1의 합 1/(1-γ):", {g: round(1 / (1 - g), 2) for g in (0.9, 0.99)})

    VA = policy_evaluation(ENV, det_probs(POLICY_A), G_HAND)
    print("== 정책 π_A의 가치(γ=0.9)\n", VA.reshape(4, 4))
    QA = q_from_v(ENV, VA, G_HAND)
    print("   Q^πA(9, ·) =", QA[9], "  Q^πA(1, 오른쪽) =", QA[1, RIGHT], "  Q^πA(3, 왼쪽) =", QA[3, LEFT])
    VA2 = policy_evaluation(ENV, det_probs({**POLICY_A, 1: RIGHT, 3: LEFT}), G_HAND)
    print("   1번 오른쪽·3번 왼쪽으로 고친 정책의 가치\n", VA2.reshape(4, 4))

    hist = evaluation_history(random_probs())
    print(f"== 무작위 정책 평가(γ=0.9): {len(hist) - 1}번 훑어 수렴(변화 < 1e-12)")
    for k in (1, 2, 3, 4, 5):
        print(f"   훑기 {k}:", {s: fmt_value(hist[k][s]) for s in range(16) if hist[k][s] > 0})
        Qk = q_from_v(ENV, hist[k], G_HAND)
        print("        탐욕:", ["".join(SHORT[a] for a in ties(Qk, s)) if s in NONTERMINAL else "·" for s in range(16)])
    Vr = policy_evaluation(ENV, random_probs(), G_HAND)
    Qr = q_from_v(ENV, Vr, G_HAND)
    print("   V^rand(γ=0.9)\n", Vr.reshape(4, 4).round(4))
    print("   V^rand(γ=0.99)\n", policy_evaluation(ENV, random_probs(), G_CODE).reshape(4, 4).round(4))
    print("   벨만 기대 확인(14): Q의 평균 %.5f, V %.5f" % (Qr[14].mean(), Vr[14]))
    for s in (0, 9, 13, 14):
        print(f"   Q^rand({s}, ·) =", Qr[s].round(5))
    pi1 = Qr.argmax(1)
    print("   개선한 정책 π1:", {s: ACTIONS[pi1[s]] for s in NONTERMINAL})
    for k, probs, V, new in policy_iteration():
        print(f"== 정책 반복 라운드 {k}: V(S) = {V[0]:.5f}, 개선한 정책 {[ACTIONS[a] for a in new[NONTERMINAL]]}")

    vh = value_iteration_history()
    print(f"== 가치 반복(γ=0.9): 훑기 {len(vh) - 1}번에 멈춤")
    for k in range(1, len(vh)):
        print(f"   훑기 {k}:", {s: fmt_value(vh[k][s]) for s in range(16) if vh[k][s] > 0})
    Vs, Qs, sw = value_iteration(ENV, G_HAND)
    print("   value_iteration의 sweeps =", sw)
    print("   Q*(γ=0.9)\n", Qs.round(5))
    print("   최적 행동(동점 포함):", ["".join(SHORT[a] for a in ties(Qs, s)) if s in NONTERMINAL else "·" for s in range(16)])
    for g in (0.0, 0.9, 0.99, 1.0):
        V, Q, sw = value_iteration(ENV, g)
        print(f"== γ={g}: 훑기 {sw}, V*\n", V.reshape(4, 4).round(4))
        print("   탐욕(동점 포함):", ["".join(SHORT[a] for a in ties(Q, s)) if s in NONTERMINAL else "·" for s in range(16)])
    print("== 성공률")
    print("   무작위(100,000판, 씨앗 1):", success_rate(FrozenLake(slippery=False), random_policy, 100_000, seed=1))
    print("   π1 = 무작위 정책의 Q에 탐욕(1,000판):", success_rate(FrozenLake(slippery=False), greedy_from_q(Qr), 1000, seed=2))
    print("   π_A(1,000판):", success_rate(FrozenLake(slippery=False), greedy_from_q(np.eye(4)[det_probs(POLICY_A).argmax(1)]),
                                       1000, seed=2))
    _, Q1, _ = value_iteration(ENV, 1.0)
    print("   γ = 1의 탐욕 정책, 동점은 무작위(10,000판, 씨앗 2):",
          success_rate(FrozenLake(slippery=False), greedy_from_q(Q1), 10_000, seed=2))


if __name__ == "__main__":
    if "numbers" in sys.argv:
        numbers()
    else:
        fig01_signposts()
        fig02_return_settlement()
        fig03_fast_vs_slow()
        fig04_policy_values()
        fig05_bellman_backup()
        fig06_policy_evaluation()
        fig07_policy_improvement_gpi(RATES)
        fig08_value_iteration()
        fig09_q_star()
        fig10_discount_compare(RATES["gamma1"])
