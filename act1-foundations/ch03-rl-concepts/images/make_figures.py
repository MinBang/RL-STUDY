"""1.3 README(이야기에 이름 붙이기)의 그림과 숫자를 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch03-rl-concepts/images/make_figures.py            # 그림 17장
    python act1-foundations/ch03-rl-concepts/images/make_figures.py numbers    # 본문의 숫자(1분쯤)

무대는 1.2의 봄날의 초원길(rlstudy.meadow.Meadow, 미끄럽지 않은 4×4 격자)입니다.
이야기 속 장면(30번째 판, 점수표, 탐험으로 찾은 6걸음 길, ε 줄이기)은 모두 rlstudy.meadow의 함수로 다시 만들고,
지도를 알 때의 계산(가치 반복, 정책 평가)은 rlstudy.frozenlake의 함수(value_iteration, policy_evaluation, q_from_v)로
합니다. 손계산과 그림은 γ = 0.9, 코드 실험과 같은 값을 보일 때는 γ = 0.99입니다.
색은 STYLE_GUIDE.md 6절의 색표를 따르고, 초원 칸은 연한 풀색, 구덩이는 짙은 갈색으로 그립니다.
"""
import sys
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (DOWN, LEFT, MAP_4x4, RIGHT, UP, FrozenLake, policy_evaluation,  # noqa: E402
                                q_from_v, random_policy, success_rate, value_iteration)
from rlstudy.policy_gradient import grad_log_pi, reinforce_update, softmax_policy  # noqa: E402
from rlstudy.meadow import (ARROWS, Meadow, discounted_returns, first_optimal, greedy_choice,  # noqa: E402
                            greedy_path, learn, linear_epsilon, random_choice, walk, write_scores)

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL, NEUTRAL_FILL = "#666666", "#efefef"
AGENT, AGENT_MID, AGENT_LIGHT, AGENT_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
REWARD, REWARD_SOFT = "#00b894", "#d4f3ec"
DANGER, DANGER_SOFT = "#f47230", "#fde3d6"
VALUE_DARK, VALUE_SOFT = "#0e3d7e", "#dce6f3"
GRASS, BLADE, PIT = "#e6f4d7", "#9cc97a", "#5b4636"
CELL_FILL = {"S": NEUTRAL_FILL, "F": GRASS, "H": PIT, "G": REWARD}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", VALUE_DARK])
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)
MONO = "DejaVu Sans Mono"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]
G_HAND, G_CODE = 0.9, 0.99
ENV = Meadow()                       # 지도를 알 때의 계산(전이 표 ENV.P)에 쓴다
# 최적 정책 하나(칸마다 Q*가 가장 큰 행동 가운데 하나). 출발 칸에서 0→1→2→6→10→14→15(③번 길)
PI_STAR = {0: RIGHT, 1: RIGHT, 2: DOWN, 3: LEFT, 4: DOWN, 6: DOWN, 8: RIGHT, 9: DOWN, 10: DOWN, 13: RIGHT, 14: RIGHT}


# ------------------------------------------------------------------ 이야기 다시 만들기
def story_episode():
    """1.2의 이야기: 씨앗 520으로 무작위로 걸어 처음 성공한 판(30번째, 12걸음)과 그때까지 판마다 끝난 칸."""
    rng, env = np.random.default_rng(520), Meadow(seed=520)
    ends = []
    for k in range(1, 100):
        traj, end = walk(env, random_choice, rng)
        ends.append(traj[-1][3])
        if end == "goal":
            return k, traj, ends
    raise RuntimeError("no success")


def story_tables():
    k, traj, _ = story_episode()
    Q1 = write_scores(np.zeros((16, 4)), traj, 1.0)          # 할인 없이(γ = 1) 지나온 걸음 모두에
    Q9 = write_scores(np.zeros((16, 4)), traj, G_HAND)       # 할인율 γ = 0.9로 다시 정산
    return k, traj, Q1, Q9


def story_continue(Q9):
    """1.2: 할인 점수표에서 시작해 ε = 0.1로 이어서 배운다(씨앗 1013)."""
    return learn(60, G_HAND, 0.1, seed=1013, Q=Q9.copy())


def final_table():
    """1.2의 마지막 점수표: 처음부터 300판, ε를 1.0에서 200판에 걸쳐 0.05까지 줄인 대표 판(씨앗 10)."""
    return learn(300, G_HAND, linear_epsilon(1.0, 0.05, 200), seed=10)


def value_iteration_history(gamma=G_HAND, tol=1e-10):
    """rlstudy.frozenlake.value_iteration과 같은 계산을 하면서 훑기마다의 V를 모은다. hist[k] = V_k."""
    V, hist = np.zeros(16), [np.zeros(16)]
    while True:
        V2 = q_from_v(ENV, V, gamma).max(1)
        hist.append(V2)
        if np.abs(V2 - V).max() < tol:
            return hist
        V = V2


def path_of(policy, start=0, limit=20):
    """결정론적 정책 {칸: 행동}을 따라 걸은 칸 목록."""
    s, cells = start, [start]
    for _ in range(limit):
        (_, s2, r, done), = ENV.P[s][policy[s]]
        cells.append(s2)
        s = s2
        if done:
            break
    return cells


def ties(Q, s, eps=1e-9):
    return [a for a in range(4) if Q[s, a] >= Q[s].max() - eps]


def fmt(v, nd=3):
    if abs(v) < 1e-12:
        return "0"
    if abs(v - 1) < 1e-12:
        return "1"
    return f"{v:.{nd}f}"


def fmt_exact(v):
    """0.59049, 0.6561처럼 다섯째 자리 안에서 딱 떨어지면 그대로, 아니면 넷째 자리까지."""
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
        ls=1.35, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.12
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight,
                linespacing=ls, zorder=z + 0.1)


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


def hide_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


TUFTS = {}


def tuft_spots(s):
    """칸마다 풀잎 무늬 세 개의 자리(고정). 가운데와 왼쪽 위(칸 번호)는 비운다."""
    if s not in TUFTS:
        rng = np.random.default_rng(300 + s)
        pts = []
        while len(pts) < 3:
            px, py = rng.uniform(0.1, 0.9, 2)
            if (abs(px - 0.5) < 0.3 and abs(py - 0.5) < 0.3) or (px < 0.32 and py > 0.68):
                continue
            if any(abs(px - qx) < 0.18 and abs(py - qy) < 0.18 for qx, qy in pts):
                continue
            pts.append((px, py))
        TUFTS[s] = pts
    return TUFTS[s]


def draw_meadow(ax, x0=0.0, y0=0.0, size=1.0, values=None, vmax=1.0, numbers=True, fs_number=8.5, labels=True,
                fs_label=9.5, tufts=True, goal_label=True):
    """4×4 초원길. 칸 (r, c)는 x = x0 + c·size, y = y0 + (3 − r)·size에 놓는다(0행이 맨 위).
    values가 있으면 출발·풀밭 칸을 파랑 진하기로 칠한다(가치 히트맵). 구덩이는 갈색, 주인(목표)은 청록."""
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        if values is not None and ch in "SF":
            fc = VALUE_CMAP(min(values[s] / vmax, 1.0))
        else:
            fc = CELL_FILL[ch]
        ax.add_patch(Rectangle((x, y), size, size, fc=fc, ec="white", lw=2.5 * min(size, 1) ** 0.5, zorder=2.2))
        dark = ch == "H" or (values is not None and ch in "SF" and values[s] / vmax > 0.55)
        if tufts and values is None and ch == "F":
            for px, py in tuft_spots(s):
                bx, by = x + px * size, y + py * size
                for dx in (-0.045, 0.0, 0.045):
                    ax.plot([bx + dx * 0.4 * size, bx + dx * size], [by, by + (0.07 if dx == 0 else 0.055) * size],
                            color=BLADE, lw=1.1 * min(size, 1) ** 0.5, solid_capstyle="round", zorder=2.3)
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=fs_number,
                    color="#d8cfc6" if ch == "H" else ("white" if ch == "G" or dark else INK_2), zorder=3)
        if labels:
            if ch == "H":
                ax.text(x + 0.5 * size, y + 0.5 * size, "구덩이", ha="center", va="center", fontsize=fs_label,
                        color="white", zorder=3)
            elif ch == "G" and goal_label:
                ax.text(x + 0.5 * size, y + 0.5 * size, "주인", ha="center", va="center", fontsize=fs_label,
                        color="white", weight="bold", zorder=3)
            elif ch == "S" and values is None:
                ax.text(x + 0.93 * size, y + 0.93 * size, "출발", ha="right", va="top", fontsize=fs_number,
                        color=INK_2, zorder=3)
    ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6, zorder=3))


def cell_letters(ax, fs=11):
    """칸 가운데를 비운 그림(draw_meadow(labels=False))에서 구덩이·주인 칸에 이름만 적는다."""
    for s, ch in enumerate(CELLS):
        if ch in "HG":
            x, y = center(s)
            ax.text(x, y, "구덩이" if ch == "H" else "주인", ha="center", va="center", fontsize=fs, color="white",
                    weight="bold" if ch == "G" else "normal", zorder=3)


def draw_scores(ax, Q, x0=0.0, y0=0.0, size=1.0, fs=7.6, nd=3, frame=None, frame_color=AGENT):
    """점수표: 칸마다 네 방향 화살표와 그 옆의 점수. 가장 큰 방향은 보라로 굵게, 점수 0인 방향은 흐리게."""
    for s in NONTERMINAL:
        cx, cy = center(s, x0, y0, size)
        best = ties(Q, s) if Q[s].max() > 0 else []
        for a in range(4):
            dx, dy = VEC[a]
            v = Q[s, a]
            if a in best:
                col, lw, ms, tc, wt = AGENT, 2.2, 10, AGENT, "bold"
            elif v > 0:
                col, lw, ms, tc, wt = INK_2, 1.2, 7, INK, "normal"
            else:
                col, lw, ms, tc, wt = "#c9c9c9", 1.0, 6, "#b5b5b5", "normal"
            arrow(ax, (cx + 0.05 * dx * size, cy + 0.05 * dy * size), (cx + 0.17 * dx * size, cy + 0.17 * dy * size),
                  color=col, lw=lw, ms=ms, zorder=4, shrinkA=0, shrinkB=0)
            tx, ty = cx + 0.31 * dx * size, cy + 0.31 * dy * size
            ax.text(tx, ty, fmt(v, nd), ha="center", va="center", fontsize=fs, color=tc, weight=wt, zorder=5)
    if frame:
        for s in frame:
            r, c = divmod(s, 4)
            ax.add_patch(Rectangle((x0 + c * size + 0.025 * size, y0 + (3 - r) * size + 0.025 * size), 0.95 * size,
                                   0.95 * size, fill=False, ec=frame_color, lw=2.0, zorder=6))


def bori(ax, xy, r=0.17, zorder=6):
    """보리(에이전트): 보라 강아지 얼굴."""
    x, y = xy
    for sx in (-1, 1):
        ax.add_patch(Ellipse((x + sx * 0.78 * r, y + 0.62 * r), 0.62 * r, 1.0 * r, angle=sx * 28, fc=AGENT,
                             ec="white", lw=1.0, zorder=zorder))
    ax.add_patch(Circle(xy, r, fc=AGENT, ec="white", lw=1.2, zorder=zorder + 0.1))
    for sx in (-1, 1):
        ax.add_patch(Circle((x + sx * 0.36 * r, y + 0.15 * r), 0.15 * r, fc="white", ec="none", zorder=zorder + 0.2))
        ax.add_patch(Circle((x + sx * 0.36 * r, y + 0.12 * r), 0.08 * r, fc=INK, ec="none", zorder=zorder + 0.3))
    ax.add_patch(Ellipse((x, y - 0.32 * r), 0.3 * r, 0.22 * r, fc=INK, ec="none", zorder=zorder + 0.3))


def treat(ax, x, y, s=1.0):
    """간식(뼈다귀 모양, 청록). 흰 테두리를 둘러 청록 칸 위에서도 보이게 한다."""
    for fc, grow, z in (("white", 0.022, 6.0), (REWARD, 0.0, 6.1)):
        g = grow * s
        ax.add_patch(FancyBboxPatch((x - 0.12 * s - g, y - 0.03 * s - g), 0.24 * s + 2 * g, 0.06 * s + 2 * g,
                                    boxstyle=f"round,pad=0,rounding_size={0.03 * s + g}", fc=fc, ec="none",
                                    zorder=z))
        for dx in (-0.12, 0.12):
            for dy in (-0.035, 0.035):
                ax.add_patch(Circle((x + dx * s, y + dy * s), 0.04 * s + g, fc=fc, ec="none", zorder=z))


def owner(ax, x, y, s=1.0):
    """주인: 회색 사람 모양, 손에 청록 간식."""
    ax.add_patch(Circle((x, y + 0.42 * s), 0.13 * s, fc=NEUTRAL, ec="white", lw=1, zorder=5))
    ax.add_patch(FancyBboxPatch((x - 0.17 * s, y - 0.32 * s), 0.34 * s, 0.58 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.08 * s}", fc=NEUTRAL, ec="white", lw=1,
                                zorder=5))
    ax.plot([x - 0.15 * s, x - 0.42 * s], [y + 0.12 * s, y + 0.3 * s], color=NEUTRAL, lw=4 * s,
            solid_capstyle="round", zorder=4)
    treat(ax, x - 0.5 * s, y + 0.36 * s, s * 0.8)


def fence_mark(ax, s, a, x0=0.0, y0=0.0, size=1.0, color=INK_2, lw=2.2, frac=(0.18, 0.38)):
    """칸 s에서 행동 a가 울타리에 막힘: 짧은 선 끝에 가로막대(⊥ 모양)."""
    x, y = center(s, x0, y0, size)
    dx, dy = VEC[a]
    ax.plot([x + frac[0] * dx * size, x + frac[1] * dx * size], [y + frac[0] * dy * size, y + frac[1] * dy * size],
            color=color, lw=lw, solid_capstyle="butt", zorder=4)
    bx, by = x + (frac[1] + 0.02) * dx * size, y + (frac[1] + 0.02) * dy * size
    ax.plot([bx - 0.11 * dy * size, bx + 0.11 * dy * size], [by - 0.11 * dx * size, by + 0.11 * dx * size],
            color=color, lw=lw + 0.6, solid_capstyle="butt", zorder=4)


def step_tag(ax, x, y, t, fs=8.5, fc=AGENT):
    ax.text(x, y, str(t), ha="center", va="center", fontsize=fs, color="white", weight="bold", zorder=7,
            bbox=dict(boxstyle="circle,pad=0.18", fc=fc, ec="white", lw=0.8))


def draw_episode(ax, traj, x0=0.0, y0=0.0, size=1.0, fs=8.5, lw=2.0, ms=13):
    """한 판의 걸음을 화살표로 잇고 걸음 번호 t를 붙인다. 울타리에 막힌 걸음은 ⊥, 같은 길을 여러 번 지나면 나란히."""
    count, used = {}, {}
    for s, a, r, s2 in traj:
        if s != s2:
            key = (min(s, s2), max(s, s2))
            count[key] = count.get(key, 0) + 1
    offsets = {1: [0.0], 2: [-0.14, 0.14], 3: [-0.24, 0.0, 0.24]}
    for t, (s, a, r, s2) in enumerate(traj):
        xa, ya = center(s, x0, y0, size)
        if s == s2:                                   # 울타리에 막혀 제자리
            fence_mark(ax, s, a, x0, y0, size, color=AGENT, lw=2.0, frac=(0.2, 0.36))
            dx, dy = VEC[a]
            step_tag(ax, xa + (0.26 * dx - 0.16 * dy) * size, ya + (0.26 * dy + 0.16 * dx) * size, t, fs=fs)
            continue
        key = (min(s, s2), max(s, s2))
        i = used.get(key, 0)
        used[key] = i + 1
        off = offsets[count[key]][i]
        (k0x, k0y), (k1x, k1y) = center(key[0], x0, y0, size), center(key[1], x0, y0, size)
        cx, cy = (k1x - k0x) / size, (k1y - k0y) / size
        px, py = -cy * off * size, cx * off * size     # 칸 번호가 작은 쪽 → 큰 쪽 방향을 기준으로 옆으로 비킨다
        xb, yb = center(s2, x0, y0, size)
        dx, dy = (xb - xa) / size, (yb - ya) / size
        start = -0.12 if r > 0 else 0.15
        p0 = (xa + start * dx * size + px, ya + start * dy * size + py)
        stop = 0.53 if r > 0 else 0.15                  # 주인 칸으로 가는 화살표는 칸 경계에서 멈춘다(청록 위에서 안 보이므로)
        p1 = (xb - stop * dx * size + px, yb - stop * dy * size + py)
        col = REWARD if r > 0 else AGENT
        arrow(ax, p0, p1, color=col, lw=lw, ms=ms, zorder=5)
        step_tag(ax, p0[0] + 0.32 * (p1[0] - p0[0]), p0[1] + 0.32 * (p1[1] - p0[1]), t, fs=fs, fc=col)


# ------------------------------------------------------------------ 그림 1
def fig01_name_tags():
    """비유 그림: 1.2 이야기의 장면에 강화학습의 이름표를 붙인다."""
    fig = plt.figure(figsize=(16, 6.4))
    ax = fig.add_axes([0.0, 0.0, 0.47, 1.0])
    hide_axes(ax, (-3.0, 7.0), (-0.2, 4.4))
    draw_meadow(ax, fs_label=10, goal_label=False)
    bori(ax, center(0), r=0.2)
    owner(ax, 3.62, 0.45, s=0.72)

    def tag(xy_text, xy_point, text, w=2.6, side="left"):
        x, y = xy_text
        x0 = x - w if side == "left" else x
        box(ax, x0, y - 0.26, w, 0.52, text, fc=AGENT_SOFT, ec=AGENT, fs=10.5, lw=1.3, r=0.12, z=8)
        ax.plot([x, xy_point[0]], [y, xy_point[1]], color=AGENT, lw=1.2, zorder=7)
        ax.add_patch(Circle(xy_point, 0.05, fc=AGENT, ec="white", lw=0.8, zorder=9))

    x9, y9 = center(9)
    for a in range(4):
        dx, dy = VEC[a]
        arrow(ax, (x9 + 0.08 * dx, y9 + 0.08 * dy), (x9 + 0.36 * dx, y9 + 0.36 * dy), color=AGENT, lw=1.8, ms=11,
              zorder=6)
    tag((-0.25, 3.5), (0.3, 3.5), "보리 → 에이전트", w=2.5)
    ax.add_patch(Circle((0.115, 1.865), 0.11, fc="none", ec=AGENT, lw=1.6, zorder=9))   # 8번 칸의 번호
    ax.plot([-0.25, 0.005], [1.85, 1.85], color=AGENT, lw=1.2, zorder=7)
    tag((-0.25, 1.85), (-0.25, 1.85), "칸 번호 → 상태 $s$", w=2.6)
    tag((-0.25, 0.75), (x9 - 0.36, y9), "네 방향 → 행동 $a$", w=2.6)
    tag((4.25, 4.05), (4.0, 3.75), "초원길 전체 → 환경", w=2.75, side="right")
    tag((4.25, 2.5), (3.85, 2.2), "구덩이 → 판의 끝(종료)", w=2.75, side="right")
    tag((4.25, 1.0), (3.36, 0.8), "간식 → 보상 $r$", w=2.75, side="right")

    a2 = fig.add_axes([0.5, 0.0, 0.5, 1.0])
    a2.set_xlim(0, 10)
    a2.set_ylim(0, 11.2)
    a2.axis("off")
    a2.text(0.1, 10.75, "1.2의 이야기 말", ha="left", va="center", fontsize=12, color=INK_2, weight="bold")
    a2.text(5.35, 10.75, "이 장에서 붙이는 이름표", ha="left", va="center", fontsize=12, color=AGENT, weight="bold")
    a2.text(9.95, 10.75, "절", ha="right", va="center", fontsize=11, color=INK_2)
    rows = [("한 판, 판마다 다른 길", "에피소드, 확률 변수 $S_t, A_t, R_t$", "1"),
            ("규칙: 울타리면 제자리, 구덩이면 끝", "마르코프 결정 과정(MDP)", "2~4"),
            ("보리가 걷는 방식", "정책 $\\pi$", "5"),
            ("판이 끝난 뒤의 정산, 한 걸음마다 0.9배", "리턴 $G_t$, 할인율 $\\gamma$", "6"),
            ("점수표(칸마다 네 방향의 점수)", "행동 가치 $Q(s, a)$", "7"),
            ("점수 = 0.9 × 다음 칸의 가장 큰 점수", "벨만 방정식", "8~10"),
            ("점수가 가장 큰 쪽으로 걷기", "탐욕 정책, 정책 개선", "11"),
            ("걷기 ↔ 점수 적기의 되풀이", "일반화된 정책 반복(GPI)", "11"),
            ("지도를 다 아는 우리(초월자)의 계산", "동적 계획법, 가치 반복", "11"),
            ("지도 없이 직접 걸어 보며 배우기", "강화학습(모델 없는 학습)", "12"),
            ("가끔 아무 쪽으로, 갈수록 덜", "탐험과 활용, ε-탐욕, ε 감쇠", "13"),
            ("점수표를 배우고 가장 큰 쪽으로 걷기", "가치 기반 방법", "14")]
    for i, (story, name, sec) in enumerate(rows):
        y = 9.95 - i * 0.86
        box(a2, 0.1, y - 0.33, 4.6, 0.66, story, fc=NEUTRAL_FILL, ec="#cfcfcf", fs=10.3, r=0.1, ha="left")
        arrow(a2, (4.78, y), (5.27, y), color=AGENT, lw=1.6, ms=11)
        box(a2, 5.35, y - 0.33, 4.0, 0.66, name, fc=AGENT_SOFT, ec=AGENT, fs=10.6, r=0.1, ha="left", lw=1.3)
        a2.text(9.95, y, sec, ha="right", va="center", fontsize=10, color=INK_2)
    save(fig, "fig01_name_tags.png")


# ------------------------------------------------------------------ 그림 2
def fig02_agent_env_loop(traj):
    """에이전트(보리)와 환경(초원길)이 주고받는 고리, 그리고 30번째 판을 고리의 기록(궤적)으로 적은 줄."""
    fig, ax = plt.subplots(figsize=(12.5, 6.9))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-2.15, 5.1)
    ax.axis("off")
    box(ax, 0.4, 1.3, 3.2, 2.4, fc=AGENT_SOFT, ec=AGENT, lw=1.6, r=0.15)
    bori(ax, (0.98, 3.17), r=0.21)
    ax.text(2.3, 3.2, "에이전트(보리)", ha="center", va="center", fontsize=13.5, color=INK, weight="bold")
    ax.text(2.0, 2.45, "정책 $\\pi$", ha="center", fontsize=12, color=INK)
    ax.text(2.0, 1.85, "칸 번호를 보고 방향을 고른다", ha="center", fontsize=10, color=INK_2)
    box(ax, 8.3, 0.45, 3.8, 4.05, fc=NEUTRAL_FILL, ec=NEUTRAL, lw=1.6, r=0.15)
    ax.text(10.2, 4.1, "환경(봄날의 초원길)", ha="center", fontsize=13.5, color=INK, weight="bold")
    draw_meadow(ax, x0=9.35, y0=1.75, size=0.425, numbers=False, labels=False, tufts=False)
    ax.text(10.2, 1.35, "전이 $s' = f(s, a)$, 보상 $R(s, a)$", ha="center", fontsize=11, color=INK)
    ax.text(10.2, 0.85, "주인에게 닿으면 1, 아니면 0", ha="center", fontsize=10, color=INK_2)
    arrow(ax, (3.7, 3.3), (8.2, 3.3), color=AGENT, lw=2.2, ms=16)
    ax.text(5.95, 3.6, "행동 $a_t$  (← ↓ → ↑)", ha="center", fontsize=11.5, color=INK)
    ax.text(5.95, 2.95, "env.step(a)", ha="center", fontsize=10, color=INK_2, family=MONO)
    arrow(ax, (8.2, 1.75), (3.7, 1.75), color=INK_2, lw=2.2, ms=16)
    ax.text(5.95, 2.05, "다음 상태 $s_{t+1}$ (칸 번호)", ha="center", fontsize=11, color=INK)
    arrow(ax, (8.2, 1.2), (3.7, 1.2), color=REWARD, lw=2.2, ms=16)
    ax.text(5.95, 0.82, "보상 $r_t$ (주인에게 닿으면 1)", ha="center", fontsize=11, color=INK)
    ax.text(6.25, 4.75, "한 바퀴가 한 걸음(스텝): $s_t \\rightarrow a_t \\rightarrow (r_t,\\ s_{t+1}) \\rightarrow a_{t+1}"
            " \\rightarrow \\cdots$", ha="center", fontsize=12, color=INK)
    ax.text(0.4, -0.25, "1.2의 30번째 판을 고리의 기록(궤적)으로 적으면", ha="left", va="center", fontsize=11,
            color=INK, weight="bold")
    xs = np.linspace(0.75, 11.55, len(traj))
    for t, ((s, a, r, s2), x) in enumerate(zip(traj, xs)):
        fc = REWARD_SOFT if r > 0 else "white"
        ec = REWARD if r > 0 else "#c8c8c8"
        box(ax, x - 0.42, -1.5, 0.84, 0.95, "", fc=fc, ec=ec, r=0.08, lw=1.1)
        ax.text(x, -0.73, f"$t$={t}", ha="center", va="center", fontsize=8.5, color=INK_2)
        ax.text(x, -1.0, f"{s}{ARROWS[a]}", ha="center", va="center", fontsize=11.5, color=AGENT, weight="bold")
        ax.text(x, -1.32, f"$r$={r:g}", ha="center", va="center", fontsize=9, color=INK if r > 0 else INK_2,
                weight="bold" if r > 0 else "normal")
    ax.text(12.05, -1.0, "→ 15", ha="left", va="center", fontsize=11, color=REWARD, weight="bold")
    ax.text(0.4, -1.85, "칸마다 위: 걸음 번호 $t$, 가운데: 상태 $s_t$와 행동 $a_t$, 아래: 보상 $r_t$.  "
            "보상은 마지막 걸음에만 1이다.", ha="left", va="center", fontsize=10, color=INK_2)
    save(fig, "fig02_agent_env_loop.png")


# ------------------------------------------------------------------ 그림 3
def transition_kinds():
    """(칸, 행동) 짝 44개를 결과에 따라 나눈다: 풀밭/울타리/구덩이/주인."""
    kinds = {"grass": [], "fence": [], "pit": [], "goal": []}
    for s in NONTERMINAL:
        for a in range(4):
            (p, s2, r, done), = ENV.P[s][a]
            k = "fence" if s2 == s else ("goal" if r > 0 else ("pit" if done else "grass"))
            kinds[k].append((s, a, s2))
    return kinds


def fig03_transition_rule():
    """전이 함수 s' = f(s, a)와 보상 함수 R(s, a): 칸마다 네 행동의 결과."""
    kinds = transition_kinds()
    color = {"grass": AGENT, "pit": DANGER, "goal": REWARD, "fence": INK_2}
    fig, ax = plt.subplots(figsize=(12, 6.6))
    hide_axes(ax, (-0.1, 10.2), (-0.45, 4.1))
    draw_meadow(ax, labels=False, tufts=False, fs_number=9)
    cell_letters(ax, fs=10.5)
    for k, items in kinds.items():
        for s, a, s2 in items:
            if k == "fence":
                fence_mark(ax, s, a, frac=(0.18, 0.38))
                continue
            (x, y), (dx, dy) = center(s), VEC[a]
            off = 0.1                                   # 진행 방향의 왼쪽 차선: 마주 오는 화살표와 겹치지 않게
            px, py = -dy * off, dx * off
            end = 0.47 if k == "goal" else 0.74         # 주인 칸으로 가는 화살표는 칸 경계에서 멈춘다(청록 위에서 안 보이므로)
            beg = 0.02 if k == "goal" else 0.17
            arrow(ax, (x + beg * dx + px, y + beg * dy + py), (x + end * dx + px, y + end * dy + py),
                  color=color[k], lw=2.0 if k == "grass" else 2.6, ms=13, zorder=4)
    lx = 4.6
    items = [("grass", f"다른 풀밭 칸으로 한 칸 ({len(kinds['grass'])}개)", "보상 0, 판이 이어진다"),
             ("fence", f"울타리에 막혀 제자리 ({len(kinds['fence'])}개)", "보상 0, 칸은 그대로, 판이 이어진다"),
             ("pit", f"구덩이로 ({len(kinds['pit'])}개)", "보상 0, 판이 끝난다(종료)"),
             ("goal", f"주인에게 ({len(kinds['goal'])}개: 14번 칸의 → 뿐)", "보상 1, 판이 끝난다(종료)")]
    for i, (k, t1, t2) in enumerate(items):
        y = 3.5 - i * 0.78
        if k == "fence":
            ax.plot([lx, lx + 0.42], [y, y], color=INK_2, lw=2.2, solid_capstyle="butt")
            ax.plot([lx + 0.44, lx + 0.44], [y - 0.11, y + 0.11], color=INK_2, lw=2.8)
        else:
            arrow(ax, (lx, y), (lx + 0.5, y), color=color[k], lw=2.4, ms=14)
        ax.text(lx + 0.7, y + 0.12, t1, ha="left", va="center", fontsize=11, color=INK)
        ax.text(lx + 0.7, y - 0.2, t2, ha="left", va="center", fontsize=9.5, color=INK_2)
    ax.text(lx, 0.42, "전이 함수 $s' = f(s, a)$: (칸, 행동)마다 다음 칸이 꼭 하나", ha="left", fontsize=10.5,
            color=INK)
    ax.text(lx, 0.02, "보상 함수 $R(s, a)$: $f(s, a) = 15$이면 1, 아니면 0", ha="left", fontsize=10.5, color=INK)
    ax.text(lx, -0.38, "풀밭·출발 칸 11개 × 행동 4개 = (칸, 행동) 짝 44개", ha="left", fontsize=10, color=INK_2)
    save(fig, "fig03_transition_rule.png")


# ------------------------------------------------------------------ 그림 4
def fig04_policies(eps=0.1):
    """정책 세 가지: 무작위 정책, 결정론적 정책(최적 정책 π*), ε-탐욕 정책(π*에 ε = 0.1)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.9), gridspec_kw={"wspace": 0.06})
    for ax in axes:
        hide_axes(ax, (-0.1, 4.1), (-1.35, 4.1))
        draw_meadow(ax, labels=False, tufts=False)
        cell_letters(ax, fs=10)
    on_path = path_of(PI_STAR)

    ax = axes[0]
    for s in NONTERMINAL:
        x, y = center(s)
        for a in range(4):
            dx, dy = VEC[a]
            arrow(ax, (x + 0.08 * dx, y + 0.08 * dy), (x + 0.33 * dx, y + 0.33 * dy), color=AGENT, lw=1.5, ms=10,
                  zorder=4)
        ax.text(x + 0.27, y + 0.27, "1/4", ha="center", va="center", fontsize=7.5, color=INK_2)
    ax.set_title("(가) 확률적 정책: 무작위 정책\n$\\pi(a \\mid s) = 1/4$", pad=6)
    ax.text(2, -0.45, "1.2의 처음 30판이 이렇게 걸었다", ha="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(2, -0.92, "모든 칸에서 네 방향을 똑같이 1/4씩 고른다", ha="center", fontsize=10, color=INK_2)

    ax = axes[1]
    for s, a in PI_STAR.items():
        x, y = center(s)
        dx, dy = VEC[a]
        on = s in on_path
        arrow(ax, (x - 0.28 * dx, y - 0.28 * dy), (x + 0.3 * dx, y + 0.3 * dy),
              color=AGENT if on else AGENT_LIGHT, lw=3.0 if on else 1.8, ms=21 if on else 15, zorder=4)
    ax.set_title("(나) 결정론적 정책: 최적 정책 $\\pi^{*}$ 하나\n$a = \\pi(s)$", pad=6)
    ax.text(2, -0.45, "칸마다 화살표 하나. 0→1→2→6→10→14→15", ha="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(2, -0.92, "진한 화살표는 출발 칸에서 실제로 지나는 칸", ha="center", fontsize=10, color=INK_2)

    ax = axes[2]
    big, small = 1 - eps + eps / 4, eps / 4
    for s, g in PI_STAR.items():
        x, y = center(s)
        for a in range(4):
            dx, dy = VEC[a]
            if a == g:
                arrow(ax, (x + 0.06 * dx, y + 0.06 * dy), (x + 0.4 * dx, y + 0.4 * dy), color=AGENT, lw=3.0, ms=18,
                      zorder=4)
            else:
                arrow(ax, (x + 0.06 * dx, y + 0.06 * dy), (x + 0.25 * dx, y + 0.25 * dy), color=AGENT_LIGHT, lw=1.0,
                      ms=7, zorder=4)
    x, y = center(0)
    ax.text(x + 0.3, y + 0.17, f"{big:.3f}", ha="center", va="bottom", fontsize=8.5, color=AGENT, weight="bold",
            zorder=6)
    ax.text(x - 0.33, y + 0.06, f"{small:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK_2, zorder=6)
    ax.text(x + 0.0, y - 0.38, f"{small:.3f}", ha="center", va="center", fontsize=7.5, color=INK_2, zorder=6)
    ax.set_title(f"(다) 확률적 정책: ε-탐욕 정책(ε = {eps})\n$\\pi(a \\mid s)$", pad=6)
    ax.text(2, -0.45, f"굵은 화살표 {big:.3f}, 가는 화살표 {small:.3f}씩", ha="center", fontsize=11.5, color=INK,
            weight="bold")
    ax.text(2, -0.92, "(나)를 따르되, 열 번에 한 번은 네 방향 가운데 아무거나", ha="center", fontsize=10, color=INK_2)
    axes[1].text(2, -1.5, "세 정책 모두 같은 결정론적 초원길을 걷는다. 무작위인 것은 보리의 선택뿐이고, "
                 "풀밭은 늘 내디딘 대로 한 칸 보낸다.", ha="center", va="top", fontsize=10.5, color=INK_2)
    save(fig, "fig04_policies.png")


# ------------------------------------------------------------------ 그림 5
def fig05_return_settlement(traj):
    """30번째 판의 정산: 길(왼쪽)과, 걸음마다의 리턴 G_t를 γ = 1, 0.9, 0으로 나란히(오른쪽)."""
    T = len(traj)
    G = {g: discounted_returns(traj, g) for g in (1.0, G_HAND, 0.0)}
    fig = plt.figure(figsize=(15, 5.9))
    ax = fig.add_axes([0.0, 0.05, 0.3, 0.85])
    hide_axes(ax, (-0.1, 4.1), (-0.45, 4.1))
    draw_meadow(ax, labels=False, tufts=False)
    cell_letters(ax, fs=9.5)
    draw_episode(ax, traj, fs=8)
    ax.text(2, -0.2, "동그라미 숫자는 걸음 번호 $t$, ⊥는 울타리에 막힌 걸음", ha="center", va="top", fontsize=9.5,
            color=INK_2)
    ax.set_title("1.2의 30번째 판(12걸음)", fontsize=12, color=INK, pad=6)

    a2 = fig.add_axes([0.36, 0.16, 0.63, 0.7])
    t = np.arange(T)
    w = 0.27
    styles = [(1.0, "#c8c8c8", "$\\gamma$ = 1 (할인 없음)"), (G_HAND, AGENT, "$\\gamma$ = 0.9"),
              (0.0, REWARD, "$\\gamma$ = 0 (바로 받은 보상만)")]
    for j, (g, col, lab) in enumerate(styles):
        a2.bar(t + (j - 1) * w, G[g], w, color=col, label=lab, zorder=3)
    for i in range(T):
        a2.text(i, G[G_HAND][i] + 0.03, fmt(G[G_HAND][i], 2), ha="center", va="bottom", fontsize=8.6, color=AGENT,
                weight="bold", zorder=4)
    for i in (5, 7):
        a2.annotate("", xy=(i, G[G_HAND][i] + 0.12), xytext=(6, 1.04),
                    arrowprops=dict(arrowstyle="-|>", color=DANGER, lw=1.2), zorder=5)
    a2.text(6, 1.06, "같은 6↓가 두 번: 0.53과 0.66 → 점수표에는 큰 값", ha="center", va="bottom", fontsize=9.5,
            color=INK, bbox=dict(boxstyle="round,pad=0.25", fc=DANGER_SOFT, ec=DANGER, lw=1), zorder=6)
    a2.set_xticks(t)
    a2.set_xticklabels([f"$t$={i}\n{s}{ARROWS[a]}" for i, (s, a, _, _) in enumerate(traj)], fontsize=9.5)
    a2.set_ylim(0, 1.25)
    a2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a2.set_xlim(-0.6, T - 0.4)
    a2.set_ylabel("리턴 $G_t$")
    a2.legend(loc="upper left", fontsize=9.5, frameon=False, ncol=3, bbox_to_anchor=(0.0, 1.13))
    a2.text(1.0, 1.1, "끝에서부터 거꾸로: $G_t = r_t + \\gamma\\, G_{t+1}$", ha="right", va="center",
            fontsize=11, color=INK, transform=a2.transAxes)
    tidy(a2)
    save(fig, "fig05_return_settlement.png")


# ------------------------------------------------------------------ 그림 6
def fig06_score_tables(Q9, Qfinal, Qstar):
    """점수표 세 장: 30번째 판 뒤(γ = 0.9), 1.2의 마지막 점수표(대표 판 300판 뒤), 최적 행동 가치 Q*."""
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 8.3), gridspec_kw={"wspace": 0.05})
    path_final = greedy_path(Qfinal)
    titles = ["(가) 30번째 판 하나를 정산한 점수표\n(1.2, $\\gamma$ = 0.9)",
              "(나) 1.2의 마지막 점수표\n(ε를 줄이며 300판, 대표 판)",
              "(다) 최적 행동 가치 $Q^{*}$\n(지도를 알고 계산, 11절)"]
    notes = [("겪은 리턴을 적었다. 걷지 않은 방향은 0", "탐욕 길: 0→1→2→6→10→9→13→14→15 (8걸음)"),
             ("보라 테두리: 탐욕 길 위의 칸", "길에서 고른 방향의 점수는 (다)와 같고, 나머지는 같거나 작다"),
             ("참값. 칸마다 가장 큰 점수가 최적 행동", "0번·9번은 두 방향이 같은 점수(동점)")]
    for ax, Q, title, (n1, n2), frame in zip(axes, (Q9, Qfinal, Qstar), titles, notes,
                                             (None, path_final[:-1], None)):
        hide_axes(ax, (-0.05, 4.05), (-0.95, 4.05))
        draw_meadow(ax, labels=False, tufts=False, fs_number=8)
        cell_letters(ax, fs=10)
        draw_scores(ax, Q, fs=7.6, frame=frame)
        ax.set_title(title, fontsize=12, pad=6)
        ax.text(2, -0.3, n1, ha="center", va="center", fontsize=10.2, color=INK)
        ax.text(2, -0.68, n2, ha="center", va="center", fontsize=10.2, color=INK_2)
    save(fig, "fig06_score_tables.png")


# ------------------------------------------------------------------ 그림 7
def fig07_bellman(Qfinal, Qstar):
    """벨만 방정식. (가) 1.2의 마지막 점수표에서 탐욕 길 위의 점수가 '0.9 × 다음 칸의 가장 큰 점수'로 이어진다.
    (나) Q*(9, ↓) 하나를 이웃 칸(13번)의 네 점수로 계산한다."""
    fig = plt.figure(figsize=(15, 8.4))
    ax = fig.add_axes([0.0, 0.52, 1.0, 0.46])
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    path = greedy_path(Qfinal)
    xs = np.linspace(1.0, 11.6, len(path) - 1)
    ax.text(0.15, 3.35, "(가) 1.2의 마지막 점수표, 탐욕 길 0→1→2→6→10→14→15 위의 점수", ha="left", va="center",
            fontsize=12, color=INK, weight="bold")
    for i, (s, x) in enumerate(zip(path[:-1], xs)):
        a = int(np.argmax(Qfinal[s]))
        box(ax, x - 0.75, 1.55, 1.5, 1.15, "", fc=AGENT_SOFT, ec=AGENT, r=0.1, lw=1.4)
        ax.text(x, 2.42, f"$Q$({s}, {ARROWS[a]})", ha="center", va="center", fontsize=11, color=INK)
        ax.text(x, 1.9, fmt_exact(Qfinal[s, a]), ha="center", va="center", fontsize=13.5, color=AGENT, weight="bold")
        if i + 1 < len(path) - 1:
            arrow(ax, (xs[i + 1] - 0.8, 2.12), (x + 0.8, 2.12), color=INK_2, lw=1.4, ms=12)
            ax.text((x + xs[i + 1]) / 2, 2.32, "×0.9", ha="center", va="bottom", fontsize=10, color=INK_2)
            s2 = path[i + 1]
            ax.text(x, 1.15, f"= 0 + 0.9 × max $Q$({s2}, ·)\n= 0.9 × {fmt_exact(Qfinal[s2].max())}", ha="center",
                    va="top", fontsize=9.2, color=INK, linespacing=1.5)
        else:
            ax.text(x, 1.15, "= 1 + 0\n(보상 1, 판이 끝남)", ha="center", va="top", fontsize=9.2, color=INK,
                    linespacing=1.5)
    xg = 13.95
    box(ax, xg - 0.6, 1.6, 1.2, 1.05, "주인\n(15번)", fc=REWARD, ec=REWARD, color="white", fs=10.5, weight="bold",
        r=0.1)
    arrow(ax, (xg - 0.65, 2.12), (xs[-1] + 0.8, 2.12), color=REWARD, lw=1.6, ms=12)
    ax.text((xs[-1] + xg) / 2, 2.32, "보상 1", ha="center", va="bottom", fontsize=10, color=REWARD, weight="bold")
    ax.text(0.15, 0.12, "점수가 주인 쪽에서부터 한 걸음마다 0.9배씩 줄어든다. 길 위의 여섯 칸 모두에서 "
            "'내 점수 = 보상 + 0.9 × 다음 칸의 가장 큰 점수'가 맞는다.", ha="left", va="center", fontsize=10.5,
            color=INK_2)

    b = fig.add_axes([0.0, 0.0, 1.0, 0.5])
    b.set_xlim(0, 15)
    b.set_ylim(-0.3, 4.4)
    b.axis("off")
    b.text(0.15, 4.15, "(나) 최적 행동 가치 하나 계산하기: $Q^{*}(9, \\downarrow)$", ha="left", va="center",
           fontsize=12, color=INK, weight="bold")
    box(b, 0.6, 1.7, 2.6, 1.3, "9번 칸에서 ↓\n$Q^{*}(9, \\downarrow)$ = ?", fc=AGENT_SOFT, ec=AGENT, fs=11.5, lw=1.4)
    arrow(b, (3.3, 2.35), (4.6, 2.35), color=AGENT, lw=2.0, ms=14)
    b.text(3.95, 2.6, "$f(9, \\downarrow) = 13$", ha="center", va="bottom", fontsize=10, color=INK)
    b.text(3.95, 2.1, "보상 0", ha="center", va="top", fontsize=10, color=INK_2)
    box(b, 4.7, 1.75, 1.6, 1.2, "13번 칸", fc=GRASS, ec="#b9d6a0", fs=11.5, lw=1.2)
    s2 = 13
    labels = {LEFT: "← 12번 구덩이", DOWN: "↓ 울타리, 제자리", RIGHT: "→ 14번 칸", UP: "↑ 9번 칸"}
    ys = [3.45, 2.65, 1.85, 1.05]
    best = int(np.argmax(Qstar[s2]))
    for a, y in zip((LEFT, DOWN, RIGHT, UP), ys):
        on = a == best
        arrow(b, (6.4, 2.35), (7.35, y), color=AGENT if on else INK_3, lw=2.0 if on else 1.2, ms=12)
        b.text(7.45, y, f"{labels[a]}:  $Q^{{*}}$(13, {ARROWS[a]}) = {fmt_exact(Qstar[s2, a])}", ha="left",
               va="center", fontsize=10.8, color=AGENT if on else INK, weight="bold" if on else "normal")
    vals = ", ".join(fmt_exact(Qstar[s2, a]) for a in (LEFT, DOWN, RIGHT, UP))
    box(b, 6.6, -0.2, 8.0, 0.85, f"$Q^{{*}}(9, \\downarrow)$ = 0 + 0.9 × max({vals}) = 0.9 × "
        f"{fmt_exact(Qstar[s2].max())} = {fmt_exact(Qstar[9, DOWN])}", fc="white", ec=REWARD, fs=11, lw=1.5)
    b.text(11.9, 2.35, "가장 큰 점수만\n골라 0.9를 곱한다", ha="left", va="center", fontsize=10.5, color=INK_2,
           linespacing=1.5)
    save(fig, "fig07_bellman.png")


# ------------------------------------------------------------------ 그림 8
def fig08_gpi(k30, hist_cont, Q9):
    """GPI. (가) 평가 ↔ 개선의 고리(이야기 말과 정식 이름). (나) 1.2의 이야기에서 판마다 탐욕 길의 걸음 수."""
    fig = plt.figure(figsize=(15.5, 5.6))
    ax = fig.add_axes([0.0, 0.0, 0.4, 1.0])
    ax.set_xlim(-1.6, 11.6)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    box(ax, 2.9, 5.25, 4.2, 1.35, "정책 $\\pi$\n(보리가 걷는 방식)", fc=AGENT_SOFT, ec=AGENT, fs=11.5, lw=1.4)
    box(ax, 2.9, 1.05, 4.2, 1.35, "행동 가치 $Q$\n(점수표)", fc=VALUE_SOFT, ec=VALUE_DARK, fs=11.5, lw=1.4)
    ax.add_patch(FancyArrowPatch((7.2, 5.7), (7.2, 1.9), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                                 mutation_scale=17, color=INK_2, lw=1.8))
    ax.add_patch(FancyArrowPatch((2.8, 1.9), (2.8, 5.7), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                                 mutation_scale=17, color=AGENT, lw=1.8))
    ax.text(10.2, 3.8, "정책 평가\n\n판을 걷고\n지나온 걸음에\n점수를 적는다", ha="center", va="center", fontsize=10.5,
            color=INK, linespacing=1.35)
    ax.text(-0.2, 3.8, "정책 개선\n\n점수가 가장 큰\n쪽으로 걷는다\n(탐욕 정책)", ha="center", va="center", fontsize=10.5,
            color=INK, linespacing=1.35)
    ax.text(5.0, 3.8, "되풀이하면\n$\\pi^{*}$와 $Q^{*}$에서\n멈춘다", ha="center", va="center", fontsize=11, color=INK,
            weight="bold", linespacing=1.4)
    ax.text(5.0, 0.35, "일반화된 정책 반복(GPI)", ha="center", va="center", fontsize=11.5, color=INK_2)

    a2 = fig.add_axes([0.46, 0.16, 0.53, 0.72])
    n_show = 70
    steps = [np.nan] * (k30 - 1) + [len(greedy_path(Q9)) - 1] + [h["greedy_steps"] for h in hist_cont]
    ends = ["hole"] * (k30 - 1) + ["goal"] + [h["end"] for h in hist_cont]
    x = np.arange(1, n_show + 1)
    y = np.array([np.nan if v is None else v for v in steps[:n_show]], dtype=float)
    a2.axvspan(0.5, k30 - 0.5, color=NEUTRAL_FILL, zorder=0)
    a2.text(k30 / 2, 11.0, "점수표가 비어 있다\n→ 무작위로 걷는다\n(29판 모두 구덩이)", ha="center", va="center",
            fontsize=10, color=INK_2, linespacing=1.4)
    a2.step(x, y, where="post", color=AGENT, lw=2.4, zorder=3)
    a2.plot(x, y, "o", color=AGENT, ms=3.2, zorder=4)
    for xi, e in zip(x, ends[:n_show]):
        a2.plot(xi, 0.8, "o", ms=4.2, color=REWARD if e == "goal" else PIT, zorder=4)
    k6 = next(h["episode"] for h in hist_cont if h["greedy_steps"] == 6) + k30
    a2.annotate(f"{k30}번째 판: 처음 성공(12걸음)\n점수를 적으니 탐욕 길 8걸음", xy=(k30, 8), xytext=(k30 + 2, 11.4),
                fontsize=10, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.1), va="center",
                linespacing=1.5)
    a2.annotate(f"{k6}번째 판: 10번 칸에서 ↓를 해 봄(탐험)\n→ 탐욕 길 6걸음(가장 짧은 길)", xy=(k6, 6),
                xytext=(k6 - 9, 3.4), fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.1), va="center", ha="center", linespacing=1.5)
    a2.set_xlim(0, n_show + 1)
    a2.set_ylim(0, 13.5)
    a2.set_yticks([0, 2, 4, 6, 8, 10, 12])
    a2.set_xlabel("판 번호(1.2의 이야기: 31번째 판부터 ε = 0.1로 탐험)")
    a2.set_ylabel("그 판 뒤 탐욕 길의 걸음 수")
    a2.set_title("이야기 속 GPI: 판마다 평가(점수 적기) 한 번, 개선(탐욕 길) 한 번", loc="left", fontsize=11.5)
    a2.plot([], [], "o", color=REWARD, ms=5, label="그 판이 주인에게 닿음")
    a2.plot([], [], "o", color=PIT, ms=5, label="그 판이 구덩이에 빠짐")
    a2.legend(loc="upper right", fontsize=9, frameon=False)
    tidy(a2)
    save(fig, "fig08_gpi.png")


# ------------------------------------------------------------------ 그림 9
def fig09_epsilon():
    """(가) ε-탐욕에서 행동마다 고를 확률. (나) ε를 1.0에서 200판에 걸쳐 0.05까지 곧게 줄이기."""
    fig = plt.figure(figsize=(14.5, 5.0))
    a1 = fig.add_axes([0.0, 0.12, 0.42, 0.76])
    eps_list = [0.0, 0.1, 0.5, 1.0]
    w = 0.19
    order = [LEFT, DOWN, RIGHT, UP]
    for i, a in enumerate(order):
        vals = [(1 - e + e / 4) if a == RIGHT else e / 4 for e in eps_list]
        a1.bar(np.arange(4) + (i - 1.5) * w, vals, w, color=AGENT if a == RIGHT else AGENT_LIGHT, zorder=3,
               edgecolor="white", linewidth=1.2,
               label="→ (점수가 가장 큰 방향)" if a == RIGHT else ("← ↓ ↑ (나머지 세 방향)" if i == 0 else None))
    for j, e in enumerate(eps_list):
        g = 1 - e + e / 4
        a1.text(j + 0.5 * w, g + 0.02, f"{g:.3g}", ha="center", va="bottom", fontsize=9.5, color=AGENT, weight="bold")
        if 0 < e < 1:
            a1.text(j - 1.5 * w, e / 4 + 0.02, f"{e / 4:.3g}", ha="center", va="bottom", fontsize=8.5, color=INK_2)
    a1.set_xticks(range(4))
    a1.set_xticklabels([f"ε = {e:g}" + ("\n(탐욕)" if e == 0 else ("\n(무작위)" if e == 1 else "")) for e in eps_list])
    a1.set_ylim(0, 1.15)
    a1.set_ylabel("그 행동을 고를 확률 $\\pi(a \\mid s)$")
    a1.set_title("(가) ε-탐욕: 한 칸에서 네 방향을 고를 확률", loc="left", fontsize=11.5)
    a1.legend(loc="upper right", fontsize=9.5, frameon=False)
    tidy(a1)

    a2 = fig.add_axes([0.5, 0.12, 0.5, 0.76])
    k = np.arange(1, 301)
    sched = linear_epsilon(1.0, 0.05, 200)
    e = np.array([sched(i) for i in k])
    a2.plot(k, e, color=AGENT, lw=2.6, label="곧게 줄이기: 1.0 → 0.05 (200판)", zorder=3)
    a2.axhline(0.5, color=AGENT_MID, lw=1.4, ls="--", label="ε = 0.5 고정")
    a2.axhline(0.1, color=INK_3, lw=1.4, ls=":", label="ε = 0.1 고정")
    for kk in (1, 101):
        a2.plot(kk, sched(kk), "o", color=AGENT, ms=6, zorder=4)
        a2.text(kk + 4, sched(kk) + 0.03, f"{kk}번째 판: {sched(kk):.3f}", ha="left", va="bottom", fontsize=9.8,
                color=INK)
    a2.plot(200, sched(200), "o", color=AGENT, ms=6, zorder=4)
    a2.annotate("200번째 판부터\n바닥값 0.05", xy=(200, 0.05), xytext=(207, 0.3), fontsize=9.8, color=INK,
                linespacing=1.4, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))
    a2.axvspan(250.5, 300.5, color=REWARD_SOFT, zorder=0)
    a2.text(275.5, 0.83, "마지막\n50판", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.3)
    a2.set_xlim(0, 305)
    a2.set_ylim(0, 1.08)
    a2.set_xlabel("판 번호 $k$")
    a2.set_ylabel("ε (아무 방향이나 고를 확률)")
    a2.set_title("(나) ε 감쇠: 처음에는 탐험을 많이, 갈수록 활용을 많이", loc="left", fontsize=11.5)
    a2.legend(loc="upper right", fontsize=9.5, frameon=False, bbox_to_anchor=(0.84, 1.0))
    tidy(a2)
    save(fig, "fig09_epsilon.png")


# ------------------------------------------------------------------ 그림 10
def fig10_value_iteration():
    """가치 반복 훑기 1~6회(γ = 0.9). 주인의 보상이 훑기 한 번에 한 칸씩 거꾸로 번진다. 마지막 판에 최적 행동."""
    hist = value_iteration_history()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 9.2), gridspec_kw={"wspace": 0.1, "hspace": 0.2})
    for k, ax in zip(range(1, 7), axes.flat):
        V, prev = hist[k], hist[k - 1]
        hide_axes(ax, (-0.05, 4.05), (-0.05, 4.05))
        last = k == 6
        draw_meadow(ax, values=V, labels=False, tufts=False)
        cell_letters(ax, fs=9.5)
        for s in NONTERMINAL:
            x, y = center(s)
            dark = V[s] > 0.55
            ax.text(x + 0.04, y + (0.1 if last else 0.0), fmt_exact(V[s]), ha="center", va="center",
                    fontsize=9.6 if len(fmt_exact(V[s])) > 5 else 10.5,
                    color="white" if dark else (INK_3 if V[s] == 0 else INK), zorder=4)
        new = [s for s in NONTERMINAL if prev[s] == 0 and V[s] > 0]
        for s in new:
            r, c = divmod(s, 4)
            ax.add_patch(Rectangle((c + 0.05, 3 - r + 0.05), 0.9, 0.9, fc="none", ec=REWARD, lw=3.0, zorder=6))
        if last:
            Q = q_from_v(ENV, V, G_HAND)
            for s in NONTERMINAL:
                x, y = center(s)
                col = "white" if V[s] > 0.55 else INK
                for a in ties(Q, s):
                    dx, dy = VEC[a]
                    arrow(ax, (x + 0.03 * dx, y - 0.22 + 0.03 * dy), (x + 0.24 * dx, y - 0.22 + 0.2 * dy),
                          color=col, lw=1.6, ms=10, zorder=5, shrinkA=0, shrinkB=0)
        names = ", ".join(f"{s}번" for s in new)
        ax.set_title(f"훑기 {k}회" + (" (완성)" if last else "") + f"\n새로 값이 생긴 칸: {names}", fontsize=11.5,
                     pad=5)
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("$V_k(s) = \\max_a Q_k(s, a)$", color=INK_2)
    cb.outline.set_edgecolor("#c8c8c8")
    fig.text(0.45, 0.06, "청록 테두리: 이번 훑기에 처음 0이 아닌 값을 받은 칸.  7회째 훑기에서는 바뀌는 칸이 없어 멈춘다.",
             ha="center", va="center", fontsize=10.5, color=INK_2)
    save(fig, "fig10_value_iteration.png")


# ------------------------------------------------------------------ 본문의 숫자
# ------------------------------------------------------------------ 그림 11~17(1.3 다시 짜기: 흐름, 확률 변수, MDP, 벨만, 풀이 지도)
ENV_GRAY = "#e6e6e6"     # 환경(전이 확률)의 바탕: STYLE_GUIDE의 #efefef보다 한 단계 진하게(흰 바탕에서 보이도록)


def random_policy_values(gamma=G_HAND):
    V = policy_evaluation(ENV, np.full((16, 4), 0.25), gamma)
    return V, q_from_v(ENV, V, gamma)


def state_distribution(steps=2):
    """무작위 정책으로 출발 칸에서 걸을 때 S_1, S_2, …의 분포(구덩이·주인에 닿으면 그 칸에 머문다고 본다)."""
    dist = np.zeros(16)
    dist[0] = 1.0
    out = []
    for _ in range(steps):
        nxt = np.zeros(16)
        for s in range(16):
            if dist[s] == 0:
                continue
            if CELLS[s] in "HG":
                nxt[s] += dist[s]
                continue
            for a in range(4):
                for p, s2, _, _ in ENV.P[s][a]:
                    nxt[s2] += dist[s] * 0.25 * p
        dist = nxt
        out.append(dist.copy())
    return out


def story_first_episodes(n=3):
    """1.2의 이야기(씨앗 520)에서 처음 n판과 30번째 판의 기록."""
    rng, env = np.random.default_rng(520), Meadow(seed=520)
    eps = []
    for k in range(1, 31):
        traj, _ = walk(env, random_choice, rng)
        eps.append(traj)
    return [(i + 1, eps[i]) for i in range(n)] + [(30, eps[29])]


# ------------------------------------------------------------------ 그림 11: 이 장의 흐름
def fig11_chapter_flow():
    fig, ax = plt.subplots(figsize=(14.2, 5.0))
    hide_axes(ax, (0, 14.2), (0, 5.0))
    W, H = 2.35, 1.75
    ys = 2.55
    items = [
        ("① 문제", "시간을 따라 이어지는\n확률 변수", r"$S_t,\ A_t,\ R_t$", "1절", NEUTRAL_FILL, NEUTRAL),
        ("② 문제의 틀", "마르코프 결정 과정\n(MDP)", r"$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$", "2~4절", NEUTRAL_FILL,
         NEUTRAL),
        ("③ 목표", "기대 리턴이 가장 큰\n최적 정책 찾기", r"$\pi^{*},\ V^{*},\ Q^{*}$", "5~7절", AGENT_SOFT, AGENT),
        ("④ 풀이의 열쇠", "벨만 방정식\n(V와 Q의 관계)", "기대 방정식, 최적 방정식", "8~10절", VALUE_SOFT, VALUE_DARK),
    ]
    xs = [0.15 + i * 2.75 for i in range(4)]
    for (tag, title, sub, sec, fc, ec), x in zip(items, xs):
        box(ax, x, ys, W, H, fc=fc, ec=ec, lw=1.4, r=0.08)
        ax.text(x + W / 2, ys + H - 0.24, tag, ha="center", va="center", fontsize=10.5, color=ec, weight="bold")
        ax.text(x + W / 2, ys + H / 2 + 0.02, title, ha="center", va="center", fontsize=11.5, color=INK,
                weight="bold", linespacing=1.3)
        ax.text(x + W / 2, ys + 0.3, sub, ha="center", va="center", fontsize=10.5, color=INK_2)
        ax.text(x + W / 2, ys - 0.22, sec, ha="center", va="center", fontsize=9.5, color=INK_3)
    for x in xs[:3]:
        arrow(ax, (x + W + 0.04, ys + H / 2), (x + 2.75 - 0.04, ys + H / 2), color=INK_2, lw=1.6)
    # 갈림길
    xb = xs[3] + W
    bx = 11.35
    W2, H2 = 2.7, 1.25
    yu, yd = 3.55, 0.75
    box(ax, bx, yu, W2, H2, fc="white", ec=NEUTRAL, lw=1.4, r=0.08)
    ax.text(bx + W2 / 2, yu + H2 - 0.25, "⑤ 모델 P, R을 안다", ha="center", va="center", fontsize=10.5, color=NEUTRAL,
            weight="bold")
    ax.text(bx + W2 / 2, yu + H2 / 2 - 0.05, "동적 계획법", ha="center", va="center", fontsize=11.5, color=INK,
            weight="bold")
    ax.text(bx + W2 / 2, yu + 0.22, "정책 반복, 가치 반복 · 11절", ha="center", va="center", fontsize=9.5, color=INK_2)
    box(ax, bx, yd, W2, H2 + 0.35, fc=AGENT_SOFT, ec=AGENT, lw=1.6, r=0.08)
    ax.text(bx + W2 / 2, yd + H2 + 0.1, "⑥ 모델을 모른다", ha="center", va="center", fontsize=10.5, color=AGENT,
            weight="bold")
    ax.text(bx + W2 / 2, yd + H2 - 0.25, "강화학습", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(bx + W2 / 2, yd + 0.78, "경험 (s, a, r, s′)으로 · 12~13절", ha="center", va="center", fontsize=9.5,
            color=INK_2)
    box(ax, bx + 0.12, yd + 0.12, 1.18, 0.42, "가치 기반", fc="white", ec=VALUE_DARK, fs=9.5, lw=1.1, r=0.05)
    box(ax, bx + 1.4, yd + 0.12, 1.18, 0.42, "정책 기반", fc="white", ec=AGENT, fs=9.5, lw=1.1, r=0.05)
    ax.text(bx + W2 / 2, yd - 0.17, "14절", ha="center", va="center", fontsize=9.5, color=INK_3)
    arrow(ax, (xb + 0.04, ys + H / 2 + 0.15), (bx - 0.04, yu + H2 / 2), color=INK_2, lw=1.6)
    arrow(ax, (xb + 0.04, ys + H / 2 - 0.15), (bx - 0.04, yd + (H2 + 0.35) / 2), color=AGENT, lw=1.8)
    ax.text(0.15, 4.75, "이 장의 흐름: 문제를 적고 → 목표를 정하고 → 열쇠(벨만 방정식)를 찾고 → 상황에 맞게 푼다",
            ha="left", va="center", fontsize=12, color=INK, weight="bold")
    ax.text(5.6, 0.95, "봄날의 초원길에서는 모두 손으로 계산해 볼 수 있다:\n"
                       "16칸, 4방향, 전이 확률은 0 아니면 1, 보상은 14번 칸의 →에서만 1",
            ha="center", va="center", fontsize=10, color=INK_2, linespacing=1.5)
    save(fig, "fig11_chapter_flow.png")


# ------------------------------------------------------------------ 그림 12: 확률 변수의 열
def fig12_random_variables():
    fig = plt.figure(figsize=(14.0, 7.6))
    ax = fig.add_axes([0.0, 0.40, 1.0, 0.60])
    hide_axes(ax, (0, 14.0), (0, 4.6))
    ax.text(0.2, 4.35, "(가) 강화학습 문제 = 걸음 t = 0, 1, 2, …를 따라 이어지는 확률 변수의 열", fontsize=12.5,
            color=INK, weight="bold", va="center")
    bw, bh = 0.95, 0.62
    y0 = 2.85
    col = 3.2
    for t in range(4):
        xs = 0.45 + t * col
        box(ax, xs, y0, bw, bh, rf"$S_{t}$", fc=NEUTRAL_FILL, ec=NEUTRAL, fs=14, lw=1.3)
        box(ax, xs + 1.45, y0, bw, bh, rf"$A_{t}$", fc=AGENT_SOFT, ec=AGENT, fs=14, lw=1.3)
        box(ax, xs + 2.2, y0 - 1.25, bw, bh, rf"$R_{t}$", fc=REWARD_SOFT, ec=REWARD, fs=14, lw=1.3)
        arrow(ax, (xs + bw + 0.03, y0 + bh / 2), (xs + 1.42, y0 + bh / 2), color=AGENT, lw=1.6)
        ax.text(xs + bw + 0.25, y0 + bh + 0.2, r"$\pi(a \mid s)$", fontsize=11, color=AGENT, ha="center")
        if t < 3:
            arrow(ax, (xs + 1.45 + bw + 0.03, y0 + bh / 2), (xs + col - 0.03, y0 + bh / 2), color=NEUTRAL, lw=1.6)
            ax.text(xs + 1.45 + bw + 0.4, y0 + bh + 0.2, r"$P(s' \mid s, a)$", fontsize=11, color=NEUTRAL,
                    ha="center")
        arrow(ax, (xs + 1.45 + bw * 0.7, y0 - 0.03), (xs + 2.2 + bw * 0.3, y0 - 1.25 + bh + 0.03), color=REWARD,
              lw=1.4)
        ax.text(xs + 2.0, y0 - 0.38, r"$R(s, a)$", fontsize=10.5, color=REWARD, ha="right")
    ax.text(13.55, y0 + bh / 2, "…", fontsize=16, color=INK_2, ha="center", va="center")
    ax.text(0.45, 0.95, "회색 = 환경이 정한다(상태, 전이 확률 P)   보라 = 에이전트가 정한다(행동, 정책 π)   "
                        "청록 = 환경이 준다(보상, 보상 함수 R)", fontsize=10.5, color=INK_2, va="center")
    ax.text(0.45, 0.45, r"대문자 $S_t, A_t, R_t$: 아직 정해지지 않은 확률 변수.   소문자 $s_t, a_t, r_t$: 한 판에서 실제로 나온 값"
                        "(실현값)", fontsize=10.5, color=INK_2, va="center")
    # (나) 실현값
    ax2 = fig.add_axes([0.0, 0.0, 0.60, 0.40])
    hide_axes(ax2, (0, 8.4), (0, 4.0))
    ax2.text(0.2, 3.75, "(나) 같은 확률 변수, 판마다 다른 실현값(1.2의 이야기, 무작위 정책)", fontsize=12.5, color=INK,
             weight="bold", va="center")
    eps = story_first_episodes(3)
    heads = ["판", r"$s_0$", r"$a_0$", r"$r_0$", r"$s_1$", r"$a_1$", r"$r_1$", r"$s_2$", r"$a_2$", r"$r_2$", r"$s_3$"]
    cw = 0.7
    for j, h in enumerate(heads):
        fc = {1: NEUTRAL_FILL, 2: AGENT_SOFT, 3: REWARD_SOFT}.get((j - 1) % 3 + 1 if j else 0, "white")
        box(ax2, 0.2 + j * cw, 2.95, cw - 0.06, 0.45, h, fc=fc if j else "white", ec=INK_3, fs=11, lw=0.8, r=0.03)
    for i, (k, traj) in enumerate(eps):
        y = 2.35 - i * 0.55
        box(ax2, 0.2, y, cw - 0.06, 0.45, f"{k}번째", fc="white", ec=INK_3, fs=9.5, lw=0.8, r=0.03)
        cells = []
        for (s, a, r, s2) in traj[:3]:
            cells += [str(s), ARROWS[a], f"{r:g}"]
        if len(traj) >= 3:
            cells.append(str(traj[2][3]))
        else:
            cells.append(str(traj[-1][3]))
        ended = len(traj) <= 3
        for j, v in enumerate(cells[:10]):
            box(ax2, 0.2 + (j + 1) * cw, y, cw - 0.06, 0.45, v, fc="white", ec=INK_3, fs=11, lw=0.8, r=0.03)
        if ended:
            last = 3 * len(traj) + 1
            ax2.text(0.2 + (last + 1) * cw + 0.05, y + 0.22, "← 구덩이, 판이 끝남", fontsize=9.5, color=DANGER,
                     va="center")
    ax2.text(0.2, 0.25, r"출발 칸은 늘 0이지만, 그 뒤의 칸·행동은 판마다 다르다. 그래서 $S_1, A_1, \ldots$은 '하나의 수'가 아니라 "
                        "확률을 가진 값이다", fontsize=9.5, color=INK_2, va="center")
    # (다) 분포
    d1, d2 = state_distribution(2)
    for idx, (d, name) in enumerate([(d1, r"$S_1$"), (d2, r"$S_2$")]):
        axb = fig.add_axes([0.63 + idx * 0.19, 0.07, 0.16, 0.25])
        ks = [s for s in range(16) if d[s] > 1e-12]
        colors = [DANGER if CELLS[s] == "H" else AGENT for s in ks]
        axb.bar(range(len(ks)), [d[s] for s in ks], color=colors, width=0.6)
        axb.set_xticks(range(len(ks)), [str(s) for s in ks])
        for i, s in enumerate(ks):
            axb.text(i, d[s] + 0.02, f"{d[s]:g}", ha="center", fontsize=8.5, color=INK)
        axb.set_ylim(0, 0.62)
        axb.set_xlabel("칸 번호", fontsize=9.5)
        axb.set_title(f"{name}의 분포", fontsize=11)
        tidy(axb)
    fig.text(0.63, 0.372, "(다) 무작위 정책으로 출발했을 때 칸의 확률(주황 = 구덩이)", fontsize=12.5, color=INK,
             weight="bold")
    save(fig, "fig12_random_variables.png")


# ------------------------------------------------------------------ 그림 13: MDP 그래프
def state_node(ax, xy, label, r=0.36, fc="white", ec=INK_2, fs=12, sub=None):
    ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=1.5, zorder=3))
    ax.text(xy[0], xy[1], label, ha="center", va="center", fontsize=fs, color=INK, zorder=4, weight="bold")
    if sub:
        ax.text(xy[0], xy[1] - r - 0.2, sub, ha="center", va="center", fontsize=9, color=INK_2)


def action_dot(ax, xy, label=None, r=0.11):
    ax.add_patch(Circle(xy, r, fc=AGENT, ec=AGENT, zorder=4))
    if label:
        ax.text(xy[0], xy[1] + 0.27, label, ha="center", va="center", fontsize=12, color=AGENT, weight="bold")


def fig13_mdp_graph():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.0, 6.0), gridspec_kw={"width_ratios": [1.15, 1]})
    hide_axes(a1, (0, 7.6), (0, 6.0))
    hide_axes(a2, (0, 6.6), (0, 6.0))
    a1.set_title("(가) 봄 초원(결정론적): 14번 칸의 네 행동", fontsize=12.5, loc="left")
    a2.set_title("(나) 겨울 빙판(확률적) 미리 보기: 14번 칸의 →", fontsize=12.5, loc="left")
    s = (1.0, 3.0)
    state_node(a1, s, "14", r=0.45)
    acts = [("←", 13, 0, False, "13"), ("↓", 14, 0, False, "14\n(울타리, 제자리)"), ("→", 15, 1, True, "15\n(주인, 끝)"),
            ("↑", 10, 0, False, "10")]
    ys = [5.1, 3.7, 2.3, 0.9]
    for (lab, s2, r, done, txt), y in zip(acts, ys):
        ad = (3.0, y)
        a1.plot([s[0] + 0.45, ad[0] - 0.11], [s[1], y], color=AGENT, lw=1.6, zorder=2)
        action_dot(a1, ad, lab)
        nd = (5.9, y)
        fc = REWARD_SOFT if done else "white"
        state_node(a1, nd, str(s2), fc=fc, ec=REWARD if done else INK_2)
        arrow(a1, (ad[0] + 0.13, y), (nd[0] - 0.4, y), color=NEUTRAL, lw=1.5)
        a1.text(4.4, y + 0.2, "P = 1", ha="center", fontsize=10.5, color=NEUTRAL)
        a1.text(4.4, y - 0.27, f"r = {r}", ha="center", fontsize=10.5, color=REWARD, weight="bold" if r else "normal")
        a1.text(nd[0] + 0.5, y, txt.split("\n")[1] if "\n" in txt else "", ha="left", va="center", fontsize=9.5,
                color=INK_2)
    a1.text(1.0, 2.25, "상태 s", ha="center", fontsize=10, color=INK_2)
    a1.text(3.0, 0.3, r"행동 $a \in \mathcal{A}$", ha="center", fontsize=10.5, color=AGENT)
    a1.text(5.9, 0.3, "다음 상태 s′", ha="center", fontsize=10, color=INK_2)
    a1.text(0.15, 5.75, "R(14, →) = 1, 나머지 세 행동은 R = 0", fontsize=10.5, color=REWARD)
    # (나)
    s = (0.9, 3.0)
    state_node(a2, s, "14", r=0.45)
    ad = (2.4, 3.0)
    a2.plot([s[0] + 0.45, ad[0] - 0.11], [3.0, 3.0], color=AGENT, lw=1.6)
    action_dot(a2, ad, "→")
    outs = [(15, 1, True, 4.9, "고른 대로"), (10, 0, False, 3.0, "위로 미끄러짐"), (14, 0, False, 1.1, "아래로 미끄러짐(벽)")]
    for s2, r, done, y, why in outs:
        nd = (4.6, y)
        state_node(a2, nd, str(s2), fc=REWARD_SOFT if done else "white", ec=REWARD if done else INK_2)
        arrow(a2, (ad[0] + 0.12, 3.0 + (y - 3.0) * 0.06), (nd[0] - 0.42, y), color=NEUTRAL, lw=1.5)
        lx, ly = {4.9: (3.05, 4.35), 3.0: (3.45, 3.22), 1.1: (3.05, 1.6)}[y]
        a2.text(lx, ly, "P = 1/3", ha="center", fontsize=10.5, color=NEUTRAL)
        a2.text(nd[0] + 0.5, y + 0.12, f"r = {r}", fontsize=10.5, color=REWARD, weight="bold" if r else "normal")
        a2.text(nd[0] + 0.5, y - 0.22, why, fontsize=9.5, color=INK_2)
    a2.text(0.15, 5.75, "R(14, →) = 1/3·1 + 1/3·0 + 1/3·0 = 1/3", fontsize=10.5, color=REWARD)
    fig.text(0.02, 0.01, r"흰 원 = 상태($\mathcal{S}$), 보라 점 = 행동($\mathcal{A}$, 에이전트가 고른다), 회색 화살표 = 전이 확률 "
                         r"$P(s' \mid s, a)$(환경이 정한다), 청록 = 보상. 같은 (s, a)에서 나가는 화살표의 P를 더하면 1이다",
             fontsize=10.5, color=INK_2)
    save(fig, "fig13_mdp_graph.png")


# ------------------------------------------------------------------ 그림 14: V와 Q의 관계
def fig14_v_q_relations():
    V, Q = random_policy_values()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1, 1.05]})
    hide_axes(a1, (0, 6.6), (0.3, 6.1))
    hide_axes(a2, (0, 7.0), (0.3, 6.1))
    a1.set_title("(가) 관계 ①: V는 Q를 정책의 확률로 평균 낸 것", fontsize=12.5, loc="left")
    a2.set_title(r"(나) 관계 ②: Q는 보상 + $\gamma$ × 다음 칸 V의 평균", fontsize=12.5, loc="left")
    top = (3.3, 5.3)
    state_node(a1, top, "14", r=0.42, fc=VALUE_SOFT, ec=VALUE_DARK)
    a1.text(top[0] + 0.6, top[1] + 0.05, rf"$V^{{\pi}}(14) = {V[14]:.3f}$", fontsize=12, color=VALUE_DARK,
            va="center")
    xs = [0.8, 2.47, 4.13, 5.8]
    for a, x in zip(range(4), xs):
        a1.plot([top[0], x], [top[1] - 0.42, 3.25], color=AGENT, lw=1.6, zorder=2)
        action_dot(a1, (x, 3.15), None, r=0.12)
        a1.text(x, 2.75, ARROWS[a], ha="center", fontsize=13, color=AGENT, weight="bold")
        a1.text(x, 2.3, rf"$Q^{{\pi}} = {Q[14, a]:.3f}$", ha="center", fontsize=11, color=INK)
        a1.text(top[0] + (x - top[0]) * 0.55 + (0.28 if x > top[0] else -0.28), 4.15, "1/4", ha="center",
                fontsize=10.5, color=AGENT)
    a1.text(3.3, 1.35, r"$V^{\pi}(14) = \frac{1}{4}(%.3f + %.3f + %.3f + %.3f) = %.3f$"
            % (Q[14, 0], Q[14, 1], Q[14, 2], Q[14, 3], V[14]), ha="center", fontsize=12, color=INK)
    a1.text(3.3, 0.75, r"무작위 정책(네 방향을 1/4씩), $\gamma = 0.9$", ha="center", fontsize=10.5, color=INK_2)
    # (나): 두 예
    rows = [(LEFT, 13, 0.0, False, 4.6), (RIGHT, 15, 1.0, True, 2.0)]
    for a, s2, r, done, y in rows:
        root = (0.9, y)
        action_dot(a2, root, None, r=0.14)
        a2.text(root[0], y + 0.42, f"(14, {ARROWS[a]})", ha="center", fontsize=11.5, color=AGENT, weight="bold")
        nd = (3.6, y)
        state_node(a2, nd, str(s2), r=0.42, fc=REWARD_SOFT if done else VALUE_SOFT, ec=REWARD if done else VALUE_DARK)
        arrow(a2, (root[0] + 0.16, y), (nd[0] - 0.45, y), color=NEUTRAL, lw=1.6)
        a2.text(2.25, y + 0.22, "P = 1", ha="center", fontsize=10.5, color=NEUTRAL)
        a2.text(2.25, y - 0.38, f"R = {r:g}", ha="center", fontsize=11, color=REWARD, weight="bold")
        vtxt = r"$V^{\pi}(15) = 0$ (끝)" if done else rf"$V^{{\pi}}(13) = {V[13]:.3f}$"
        a2.text(nd[0] + 0.55, y + 0.05, vtxt, fontsize=11.5, color=VALUE_DARK if not done else REWARD, va="center")
        val = r + (0 if done else G_HAND * V[s2])
        expr = (rf"$Q^{{\pi}}(14, {ARROWS[a]}) = 1 + 0 = 1$  (주인에게 닿아 끝)" if done else
                rf"$Q^{{\pi}}(14, {ARROWS[a]}) = 0 + 0.9 \times {V[s2]:.3f} = {val:.3f}$")
        a2.text(0.3, y - 1.05, expr, fontsize=12, color=INK)
    fig.text(0.02, 0.015, "보라 = 에이전트가 고르는 몫(정책의 확률), 회색 = 환경이 정하는 몫(전이 확률), 청록 = 이번 걸음의 보상, "
                          "파랑 = 다음 칸에서 앞으로 받을 가치", fontsize=10.5, color=INK_2)
    save(fig, "fig14_v_q_relations.png")


# ------------------------------------------------------------------ 그림 15: 기대 방정식과 최적 방정식의 나무
def fig15_bellman_trees():
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.4))
    titles = ["(가) 벨만 기대 방정식: 두 번 다 평균", "(나) 벨만 최적 방정식: 고르는 곳은 최댓값, 환경은 평균"]
    for k, ax in enumerate(axes):
        hide_axes(ax, (0, 7.9), (0, 6.4))
        ax.set_title(titles[k], fontsize=12.5, loc="left")
        top = (3.5, 5.4)
        state_node(ax, top, "s", r=0.36, fc=VALUE_SOFT, ec=VALUE_DARK)
        ax.text(top[0] + 0.5, top[1], r"$V^{\pi}(s)$" if k == 0 else r"$V^{*}(s)$", fontsize=13, color=VALUE_DARK,
                va="center")
        axs = [1.5, 3.5, 5.5]
        for i, x in enumerate(axs):
            ax.plot([top[0], x], [top[1] - 0.36, 3.75], color=AGENT, lw=1.6 if (k == 0 or i == 1) else 1.0,
                    alpha=1 if (k == 0 or i == 1) else 0.45)
            action_dot(ax, (x, 3.65), None, r=0.12)
            ax.text(x - 0.15, 3.3, "a", fontsize=11, color=AGENT, ha="right")
            for j, dx in enumerate((-0.6, 0.0, 0.6)):
                nd = (x + dx, 1.75)
                ax.add_patch(Circle(nd, 0.2, fc=VALUE_SOFT, ec=VALUE_DARK, lw=1.2))
                ax.plot([x, nd[0]], [3.53, nd[1] + 0.2], color=NEUTRAL, lw=1.2)
            ax.text(x + 0.42, 3.12, "R", fontsize=11, color=REWARD, weight="bold")
        if k == 0:
            ax.text(1.6, 4.75, r"$\pi(a \mid s)$", fontsize=12, color=AGENT, ha="center")
            ax.text(5.6, 4.75, "정책의 확률로 평균", fontsize=10.5, color=AGENT, ha="center")
        else:
            ax.add_patch(Arc(top, 2.2, 2.2, theta1=228, theta2=312, color=AGENT, lw=2.0))
            ax.text(1.55, 4.75, r"$\max_a$", fontsize=13, color=AGENT, ha="center")
            ax.text(5.6, 4.75, "가장 좋은 행동 하나", fontsize=10.5, color=AGENT, ha="center")
        ax.text(6.3, 2.75, r"$P(s' \mid s, a)$", fontsize=11.5, color=NEUTRAL, ha="left")
        ax.text(6.3, 2.4, "환경의 확률로 평균", fontsize=10, color=NEUTRAL, ha="left")
        ax.text(3.5, 1.2, r"$s'$:  $V^{\pi}(s')$" if k == 0 else r"$s'$:  $V^{*}(s')$", fontsize=12,
                color=VALUE_DARK, ha="center")
        eq = (r"$V^{\pi}(s) = \sum_a \pi(a \mid s)\,[\,R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, V^{\pi}(s')\,]$"
              if k == 0 else
              r"$V^{*}(s) = \max_a\,[\,R(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, V^{*}(s')\,]$")
        ax.text(3.5, 0.45, eq, fontsize=12.5, color=INK, ha="center")
    save(fig, "fig15_bellman_trees.png")


# ------------------------------------------------------------------ 그림 16: 풀이 방법의 지도
def fig16_solution_map():
    fig, ax = plt.subplots(figsize=(14.0, 7.0))
    hide_axes(ax, (0, 14.0), (0, 7.0))
    box(ax, 2.3, 5.85, 9.4, 0.9, "MDP를 푼다 = 기대 리턴이 가장 큰 정책 π* 찾기 = 벨만 최적 방정식 풀기", fc=VALUE_SOFT,
        ec=VALUE_DARK, fs=11.5, weight="bold", lw=1.5)
    box(ax, 0.3, 3.85, 4.4, 1.25, "", fc=NEUTRAL_FILL, ec=NEUTRAL, lw=1.4)
    ax.text(2.5, 4.83, "모델 P, R을 안다 → 동적 계획법", ha="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(2.5, 4.28, "정책 평가 · 정책 반복 · 가치 반복 (11절)\n걸어 보지 않고 계산으로(계획)", ha="center", va="center",
            fontsize=10, color=INK_2, linespacing=1.4)
    box(ax, 6.2, 3.85, 7.5, 1.25, "", fc=AGENT_SOFT, ec=AGENT, lw=1.6)
    ax.text(9.95, 4.83, "모델을 모른다 → 강화학습", ha="center", fontsize=11.5, weight="bold", color=INK)
    ax.text(9.95, 4.28, "직접 해 본 경험 (s, a, r, s′)으로 평균을 어림한다(학습)\n몬테카를로·시간차 학습 (12절, 1.5)",
            ha="center", va="center", fontsize=10, color=INK_2, linespacing=1.4)
    arrow(ax, (5.6, 5.83), (3.2, 5.13), color=NEUTRAL, lw=1.6)
    arrow(ax, (8.4, 5.83), (9.6, 5.13), color=AGENT, lw=1.8)
    cols = [(6.2, "가치 기반", "가치 Q를 배우고\n가장 큰 행동을 고른다", "가장 좋은 기록(1.2)\n몬테카를로·Q-학습(1.5)\n"
             "MFEC(2.1) · DQN(3막)", VALUE_DARK, VALUE_SOFT),
            (8.75, "정책 기반", "정책 $\\pi_\\theta(a \\mid s)$를\n직접 고친다", "REINFORCE(14절)\n정책 경사", AGENT, "white"),
            (11.3, "액터-크리틱", "정책(액터)과\n가치(크리틱)를 함께", "A2C · A3C(4막)", AGENT, "white")]
    for x, title, how, ex, ec, fc in cols:
        box(ax, x, 0.55, 2.4, 2.75, "", fc=fc, ec=ec, lw=1.4)
        ax.text(x + 1.2, 2.95, title, ha="center", fontsize=11.5, weight="bold", color=ec)
        ax.text(x + 1.2, 2.25, how, ha="center", va="center", fontsize=10, color=INK, linespacing=1.4)
        ax.text(x + 1.2, 1.15, ex, ha="center", va="center", fontsize=9.5, color=INK_2, linespacing=1.45)
        arrow(ax, (9.95, 3.83), (x + 1.2, 3.33), color=AGENT, lw=1.3)
    box(ax, 0.3, 0.9, 4.4, 2.0, "", fc="white", ec=INK_3, lw=1.1, ls=1.4)
    ax.patches[-1].set_linestyle((0, (4, 3)))
    ax.text(2.5, 2.45, "참고: 모델 기반 강화학습", ha="center", fontsize=10.5, weight="bold", color=INK_2)
    ax.text(2.5, 1.6, "경험으로 P, R을 어림해 두고\n그 모델로 계획한다(예: Dyna, MuZero)\n이 강의에서는 다루지 않는다", ha="center",
            va="center", fontsize=9.5, color=INK_2, linespacing=1.45)
    ax.text(9.95, 0.2, "이 강의의 1막~3막은 가치 기반, 4막은 정책 경사(액터-크리틱)를 따라간다", ha="center", fontsize=10.5,
            color=INK_2)
    save(fig, "fig16_solution_map.png")


# ------------------------------------------------------------------ 그림 17: 가치 기반과 정책 기반
def reinforce_example(alpha=0.5):
    theta = np.zeros((16, 4))
    before = softmax_policy(theta, 14).copy()
    reinforce_update(theta, [(14, RIGHT, 1.0, 15)], gamma=G_HAND, alpha=alpha)
    return before, softmax_policy(theta, 14).copy(), theta[14].copy()


def fig17_value_vs_policy():
    _, Qs, _ = value_iteration(ENV, G_HAND)
    before, after, th = reinforce_example()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    x = np.arange(4)
    c = [AGENT if a == RIGHT else AGENT_MID for a in range(4)]
    a1.bar(x, Qs[14], color=[VALUE_DARK if a == RIGHT else "#8fa9cc" for a in range(4)], width=0.55)
    for a in range(4):
        a1.text(a, Qs[14, a] + 0.02, f"{Qs[14, a]:.2f}", ha="center", fontsize=10.5)
    a1.set_xticks(x, ARROWS, fontsize=13)
    a1.set_ylim(0, 1.25)
    a1.set_ylabel(r"$Q^{*}(14, a)$")
    a1.set_title("(가) 가치 기반: 14번 칸의 행동 가치를 배운다", fontsize=12, loc="left")
    a1.annotate("가장 큰 값 → 행동 →\n(정책은 표에서 따라 나온다)", xy=(1.75, 1.0), xytext=(0.6, 1.12), fontsize=10,
                color=VALUE_DARK, ha="center", arrowprops=dict(arrowstyle="-|>", color=VALUE_DARK, lw=1.2))
    tidy(a1)
    w = 0.36
    a2.bar(x - w / 2, before, width=w, color="#cfc6f5", label="고치기 전(선호도 θ = 0)")
    a2.bar(x + w / 2, after, width=w, color=c, label="REINFORCE 한 번 뒤")
    for a in range(4):
        a2.text(a - w / 2, before[a] + 0.01, f"{before[a]:.2f}", ha="center", fontsize=9.5, color=INK_2)
        a2.text(a + w / 2, after[a] + 0.01, f"{after[a]:.3f}", ha="center", fontsize=9.5, color=INK)
    a2.set_xticks(x, ARROWS, fontsize=13)
    a2.set_ylim(0, 0.5)
    a2.set_ylabel(r"$\pi_\theta(a \mid 14)$")
    a2.set_title("(나) 정책 기반: 행동을 고를 확률을 직접 고친다", fontsize=12, loc="left")
    a2.legend(fontsize=9.5, frameon=False, loc="upper left")
    a2.text(3.45, 0.455, "→를 골라 리턴 1을 받은 판 하나로\nθ(14, →) += 0.5 × 1 × (1 − 0.25)\n나머지 θ += 0.5 × 1 × (0 − 0.25)",
            ha="right", va="top", fontsize=9.5, color=AGENT, linespacing=1.4)
    tidy(a2)
    fig.tight_layout()
    save(fig, "fig17_value_vs_policy.png")


def numbers():
    np.set_printoptions(precision=5, suppress=True)
    k, traj, Q1, Q9 = story_tables()
    _, _, ends = story_episode()
    print(f"[1.2의 이야기] 처음 성공한 판: {k}번째, {len(traj)}걸음")
    print("  ", " ".join(f"{s}{ARROWS[a]}" for s, a, _, _ in traj), "→", traj[-1][3])
    print("   앞의 판들이 빠진 구덩이:", {h: ends[:-1].count(h) for h in (5, 7, 11, 12)})
    for g in (1.0, G_HAND, G_CODE, 0.0):
        print(f"   G_t (γ = {g}):", np.round(discounted_returns(traj, g), 5))
    print("   γ = 1 점수표에서 1인 칸·방향:", [(s, ARROWS[a]) for s in range(16) for a in range(4) if Q1[s, a] > 0])
    print("   γ = 0.9 점수표:", {f"{s}{ARROWS[a]}": round(Q9[s, a], 5) for s in range(16) for a in range(4)
                               if Q9[s, a] > 0})
    print("   γ = 0.9 점수표의 탐욕 길:", greedy_path(Q9))
    rng, env = np.random.default_rng(0), Meadow(seed=0)
    lens = np.array([len(walk(env, greedy_choice(Q1), rng)[0]) for _ in range(10000)])
    print(f"   γ = 1 점수표로 탐욕적으로 10,000번: 평균 {lens.mean():.2f}걸음, 중앙값 {np.median(lens):.0f}, "
          f"최소 {lens.min()}, 8걸음 {np.mean(lens == 8):.1%}")
    pi8 = {s: int(np.argmax(Q9[s])) for s in (0, 1, 2, 6, 9, 10, 13, 14)}
    print("   8걸음 탐욕 정책:", {s: ARROWS[a] for s, a in pi8.items()}, "길:", path_of({**PI_STAR, **pi8}))
    print(f"   V^π(0) = 0.9^7 = {G_HAND ** 7:.5f}, Q^π(10,↓) = 0.9 × V^π(14) = {G_HAND:.1f}, "
          f"Q^π(10,←) = V^π(10) = 0.9^3 = {G_HAND ** 3:.3f}")
    print(f"   무작위 정책으로 30번째 판을 그대로: (1/4)^12 = {0.25 ** 12:.3e} = 1/{4 ** 12:,}")
    print(f"   무작위 정책으로 최단 길 하나: (1/4)^6 = 1/{4 ** 6}, 셋 중 하나 {3 / 4 ** 6:.4%}")
    print(f"   ε = 0.1: 탐욕 행동 {1 - 0.1 + 0.025:.3f}, 나머지 {0.025:.3f}; 최적 길 그대로 6걸음: "
          f"0.925^6 = {0.925 ** 6:.4f}")
    sched = linear_epsilon(1.0, 0.05, 200)
    print("   선형 감쇠 ε(1), ε(101), ε(200), ε(300):", [round(sched(i), 5) for i in (1, 101, 200, 300)])
    Qc, hist = story_continue(Q9)
    fo = first_optimal(hist)
    print(f"[탐험] ε = 0.1로 이어서: {fo}판 뒤(전체 {k + fo}번째 판) 탐욕 길 {greedy_path(Qc)}")
    Qf, hf = final_table()
    first_goal = next(h["episode"] for h in hf if h["end"] == "goal")
    print(f"[마지막 점수표] 씨앗 10: 처음 성공 {first_goal}번째 판, 탐욕 길이 처음 최적 {first_optimal(hf)}번째 판, "
          f"마지막 50판 성공률 {np.mean([h['end'] == 'goal' for h in hf[-50:]]):.0%}")
    path = greedy_path(Qf)
    print("   탐욕 길:", path)
    for s in path[:-1]:
        a = int(np.argmax(Qf[s]))
        (_, s2, r, done), = ENV.P[s][a]
        rhs = r + (0.0 if done else G_HAND * Qf[s2].max())
        print(f"   Q({s},{ARROWS[a]}) = {Qf[s, a]:.5f}  vs  r + 0.9·max Q({s2},·) = {rhs:.5f}")
    for s, a in ((9, DOWN), (0, DOWN), (13, RIGHT)):
        (_, s2, r, done), = ENV.P[s][a]
        print(f"   길 밖: Q({s},{ARROWS[a]}) = {Qf[s, a]:.4f}, r + 0.9·max Q({s2},·) = "
              f"{r + (0.0 if done else G_HAND * Qf[s2].max()):.4f}")
    print("   마지막 점수표:\n", np.round(Qf, 4))
    V, Qs, sweeps = value_iteration(ENV, G_HAND)
    print(f"[가치 반복] γ = 0.9: 훑기 {sweeps}번, V* =\n", V.reshape(4, 4))
    print("   Q*(9,·) =", np.round(Qs[9], 5), " Q*(13,·) =", np.round(Qs[13], 5), " Q*(0,·) =", np.round(Qs[0], 5))
    hist_v = value_iteration_history()
    for kk in (1, 2, 3):
        print(f"   훑기 {kk}회 0이 아닌 칸:", {s: round(hist_v[kk][s], 5) for s in range(16) if hist_v[kk][s] > 0})
    V99, _, sw99 = value_iteration(ENV, G_CODE)
    print(f"   γ = 0.99: 훑기 {sw99}번, V*(0) = {V99[0]:.4f}")
    print("   최적 정책의 성공률:", success_rate(ENV, lambda s, rng: PI_STAR.get(s, 0), 1000, seed=1))
    Vr, kk = np.zeros(16), 0
    while True:
        V2 = (np.full((16, 4), 0.25) * q_from_v(ENV, Vr, G_HAND)).sum(1)
        kk += 1
        if np.abs(V2 - Vr).max() < 1e-12:
            break
        Vr = V2
    pi1 = q_from_v(ENV, V2, G_HAND).argmax(1)
    Vp1 = policy_evaluation(ENV, np.eye(4)[pi1], G_HAND)
    pi2 = q_from_v(ENV, Vp1, G_HAND).argmax(1)
    print(f"[정책 반복] 무작위 정책 평가: 훑기 {kk}번, V(0) = {V2[0]:.4f}; 개선한 정책의 길 "
          f"{path_of({s: int(pi1[s]) for s in NONTERMINAL})}, V(0) = {Vp1[0]:.5f}; "
          f"한 번 더 개선해도 같은가: {all(pi1[s] == pi2[s] for s in NONTERMINAL)}")
    print("   무작위로 걷기 성공률(10만 판, 씨앗 1):", success_rate(ENV, random_policy, 100000, seed=1))
    for name, e in [("줄이기", linear_epsilon(1.0, 0.05, 200)), ("0.1 고정", 0.1), ("0.5 고정", 0.5), ("무작위", 1.0)]:
        fo_list, last, lsteps, same = [], [], [], 0
        for seed in range(200):
            _, h = learn(300, G_HAND, e, seed=seed)
            fo_list.append(first_optimal(h))
            same += fo_list[-1] == next((x["episode"] for x in h if x["end"] == "goal"), -1)
            last.append(np.mean([x["end"] == "goal" for x in h[-50:]]))
            lsteps += [x["steps"] for x in h[-50:] if x["end"] == "goal"]
        found = [x for x in fo_list if x is not None]
        print(f"[ε {name}] 최적 길을 처음 얻은 판 중앙값 {np.median(found):.0f}(평균 {np.mean(found):.1f}, "
              f"300판 안에 못 얻음 {fo_list.count(None)}번), 마지막 50판 성공률 {np.mean(last):.1%}, "
              f"성공한 판 평균 {np.mean(lsteps):.2f}걸음, 처음 성공한 바로 그 판에 최적 길 {same}번")

    # 1.3 다시 짜기(1, 7~11, 14절)의 숫자
    d1, d2 = state_distribution(2)
    print("[확률 변수] 무작위 정책: S_1 =", {s: round(d1[s], 4) for s in range(16) if d1[s] > 0},
          " S_2 =", {s: round(d2[s], 4) for s in range(16) if d2[s] > 0})
    print("   이야기의 처음 세 판과 30번째 판(앞 세 걸음):",
          [(k, [f"{s}{ARROWS[a]}{r:g}" for s, a, r, _ in t[:3]], len(t)) for k, t in story_first_episodes(3)])
    Vr, Qr = random_policy_values()
    print("[V와 Q의 관계] 무작위 정책 γ = 0.9: V =", {s: round(Vr[s], 4) for s in NONTERMINAL})
    for s in (14, 13, 10):
        print(f"   Q({s},·) = {np.round(Qr[s], 4)}, 평균 = {Qr[s].mean():.4f}, V({s}) = {Vr[s]:.4f}")
    Ppi, Rpi = np.zeros((16, 16)), np.zeros(16)
    for s in NONTERMINAL:
        for a in range(4):
            for p, s2, r, done in ENV.P[s][a]:
                Rpi[s] += 0.25 * p * r
                if not done:
                    Ppi[s, s2] += 0.25 * p * G_HAND
    A = np.eye(16) - Ppi
    Vd = np.linalg.solve(A, Rpi)
    print(f"   연립 일차방정식으로 한꺼번에 푼 값과 되풀이한 값의 차이: {np.abs(Vd - Vr).max():.1e}")
    print(f"   결정론적 정책의 수: 4^{len(NONTERMINAL)} = {4 ** len(NONTERMINAL):,}")
    _, Qs9, _ = value_iteration(ENV, G_HAND)
    print("   Q*(14,·) =", np.round(Qs9[14], 4))
    ice = FrozenLake(MAP_4x4, slippery=True)
    Vi, Qi, swi = value_iteration(ice, G_CODE)
    print(f"[빙판길 미리 보기] γ = 0.99, 훑기 {swi}번: V*(14), V*(9), V*(13) = {Vi[14]:.3f}, {Vi[9]:.3f}, {Vi[13]:.3f}, "
          f"Q*(13,→) = {Qi[13, RIGHT]:.3f}, P(·|14,→) = {ice.P[14][RIGHT]}")
    before, after, th = reinforce_example()
    print("[REINFORCE] 14번 칸 → 한 번(G = 1, α = 0.5): θ =", np.round(th, 4), " π =", np.round(after, 4))
    th2 = np.zeros((16, 4)); th2[14] = th
    g = grad_log_pi(th2, 14, DOWN)
    print("   이어서 ↓(G = 0.9) 한 걸음:", np.round(th + 0.5 * 0.9 * g, 4))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "numbers":
        numbers()
        return
    k, traj, Q1, Q9 = story_tables()
    Qc, hist = story_continue(Q9)
    Qf, _ = final_table()
    _, Qs, _ = value_iteration(ENV, G_HAND)
    fig01_name_tags()
    fig02_agent_env_loop(traj)
    fig03_transition_rule()
    fig04_policies()
    fig05_return_settlement(traj)
    fig06_score_tables(Q9, Qf, Qs)
    fig07_bellman(Qf, Qs)
    fig08_gpi(k, hist, Q9)
    fig09_epsilon()
    fig10_value_iteration()
    fig11_chapter_flow()
    fig12_random_variables()
    fig13_mdp_graph()
    fig14_v_q_relations()
    fig15_bellman_trees()
    fig16_solution_map()
    fig17_value_vs_policy()


if __name__ == "__main__":
    main()
