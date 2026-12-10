"""1.2 README의 그림을 그리고, 본문의 숫자를 다시 계산하는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch02-gridworld-and-mdp/images/make_figures.py            # 그림 6장
    python act1-foundations/ch02-gridworld-and-mdp/images/make_figures.py --numbers  # 본문의 숫자(1분 남짓)

색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import sys
from collections import defaultdict
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (DOWN, LEFT, MAP_4x4, RIGHT, UP, FrozenLake,  # noqa: E402
                                random_policy, run_episode, success_rate)

INK, INK_2 = "#191919", "#666666"
NEUTRAL, NEUTRAL_FILL = "#666666", "#efefef"
AGENT, AGENT_LIGHT = "#6a4ce2", "#e4ddfb"
REWARD = "#00b894"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
CELL_FILL = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
CELL_NAME = {"S": "출발", "F": "얼음", "H": "구멍", "G": "목표"}
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

# 1.2에서 예로 쓰는 결정론적 정책: 미끄럽지 않은 길에서 0→4→8→9→13→14→15로 곧장 간다.
STRAIGHT = {0: DOWN, 1: LEFT, 2: DOWN, 3: LEFT, 4: DOWN, 6: DOWN, 8: RIGHT, 9: DOWN,
            10: DOWN, 13: RIGHT, 14: RIGHT}


def straight_policy(s, rng):
    return STRAIGHT.get(s, LEFT)


# ------------------------------------------------------------------ 그리기 도구
def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def center(s, x0=0.0, y0=0.0):
    r, c = divmod(s, 4)
    return x0 + c + 0.5, y0 + 3 - r + 0.5


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, letters=True, names=True, numbers=True, fs_letter=17, fs_name=9.5):
    """4×4 빙판길. 칸 (r, c)는 그림에서 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다(0행이 맨 위)."""
    desc = "".join(MAP_4x4)
    for s, ch in enumerate(desc):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        ax.add_patch(Rectangle((x, y), size, size, fc=CELL_FILL[ch], ec="white", lw=2.5 * min(size, 1) ** 0.5))
        txt = "white" if ch in "HG" else INK
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=8.5,
                    color="#d0d0d0" if ch == "H" else ("white" if ch == "G" else INK_2))
        if letters:
            ax.text(x + 0.5 * size, y + (0.56 if names else 0.5) * size, ch, ha="center", va="center",
                    fontsize=fs_letter, color=txt, weight="bold")
        if names:
            ax.text(x + 0.5 * size, y + 0.22 * size, CELL_NAME[ch], ha="center", va="center", fontsize=fs_name,
                    color=txt)
    ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6))


def walker(ax, xy, r=0.13):
    ax.add_patch(Circle(xy, r, fc=AGENT, ec="white", lw=1.2, zorder=5))


# ------------------------------------------------------------------ 그림 1
def fig01_frozen_lake():
    """비유 그림: 얼어붙은 호수(빙판길) 지도와 규칙."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(-0.2, 9.6)
    ax.set_ylim(-1.35, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_lake(ax)
    walker(ax, (0.83, 3.47))

    def note(xy_text, start, end, text, color=INK, ec=INK_2):
        ax.text(*xy_text, text, ha="left", va="center", fontsize=10.5, color=color,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=ec, lw=1.0))
        arrow(ax, start, end, color=ec, lw=1.1, ms=10)

    note((0.0, 4.55), (0.5, 4.35), (0.5, 4.03), "출발(S): 판마다 0번 칸에서 시작한다")
    note((4.55, 3.5), (4.5, 3.5), (3.97, 3.5), "얼음(F): 밟아도 되지만 미끄럽다")
    note((4.55, 2.5), (4.5, 2.5), (3.97, 2.5), "구멍(H): 빠지면 그 판은 끝(보상 0)", ec=INK)
    note((4.55, 0.5), (4.5, 0.5), (3.97, 0.5), "목표(G): 닿으면 보상 1, 그 판은 끝", ec=REWARD)
    ax.text(4.55, 1.5, "보라 점: 에이전트(호수를 건너는 사람)", ha="left", va="center", fontsize=10, color=AGENT)
    ax.text(4.7, -0.45, "한 걸음에 한 칸씩, 왼쪽·아래·오른쪽·위 가운데 한 방향으로 발을 내디딘다.",
            ha="center", fontsize=10.5, color=INK)
    ax.text(4.7, -0.95, "얼음이 미끄러워 고른 방향으로 가는 것은 세 번에 한 번뿐이고, 나머지는 양옆으로 미끄러진다.",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig01_frozen_lake.png")


# ------------------------------------------------------------------ 그림 2
def fig02_slip_rule():
    """미끄러짐 규칙: 고른 방향 1/3, 직각 방향 1/3씩. 출발 칸에서는 벽에 막혀 제자리."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"wspace": 0.12})
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    # (가) 얼음 한가운데
    ax = axes[0]
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.95, 3.55)
    for r in range(3):
        for c in range(3):
            ax.add_patch(Rectangle((c, 2 - r), 1, 1, fc=CELL_FILL["F"], ec="white", lw=2.5))
    cx, cy = 1.5, 1.5
    walker(ax, (cx, cy), r=0.15)
    arrow(ax, (cx + 0.2, cy), (cx + 1.0, cy), color=AGENT, lw=2.6, ms=18)
    arrow(ax, (cx, cy + 0.2), (cx, cy + 1.0), color=DANGER, lw=2.0, ms=16, ls=(0, (4, 2)))
    arrow(ax, (cx, cy - 0.2), (cx, cy - 1.0), color=DANGER, lw=2.0, ms=16, ls=(0, (4, 2)))
    ax.text(2.5, 1.5, "고른 방향\n1/3", ha="center", va="center", fontsize=11, color=AGENT, weight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AGENT, lw=1))
    ax.text(1.5, 2.62, "미끄러짐 1/3", ha="center", va="center", fontsize=10.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=DANGER_LIGHT, ec=DANGER, lw=1))
    ax.text(1.5, 0.38, "미끄러짐 1/3", ha="center", va="center", fontsize=10.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=DANGER_LIGHT, ec=DANGER, lw=1))
    ax.text(0.5, 1.5, "뒤로는 0", ha="center", va="center", fontsize=10, color=INK_2)
    ax.set_title("(가) 얼음 한가운데서 '오른쪽'을 고르면", pad=6)
    ax.text(1.5, -0.55, "고른 방향과 직각인 두 방향으로 미끄러질 수 있다", ha="center", fontsize=10, color=INK_2)

    # (나) 출발 칸(0)에서 오른쪽
    ax = axes[1]
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(-0.95, 3.55)
    desc = "".join(MAP_4x4)
    for s in (0, 1, 2, 4, 5, 6):                    # 왼쪽 위 두 줄 세 칸
        r, c = divmod(s, 4)
        x, y = c, 1.5 - r                            # 0행은 y 1.5~2.5, 1행은 y 0.5~1.5
        ch = desc[s]
        ax.add_patch(Rectangle((x, y), 1, 1, fc=CELL_FILL[ch], ec="white", lw=2.5))
        ax.text(x + 0.07, y + 0.93, str(s), ha="left", va="top", fontsize=9,
                color="#d0d0d0" if ch == "H" else INK_2)
        if ch == "H":
            ax.text(x + 0.5, y + 0.5, "H", ha="center", va="center", fontsize=14, color="white", weight="bold")
    ax.plot([-0.03, 3], [2.53, 2.53], color=INK, lw=4, solid_capstyle="butt")       # 호수 가장자리(벽)
    ax.plot([-0.03, -0.03], [0.5, 2.53], color=INK, lw=4, solid_capstyle="butt")
    ax.text(3.08, 2.53, "벽", ha="left", va="center", fontsize=10, color=INK)
    cx, cy = 0.5, 2.0
    walker(ax, (cx, cy), r=0.15)
    arrow(ax, (cx + 0.2, cy), (cx + 0.98, cy), color=AGENT, lw=2.6, ms=18)
    arrow(ax, (cx, cy - 0.2), (cx, cy - 0.78), color=DANGER, lw=2.0, ms=16, ls=(0, (4, 2)))
    # 위로 미끄러져 벽에 부딪히고 제자리로 돌아온다
    arrow(ax, (cx - 0.1, cy + 0.17), (cx + 0.1, cy + 0.17), color=DANGER, lw=2.0, ms=12,
          connectionstyle="arc3,rad=-2.2", ls=(0, (3, 2)))
    ax.text(1.5, 2.0, "1/3", ha="center", va="center", fontsize=11, color=AGENT, weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=AGENT, lw=1))
    ax.text(0.5, 1.0, "1/3", ha="center", va="center", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc=DANGER_LIGHT, ec=DANGER, lw=1))
    ax.text(0.0, 3.0, "위로 미끄러지면 벽에 막혀 제자리 1/3", ha="left", va="center", fontsize=10, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=DANGER_LIGHT, ec=DANGER, lw=1))
    ax.set_title("(나) 출발 칸(0)에서 '오른쪽'을 고르면", pad=6)
    ax.text(1.5, 0.05, "다음 칸 1: 1/3   ·   다음 칸 4: 1/3   ·   제자리 0: 1/3", ha="center", fontsize=10.5,
            color=INK)
    ax.text(1.5, -0.55, "셋을 더하면 1이다", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig02_slip_rule.png")


# ------------------------------------------------------------------ 그림 3
def fig03_mdp_loop():
    """에이전트와 환경이 주고받는 고리. 한 바퀴가 한 걸음."""
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    # 에이전트
    box(ax, 0.4, 1.3, 3.0, 2.4, fc=AGENT_LIGHT, ec=AGENT, lw=1.6, r=0.15)
    ax.text(1.9, 3.15, "에이전트", ha="center", fontsize=14, color=INK, weight="bold")
    ax.text(1.9, 2.45, r"정책 $\pi(a \mid s)$", ha="center", fontsize=12, color=AGENT)
    ax.text(1.9, 1.85, "칸을 보고 방향을 고른다", ha="center", fontsize=10, color=INK_2)
    # 환경
    box(ax, 7.6, 0.6, 3.6, 3.8, fc=NEUTRAL_FILL, ec=NEUTRAL, lw=1.6, r=0.15)
    ax.text(9.4, 4.0, "환경(빙판길)", ha="center", fontsize=14, color=INK, weight="bold")
    draw_lake(ax, x0=8.55, y0=1.65, size=0.425, names=False, numbers=False, fs_letter=7.5)
    ax.text(9.4, 1.25, r"전이 확률 $P(s' \mid s, a)$", ha="center", fontsize=11, color=INK)
    ax.text(9.4, 0.85, "목표에 닿으면 보상 1", ha="center", fontsize=10, color=INK_2)
    # 행동: 에이전트 → 환경
    arrow(ax, (3.5, 3.3), (7.5, 3.3), color=AGENT, lw=2.2, ms=16)
    ax.text(5.5, 3.6, r"행동 $a_t$  (0 왼쪽 · 1 아래 · 2 오른쪽 · 3 위)", ha="center", fontsize=11, color=INK)
    ax.text(5.5, 2.95, "env.step(a)", ha="center", fontsize=10, color=AGENT, family="DejaVu Sans Mono")
    # 상태와 보상: 환경 → 에이전트
    arrow(ax, (7.5, 1.75), (3.5, 1.75), color=INK_2, lw=2.2, ms=16)
    ax.text(5.5, 2.05, r"다음 상태 $s_{t+1}$ (칸 번호)", ha="center", fontsize=11, color=INK)
    arrow(ax, (7.5, 1.2), (3.5, 1.2), color=REWARD, lw=2.2, ms=16)
    ax.text(5.5, 0.82, r"보상 $r_t$ (목표면 1, 아니면 0)", ha="center", fontsize=11, color=INK)
    ax.text(5.5, 0.35, "obs, reward, terminated, truncated, info = env.step(a)", ha="center", fontsize=9.5, color=INK_2,
            family="DejaVu Sans Mono")
    ax.text(5.75, 4.65, r"한 바퀴가 한 걸음(스텝): $s_t \rightarrow a_t \rightarrow (r_t,\ s_{t+1}) \rightarrow a_{t+1} \rightarrow \cdots$",
            ha="center", fontsize=11.5, color=INK)
    save(fig, "fig03_mdp_loop.png")


# ------------------------------------------------------------------ 그림 4
def fig04_policies(rates):
    """결정론적 정책(칸마다 화살표 하나)과 확률적 정책(무작위, 네 방향 1/4씩)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.0), gridspec_kw={"wspace": 0.15})
    desc = "".join(MAP_4x4)
    for ax in axes:
        ax.set_xlim(-0.1, 4.1)
        ax.set_ylim(-1.15, 4.1)
        ax.set_aspect("equal")
        ax.axis("off")
        draw_lake(ax, names=False, letters=False)
        for s, ch in enumerate(desc):
            if ch in "HG":
                x, y = center(s)
                ax.text(x, y, ch, ha="center", va="center", fontsize=15, color="white", weight="bold")
    # (가) 곧장 가는 정책
    ax = axes[0]
    for s, a in STRAIGHT.items():
        x, y = center(s)
        dx, dy = VEC[a]
        arrow(ax, (x - 0.28 * dx, y - 0.28 * dy), (x + 0.3 * dx, y + 0.3 * dy), color=AGENT, lw=2.6, ms=20)
    ax.set_title("(가) 결정론적 정책: '곧장 가는 정책'", pad=6)
    ax.text(2, -0.4, f"미끄럽지 않은 길 {rates['straight_flat']:.0%}  ·  미끄러운 길 {rates['straight_slip']:.1%}",
            ha="center", fontsize=11, color=INK)
    ax.text(2, -0.85, "칸마다 행동 하나. 출발 칸에서 0→4→8→9→13→14→15", ha="center", fontsize=10, color=INK_2)
    # (나) 무작위 정책
    ax = axes[1]
    for s, ch in enumerate(desc):
        if ch in "HG":
            continue
        x, y = center(s)
        for a in range(4):
            dx, dy = VEC[a]
            arrow(ax, (x + 0.08 * dx, y + 0.08 * dy), (x + 0.36 * dx, y + 0.36 * dy), color=AGENT, lw=1.4, ms=10)
        ax.text(x + 0.27, y + 0.27, "1/4", ha="center", va="center", fontsize=7.5, color=INK_2)
    ax.set_title("(나) 확률적 정책: 무작위 정책", pad=6)
    ax.text(2, -0.4, f"미끄럽지 않은 길 {rates['random_flat']:.1%}  ·  미끄러운 길 {rates['random_slip']:.1%}",
            ha="center", fontsize=11, color=INK)
    ax.text(2, -0.85, "모든 칸에서 네 방향을 1/4씩 고른다", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig04_policies.png")


# ------------------------------------------------------------------ 그림 5
def random_episodes(n=400, seed=0):
    """미끄러운 길에서 무작위로 n판. 판마다 [(칸, 고른 행동, 다음 칸)] 목록."""
    env, rng = FrozenLake(slippery=True, seed=seed), np.random.default_rng(seed)
    out = []
    for _ in range(n):
        traj = run_episode(env, random_policy, rng)
        states = [s for s, _, _ in traj] + [env.s]
        out.append([(s, a, s2) for (s, a, _), s2 in zip(traj, states[1:])])
    return out


def draw_path(ax, steps):
    env = FrozenLake(slippery=False)
    seen = defaultdict(int)
    for k, (s, a, s2) in enumerate(steps, start=1):
        intended = env._move(s, a) == s2
        color, ls = (AGENT, "-") if intended else (DANGER, (0, (4, 2)))
        x1, y1 = center(s)
        if s2 == s:                                  # 벽에 막혀 제자리
            d = a if intended else next(b for b in ((a - 1) % 4, (a + 1) % 4) if env._move(s, b) == s)
            dx, dy = VEC[d]
            px, py = x1 + 0.3 * dx, y1 + 0.3 * dy
            ax.add_patch(Circle((px, py), 0.11, fill=False, ec=color, lw=1.8, ls=ls, zorder=4))
            ax.text(px, py, str(k), ha="center", va="center", fontsize=8.5, color=INK, weight="bold", zorder=6)
            continue
        x2, y2 = center(s2)
        key = tuple(sorted((s, s2)))
        off = [0.0, 0.22, -0.22, 0.33][seen[key] % 4]
        seen[key] += 1
        (ax1, ay1), (ax2, ay2) = center(key[0]), center(key[1])
        nx, ny = -(ay2 - ay1), (ax2 - ax1)           # 칸 사이 선에 수직인 방향(오가는 방향과 상관없이 같게)
        sx, sy, ex, ey = x1 + off * nx, y1 + off * ny, x2 + off * nx, y2 + off * ny
        arrow(ax, (sx + 0.2 * (ex - sx), sy + 0.2 * (ey - sy)), (sx + 0.8 * (ex - sx), sy + 0.8 * (ey - sy)),
              color=color, lw=2.0, ms=14, ls=ls, zorder=4)
        side = -1 if off < 0 else 1
        mx, my = (sx + ex) / 2 + side * 0.12 * nx, (sy + ey) / 2 + side * 0.12 * ny
        ax.text(mx, my, str(k), ha="center", va="center", fontsize=8.5, color=INK, weight="bold", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="none", alpha=0.9))


def fig05_random_walks(episodes):
    fall_i = 0
    win_i = next(i for i, ep in enumerate(episodes) if ep[-1][2] == 15)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9), gridspec_kw={"wspace": 0.12})
    fig.subplots_adjust(bottom=0.12)
    for ax, i in zip(axes, (fall_i, win_i)):
        ax.set_xlim(-0.1, 4.1)
        ax.set_ylim(-0.05, 4.1)
        ax.set_aspect("equal")
        ax.axis("off")
        draw_lake(ax, names=False, fs_letter=13)
        draw_path(ax, episodes[i])
        ep = episodes[i]
        end = ep[-1][2]
        what = "목표에 닿음(처음 성공)" if end == 15 else f"구멍({end}번 칸)에 빠짐"
        ax.set_title(f"({'가' if i == fall_i else '나'}) {i + 1}번째 판: {len(ep)}걸음 만에 {what}", pad=6)
    handles = [Line2D([0], [0], color=AGENT, lw=2, label="고른 방향으로 감"),
               Line2D([0], [0], color=DANGER, lw=2, ls=(0, (4, 2)), label="미끄러짐"),
               Line2D([0], [0], marker="o", color="white", markeredgecolor=INK_2, markersize=10,
                      label="벽에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.02))
    fig.text(0.5, -0.01, "숫자는 몇 번째 걸음인지를 뜻한다. 미끄러운 길, 무작위 정책, 씨앗 0", ha="center",
             fontsize=10, color=INK_2)
    save(fig, "fig05_random_walks.png")


# ------------------------------------------------------------------ 그림 6
def episodes_to_first_success(repeats=2000, seed=0):
    """미끄럽지 않은 길에서 무작위로 걸어 처음 성공할 때까지 걸린 판 수를 repeats번 잰다."""
    env, rng = FrozenLake(slippery=False, seed=seed), np.random.default_rng(seed)
    counts = []
    for _ in range(repeats):
        n = 1
        while run_episode(env, random_policy, rng)[-1][2] != 1.0:
            n += 1
        counts.append(n)
    return np.array(counts)


def fig06_first_success(counts):
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    bins = np.arange(0, counts.max() + 11, 10)
    heights, _, _ = ax.hist(counts, bins=bins, color=AGENT, alpha=0.85, edgecolor="white", linewidth=0.6)
    ax.set_ylim(0, heights.max() * 1.22)
    med, mean = np.median(counts), counts.mean()
    ax.axvline(med, color=INK, ls="--", lw=1.4)
    ax.axvline(mean, color=INK_2, ls=":", lw=1.8)
    top = ax.get_ylim()[1]
    bb = dict(boxstyle="round,pad=0.2", fc="white", ec="none")
    ax.text(med - 4, top * 0.97, f"중앙값 {med:.0f}판", fontsize=11, color=INK, va="top", ha="right", bbox=bb, zorder=5)
    ax.text(mean + 6, top * 0.80, f"평균 {mean:.1f}판", fontsize=11, color=INK_2, va="top", bbox=bb, zorder=5)
    ax.annotate(f"가장 오래 걸린 경우 {counts.max()}판", xy=(counts.max() - 5, 2), xytext=(counts.max() - 5, top * 0.25),
                fontsize=10, color=INK_2, ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))
    ax.set_xlabel("처음 성공할 때까지 걸린 판 수")
    ax.set_ylabel(f"횟수({len(counts):,}번 가운데)")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig06_first_success.png")


# ------------------------------------------------------------------ 본문의 숫자
def exact_success(env, probs, horizon=100):
    """정책 probs[s, a]로 horizon걸음 안에 목표에 닿을 정확한 확률(출발 칸 기준)."""
    V = np.zeros(env.nS)
    for _ in range(horizon):
        V2 = np.zeros(env.nS)
        for s in range(env.nS):
            if env.cell(s) in "HG":
                continue
            for a in range(env.nA):
                V2[s] += probs[s, a] * sum(p * (r + (0.0 if done else V[s2])) for p, s2, r, done in env.P[s][a])
        V = V2
    return V[env.start]


def replay_success(env, actions):
    """행동 순서 actions를 칸과 상관없이 그대로 누를 때 목표에 닿을 정확한 확률."""
    dist, win = {env.start: 1.0}, 0.0
    for a in actions:
        nxt = defaultdict(float)
        for s, p in dist.items():
            for q, s2, r, done in env.P[s][a]:
                if done:
                    win += p * q * r
                else:
                    nxt[s2] += p * q
        dist = nxt
    return win


def transition_tables_match():
    import gymnasium as gym

    def table(P):
        out = {}
        for s in range(16):
            for a in range(4):
                d = defaultdict(float)
                for p, s2, r, done in P[s][a]:
                    d[(int(s2), float(r), bool(done))] += p
                out[s, a] = {k: round(v, 9) for k, v in d.items()}
        return out

    return {slip: table(gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slip).unwrapped.P)
            == table(FrozenLake(slippery=slip).P) for slip in (True, False)}


def print_numbers():
    rnd = np.full((16, 4), 0.25)
    det = np.zeros((16, 4))
    for s in range(16):
        det[s, STRAIGHT.get(s, LEFT)] = 1.0
    print("무작위 걷기 성공률(10만 판, seed=1): 미끄러운 길",
          success_rate(FrozenLake(slippery=True), random_policy, 100000, seed=1),
          "/ 미끄럽지 않은 길", success_rate(FrozenLake(slippery=False), random_policy, 100000, seed=1))
    print("무작위 걷기 정확한 값(100걸음): 미끄러운 길", exact_success(FrozenLake(slippery=True), rnd),
          "/ 미끄럽지 않은 길", exact_success(FrozenLake(slippery=False), rnd))
    print("곧장 가는 정책(10만 판, seed=1): 미끄러운 길",
          success_rate(FrozenLake(slippery=True), straight_policy, 100000, seed=1),
          "/ 미끄럽지 않은 길", success_rate(FrozenLake(slippery=False), straight_policy, 100000, seed=1),
          "/ 정확한 값(미끄러운 길)", exact_success(FrozenLake(slippery=True), det))
    # 무작위 걷기 10만 판의 끝(success_rate와 같은 난수 흐름)
    env, rng = FrozenLake(slippery=True, seed=1), np.random.default_rng(1)
    lens, wins, trunc = [], [], 0
    for _ in range(100000):
        tr = run_episode(env, random_policy, rng)
        lens.append(len(tr))
        if tr[-1][2] == 1.0:
            wins.append(len(tr))
        elif env.cell(env.s) not in "HG":
            trunc += 1
    print(f"무작위 걷기 10만 판: 성공 {len(wins)}, 구멍 {100000 - len(wins) - trunc}, 잘림 {trunc}, "
          f"평균 {np.mean(lens):.2f}걸음, 성공한 판 평균 {np.mean(wins):.2f}걸음(가장 짧은 판 {min(wins)}걸음, "
          f"6걸음 성공 {wins.count(6)}판)")
    counts = episodes_to_first_success()
    print(f"처음 성공까지(미끄럽지 않은 길, 2,000번): 중앙값 {np.median(counts):.0f}, 평균 {counts.mean():.2f}, "
          f"10판 안 {np.mean(counts <= 10):.3f}, 200판 이상 {np.mean(counts >= 200):.3f}, 최대 {counts.max()}")
    episodes = random_episodes()
    win_i = next(i for i, ep in enumerate(episodes) if ep[-1][2] == 15)
    acts = [a for _, a, _ in episodes[win_i]]
    print(f"그림 5: 1번째 판 {len(episodes[0])}걸음, 처음 성공은 {win_i + 1}번째 판({len(acts)}걸음), 행동 {acts}")
    print("그 아홉 행동을 그대로 되풀이할 때 성공 확률(미끄러운 길):", replay_success(FrozenLake(slippery=True), acts))
    print("Gymnasium과 rlstudy의 전이 표가 같은가:", transition_tables_match())


def main():
    if "--numbers" in sys.argv:
        print_numbers()
        return
    rates = {"straight_flat": 1.0, "straight_slip": success_rate(FrozenLake(slippery=True), straight_policy, 100000, seed=1),
             "random_flat": success_rate(FrozenLake(slippery=False), random_policy, 100000, seed=1),
             "random_slip": success_rate(FrozenLake(slippery=True), random_policy, 100000, seed=1)}
    fig01_frozen_lake()
    fig02_slip_rule()
    fig03_mdp_loop()
    fig04_policies(rates)
    fig05_random_walks(random_episodes())
    fig06_first_success(episodes_to_first_success())


if __name__ == "__main__":
    main()
