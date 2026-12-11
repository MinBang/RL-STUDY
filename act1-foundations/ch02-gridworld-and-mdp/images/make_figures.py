"""1.2 README의 그림을 그리고, 본문의 숫자를 다시 계산하는 스크립트.

1.2는 미끄럽지 않은 빙판길(결정론적 환경)만 다룹니다. 미끄러운 길은 1.5에서 다룹니다.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch02-gridworld-and-mdp/images/make_figures.py            # 그림 10장
    python act1-foundations/ch02-gridworld-and-mdp/images/make_figures.py --numbers  # 본문의 숫자(1분 남짓)

색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 빙판길 그리기 함수(draw_lake)는 1.3~1.5의 그림과 생김새를
맞추는 기준입니다. 미끄럽지 않은 길은 snow=True(얼음 위의 옅은 눈 무늬)로 그립니다.
"""
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, DOWN, LEFT, MAP_4x4, RIGHT, UP, FrozenLake,  # noqa: E402
                                random_policy, run_episode, success_rate)

INK, INK_2 = "#191919", "#666666"
NEUTRAL, NEUTRAL_FILL = "#666666", "#efefef"
AGENT, AGENT_LIGHT = "#6a4ce2", "#e4ddfb"
REWARD, REWARD_LIGHT = "#00b894", "#d4f3ec"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
CELL_FILL = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}
CELL_NAME = {"S": "출발", "F": "얼음", "H": "구멍", "G": "목표"}
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)
DESC = "".join(MAP_4x4)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

FLAT = FrozenLake(slippery=False)          # 미끄럽지 않은 길: 전이 규칙을 찾아보는 데만 쓴다

# 기준 한 판(1.2~1.4가 같이 쓴다): 0 →아래→ 4 →아래→ 8 →오른쪽→ 9 →아래→ 13 →오른쪽→ 14 →오른쪽→ 15
REFERENCE_ACTIONS = [DOWN, DOWN, RIGHT, DOWN, RIGHT, RIGHT]
# 4절의 실패한 판과 벽에 막힌 판
HOLE_ACTIONS = [RIGHT, RIGHT, DOWN, RIGHT]                           # 0-1-2-6-7(구멍)
BUMPY_ACTIONS = [UP, DOWN, LEFT, DOWN, RIGHT, DOWN, RIGHT, RIGHT]    # 벽에 두 번 막히고 8걸음 만에 목표
# '곧장 가는 정책': 어느 칸에서 출발해도 가장 짧은 길로 목표에 간다(기준 한 판의 길 + 나머지 칸)
STRAIGHT = {0: DOWN, 1: RIGHT, 2: DOWN, 3: LEFT, 4: DOWN, 6: DOWN, 8: RIGHT, 9: DOWN,
            10: DOWN, 13: RIGHT, 14: RIGHT}


def straight_policy(s, rng):
    return STRAIGHT.get(s, LEFT)


def always_right(s, rng):
    return RIGHT


def nxt(s, a):
    """미끄럽지 않은 길의 전이 규칙 s' = f(s, a)와 보상, 끝났나."""
    (p, s2, r, done), = FLAT.P[s][a]
    return s2, r, done


def walk(actions, start=0):
    """행동 열을 그대로 걸어 [(s, a, r, s2, done)]을 돌려준다. 판이 끝나면 멈춘다."""
    s, out = start, []
    for a in actions:
        s2, r, done = nxt(s, a)
        out.append((s, a, r, s2, done))
        s = s2
        if done:
            break
    return out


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


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, letters=True, names=True, numbers=True, fs_letter=17, fs_name=9.5,
              fs_number=8.5, snow=True):
    """4×4 빙판길. 칸 (r, c)는 그림에서 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다(0행이 맨 위).
    snow=True면 얼음·출발 칸에 옅은 눈 무늬(흰 점)를 찍는다: 미끄럽지 않은 길(1.2~1.4)의 표시."""
    for s, ch in enumerate(DESC):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        ax.add_patch(Rectangle((x, y), size, size, fc=CELL_FILL[ch], ec="white", lw=2.5 * min(size, 1) ** 0.5))
        if snow and ch in "SF":
            rng = np.random.default_rng(100 + s)
            pts = []
            while len(pts) < 9:
                px, py = rng.uniform(0.08, 0.92, 2)
                if (abs(px - 0.5) < 0.27 and abs(py - 0.48) < 0.33) or (px < 0.3 and py > 0.7):
                    continue                                   # 가운데 글자와 왼쪽 위 번호 자리는 비운다
                pts.append((px, py))
            for px, py in pts:
                ax.add_patch(Circle((x + px * size, y + py * size), 0.026 * size, fc="white", ec="#c9dcef",
                                    lw=0.4, zorder=1.5))
        txt = "white" if ch in "HG" else INK
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=fs_number,
                    color="#d0d0d0" if ch == "H" else ("white" if ch == "G" else INK_2), zorder=2)
        if letters:
            ax.text(x + 0.5 * size, y + (0.56 if names else 0.5) * size, ch, ha="center", va="center",
                    fontsize=fs_letter, color=txt, weight="bold", zorder=2)
        if names:
            ax.text(x + 0.5 * size, y + 0.22 * size, CELL_NAME[ch], ha="center", va="center", fontsize=fs_name,
                    color=txt, zorder=2)
    ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6, zorder=3))


def bori(ax, xy, r=0.17, zorder=6, ghost=False):
    """보리(에이전트): 보라 강아지 얼굴. ghost=True면 지나온 자리에 남긴 옅은 자국."""
    x, y = xy
    if ghost:
        ax.add_patch(Circle(xy, r, fc=AGENT_LIGHT, ec=AGENT, lw=1.2, ls=(0, (2, 2)), zorder=zorder))
        return
    for sx in (-1, 1):
        ax.add_patch(Ellipse((x + sx * 0.78 * r, y + 0.62 * r), 0.62 * r, 1.0 * r, angle=sx * 28, fc=AGENT,
                             ec="white", lw=1.0, zorder=zorder))
    ax.add_patch(Circle(xy, r, fc=AGENT, ec="white", lw=1.2, zorder=zorder + 0.1))
    for sx in (-1, 1):
        ax.add_patch(Circle((x + sx * 0.36 * r, y + 0.15 * r), 0.15 * r, fc="white", ec="none", zorder=zorder + 0.2))
        ax.add_patch(Circle((x + sx * 0.36 * r, y + 0.12 * r), 0.08 * r, fc=INK, ec="none", zorder=zorder + 0.3))
    ax.add_patch(Ellipse((x, y - 0.32 * r), 0.3 * r, 0.22 * r, fc=INK, ec="none", zorder=zorder + 0.3))


def owner(ax, x, y, s=1.0):
    """주인: 회색 사람 모양, 손에 청록 간식."""
    ax.add_patch(Circle((x, y + 0.42 * s), 0.13 * s, fc=NEUTRAL, ec="white", lw=1, zorder=5))
    ax.add_patch(FancyBboxPatch((x - 0.17 * s, y - 0.32 * s), 0.34 * s, 0.58 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.08 * s}", fc=NEUTRAL, ec="white", lw=1,
                                zorder=5))
    ax.plot([x - 0.15 * s, x - 0.42 * s], [y + 0.12 * s, y + 0.3 * s], color=NEUTRAL, lw=4 * s,
            solid_capstyle="round", zorder=4)
    treat(ax, x - 0.5 * s, y + 0.36 * s, s * 0.8)


def treat(ax, x, y, s=1.0):
    """간식(뼈다귀 모양, 청록). 흰 테두리를 둘러 청록 목표 칸 위에서도 보이게 한다."""
    for fc, grow, z in (("white", 0.022, 6.0), (REWARD, 0.0, 6.1)):
        g = grow * s
        ax.add_patch(FancyBboxPatch((x - 0.12 * s - g, y - 0.03 * s - g), 0.24 * s + 2 * g, 0.06 * s + 2 * g,
                                    boxstyle=f"round,pad=0,rounding_size={0.03 * s + g}", fc=fc, ec="none",
                                    zorder=z))
        for dx in (-0.12, 0.12):
            for dy in (-0.035, 0.035):
                ax.add_patch(Circle((x + dx * s, y + dy * s), 0.04 * s + g, fc=fc, ec="none", zorder=z))


def wall_mark(ax, s, a, color=INK_2, lw=2.2, frac=(0.16, 0.40), lane=0.0):
    """칸 s에서 행동 a가 벽에 막힘: 짧은 선 끝에 가로막대(⊥ 모양)."""
    x, y = center(s)
    dx, dy = VEC[a]
    px, py = -dy * lane, dx * lane
    ax.plot([x + frac[0] * dx + px, x + frac[1] * dx + px], [y + frac[0] * dy + py, y + frac[1] * dy + py],
            color=color, lw=lw, solid_capstyle="butt", zorder=4)
    bx, by = x + (frac[1] + 0.02) * dx + px, y + (frac[1] + 0.02) * dy + py
    ax.plot([bx - 0.11 * dy, bx + 0.11 * dy], [by - 0.11 * dx, by + 0.11 * dx], color=color, lw=lw + 0.6,
            solid_capstyle="butt", zorder=4)


def hide_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def corner_letters(ax, fs=11):
    """칸 가운데를 비우고 S·H·G 글자를 오른쪽 아래 구석에 작게 쓴다(보리와 화살표가 가운데를 지나는 그림용)."""
    for s, ch in enumerate(DESC):
        if ch in "SHG":
            x, y = center(s)
            ax.text(x + 0.4, y - 0.4, ch, ha="right", va="bottom", fontsize=fs, weight="bold",
                    color="white" if ch in "HG" else INK_2, zorder=2)


# ------------------------------------------------------------------ 그림 1
def fig01_snowy_lake():
    """비유 그림: 첫눈 덮인 호수를 건너는 보리."""
    fig, ax = plt.subplots(figsize=(11.2, 6.9))
    hide_axes(ax, (-1.75, 9.9), (-2.75, 5.05))
    draw_lake(ax)
    bori(ax, (0.8, 3.45), r=0.15)
    # 보리네 집(호숫가)
    hx, hy = -1.2, 3.25
    ax.add_patch(Rectangle((hx - 0.32, hy - 0.3), 0.64, 0.5, fc=NEUTRAL_FILL, ec=INK_2, lw=1.2))
    ax.add_patch(plt.Polygon([(hx - 0.42, hy + 0.2), (hx + 0.42, hy + 0.2), (hx, hy + 0.55)], fc=INK_2, ec=INK_2))
    ax.add_patch(Rectangle((hx - 0.08, hy - 0.3), 0.16, 0.26, fc="white", ec=INK_2, lw=1))
    ax.text(hx, hy - 0.52, "보리네 집", ha="center", va="center", fontsize=10, color=INK)
    # 주인과 간식(목표 쪽 호숫가)
    owner(ax, 3.62, -0.72, s=0.9)
    ax.text(3.95, -0.85, "주인", ha="left", va="center", fontsize=10, color=INK)

    def note(xy_text, start, end, text, ec=INK_2, color=INK):
        ax.text(*xy_text, text, ha="left", va="center", fontsize=10.5, color=color,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=ec, lw=1.0))
        arrow(ax, start, end, color=ec, lw=1.1, ms=10)

    note((0.0, 4.62), (0.5, 4.42), (0.5, 4.04), "출발(S): 판마다 0번 칸에서 시작한다")
    note((5.35, 3.5), (5.3, 3.5), (4.02, 3.5), "얼음(F): 첫눈이 덮여 미끄럽지 않다")
    note((5.35, 2.5), (5.3, 2.5), (4.02, 2.5), "구멍(H): 빠지면 그 판은 끝(보상 0)", ec=INK)
    ax.text(5.35, 1.62, "보리(보라): 지금 몇 번 칸에 있는지만 안다", ha="left", va="center", fontsize=10.5,
            color=INK)
    bori(ax, (5.15, 1.62), r=0.11)
    note((5.35, 0.5), (5.3, 0.5), (4.02, 0.5), "목표(G): 주인이 간식을 들고 부른다(보상 1)", ec=REWARD)
    ax.text(4.1, -1.65, "보리는 왼쪽·아래·오른쪽·위 가운데 한 방향으로 발을 내디디고, 그 방향으로 정확히 한 칸 간다.",
            ha="center", fontsize=10.5, color=INK)
    ax.text(4.1, -2.1, "호숫가 쪽으로 내디디면 둑에 막혀 제자리. 구멍에 빠지면 주인이 건져 올려 출발 칸에서 새 판을 시작한다.",
            ha="center", fontsize=10.5, color=INK)
    ax.text(4.1, -2.55, "흰 점은 얼음 위에 덮인 첫눈", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig01_snowy_lake.png")


# ------------------------------------------------------------------ 그림 2
def fig02_map_and_actions():
    """(가) 칸 번호와 행·열, (나) 행동 네 가지."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.9), gridspec_kw={"wspace": 0.08, "width_ratios": [1.1, 1]})
    ax = axes[0]
    hide_axes(ax, (-0.95, 4.15), (-1.2, 4.6))
    draw_lake(ax, letters=False, names=False, numbers=False)
    for s, ch in enumerate(DESC):
        x, y = center(s)
        col = "white" if ch in "HG" else INK
        ax.text(x, y + 0.05, str(s), ha="center", va="center", fontsize=20, color=col, weight="bold", zorder=2)
        ax.text(x, y - 0.3, f"{ch} {CELL_NAME[ch]}", ha="center", va="center", fontsize=9, color=col, zorder=2)
    for i in range(4):
        ax.text(-0.12, 3.5 - i, f"{i}행", ha="right", va="center", fontsize=11, color=INK_2)
        ax.text(i + 0.5, 4.12, f"{i}열", ha="center", va="bottom", fontsize=11, color=INK_2)
    ax.add_patch(Rectangle((1.03, 1.03), 0.94, 0.94, fill=False, ec=AGENT, lw=3, zorder=4))
    ax.text(2.0, -0.4, "칸 번호 = 행 × 4 + 열", ha="center", fontsize=12, color=INK)
    ax.text(2.0, -0.88, "예: 2행 1열은 2 × 4 + 1 = 9 (보라 테두리)", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(가) 칸 번호: 왼쪽 위가 0, 오른쪽 아래가 15", pad=24)

    ax = axes[1]
    hide_axes(ax, (-0.25, 3.25), (-1.2, 4.6))
    for c, r in [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]:
        ax.add_patch(Rectangle((c, 0.3 + 2 - r), 1, 1, fc=CELL_FILL["F"], ec="white", lw=2.5))
    cx, cy = 1.5, 1.8
    bori(ax, (cx, cy), r=0.2)
    labels = {LEFT: "0 왼쪽", DOWN: "1 아래", RIGHT: "2 오른쪽", UP: "3 위"}
    for a in (LEFT, DOWN, RIGHT, UP):
        dx, dy = VEC[a]
        arrow(ax, (cx + 0.27 * dx, cy + 0.27 * dy), (cx + 0.95 * dx, cy + 0.95 * dy), color=AGENT, lw=2.6, ms=18)
        tx, ty = cx + 1.25 * dx, cy + 1.25 * dy
        if a in (LEFT, RIGHT):
            tx, ty = cx + 1.0 * dx, cy - 0.32
        ax.text(tx, ty, labels[a], ha="center", va="center", fontsize=12, color=INK, weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AGENT, lw=1))
    ax.text(1.5, -0.4, "행동 번호는 Gymnasium과 같다", ha="center", fontsize=12, color=INK)
    ax.text(1.5, -0.88, "왼쪽(0)에서 시작해 시계 반대 방향으로 돈다", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(나) 행동: 네 방향 가운데 하나를 고른다", pad=24)
    save(fig, "fig02_map_and_actions.png")


# ------------------------------------------------------------------ 그림 3
def transition_kinds():
    """(칸, 행동) 짝 44개를 결과에 따라 나눈다: 얼음/벽/구멍/목표."""
    kinds = defaultdict(list)
    for s, ch in enumerate(DESC):
        if ch in "HG":
            continue
        for a in range(4):
            s2, r, done = nxt(s, a)
            k = "wall" if s2 == s else ("goal" if r == 1 else ("hole" if done else "ice"))
            kinds[k].append((s, a, s2))
    return kinds


def fig03_transition_rule():
    """전이 규칙 s' = f(s, a): 칸마다 네 행동의 결과."""
    kinds = transition_kinds()
    color = {"ice": AGENT, "hole": DANGER, "goal": REWARD, "wall": INK_2}
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    hide_axes(ax, (-0.1, 9.6), (-0.35, 4.1))
    draw_lake(ax, letters=False, names=False, fs_number=9)
    for s, ch in enumerate(DESC):
        if ch in "HG":
            x, y = center(s)
            ax.text(x, y, ch, ha="center", va="center", fontsize=15, color="white", weight="bold", zorder=2)
    halo = [pe.withStroke(linewidth=5, foreground="white")]
    for k, items in kinds.items():
        for s, a, s2 in items:
            if k == "wall":
                wall_mark(ax, s, a, frac=(0.18, 0.38))
                continue
            (x, y), (dx, dy) = center(s), VEC[a]
            off = 0.1                                   # 진행 방향의 왼쪽 차선: 마주 오는 화살표와 겹치지 않게
            px, py = -dy * off, dx * off
            arrow(ax, (x + 0.17 * dx + px, y + 0.17 * dy + py), (x + 0.74 * dx + px, y + 0.74 * dy + py),
                  color=color[k], lw=2.0 if k == "ice" else 2.6, ms=13, zorder=4,
                  path_effects=halo if k == "goal" else None)
    # 설명(오른쪽)
    lx = 4.55
    items = [("ice", f"다른 얼음 칸으로 한 칸 ({len(kinds['ice'])}개)", "판이 이어진다"),
             ("wall", f"호숫가(벽)에 막혀 제자리 ({len(kinds['wall'])}개)", "칸은 그대로, 판은 이어진다"),
             ("hole", f"구멍으로 ({len(kinds['hole'])}개)", "보상 0, 판이 끝난다"),
             ("goal", f"목표로 ({len(kinds['goal'])}개: 14번 칸의 오른쪽뿐)", "보상 1, 판이 끝난다")]
    for i, (k, t1, t2) in enumerate(items):
        y = 3.45 - i * 0.82
        if k == "wall":
            ax.plot([lx, lx + 0.42], [y, y], color=INK_2, lw=2.2, solid_capstyle="butt")
            ax.plot([lx + 0.44, lx + 0.44], [y - 0.11, y + 0.11], color=INK_2, lw=2.8)
        else:
            arrow(ax, (lx, y), (lx + 0.5, y), color=color[k], lw=2.4, ms=14)
        ax.text(lx + 0.7, y + 0.12, t1, ha="left", va="center", fontsize=11, color=INK)
        ax.text(lx + 0.7, y - 0.2, t2, ha="left", va="center", fontsize=9.5, color=INK_2)
    ax.text(lx, 0.12, "구멍(H)과 목표(G)는 닿는 순간 판이 끝나므로 화살표가 없다.", ha="left", fontsize=10,
            color=INK_2)
    ax.text(lx, -0.25, "얼음 칸 11개 × 행동 4개 = 44개의 (칸, 행동) 짝", ha="left", fontsize=10, color=INK_2)
    save(fig, "fig03_transition_rule.png")


# ------------------------------------------------------------------ 그림 4
def fig04_reference_episode():
    """기준 한 판을 6컷으로: 걸음마다 보리가 한 칸씩 옮겨 간다."""
    steps = walk(REFERENCE_ACTIONS)
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 9.2), gridspec_kw={"wspace": 0.06, "hspace": 0.1})
    for t, (ax, (s, a, r, s2, done)) in enumerate(zip(axes.flat, steps)):
        hide_axes(ax, (-0.1, 4.1), (-0.75, 4.1))
        draw_lake(ax, names=False, letters=False)
        corner_letters(ax)
        path = [st[0] for st in steps[:t]] + [s]
        if len(path) > 1:
            xs, ys = zip(*[center(p) for p in path])
            ax.plot(xs, ys, color=AGENT, lw=2.2, alpha=0.35, zorder=3, solid_capstyle="round")
            for p in path[:-1]:
                ax.add_patch(Circle(center(p), 0.05, fc=AGENT, alpha=0.45, ec="none", zorder=3))
        bori(ax, center(s), r=0.15, ghost=True, zorder=4)
        (x1, y1), (x2, y2) = center(s), center(s2)
        arrow(ax, (x1 + 0.2 * (x2 - x1), y1 + 0.2 * (y2 - y1)), (x1 + 0.72 * (x2 - x1), y1 + 0.72 * (y2 - y1)),
              color=AGENT, lw=2.8, ms=18, zorder=5)
        bori(ax, (x2, y2 + (0.0 if s2 != 15 else 0.08)), r=0.16, zorder=7)
        ax.set_title(f"t = {t}:  칸 {s}에서 '{ACTIONS[a]}' → 칸 {s2}", pad=6, fontsize=12.5)
        if done:
            treat(ax, x2 - 0.2, y2 - 0.33, 1.0)
            ax.text(2.0, -0.42, f"보상 r = {r:.0f}  ·  목표에 닿아 판이 끝남", ha="center", fontsize=11.5,
                    color=INK, weight="bold", bbox=dict(boxstyle="round,pad=0.3", fc=REWARD_LIGHT, ec=REWARD))
        else:
            ax.text(2.0, -0.42, f"보상 r = {r:.0f}  ·  판은 이어진다", ha="center", fontsize=11.5, color=INK)
    fig.text(0.5, 0.07, "점선 동그라미는 걸음 전의 자리, 보라 강아지는 걸음 뒤의 자리, 옅은 선은 지나온 길이다.",
             ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig04_reference_episode.png")


# ------------------------------------------------------------------ 그림 5
def draw_path_numbered(ax, steps):
    """steps = [(s, a, r, s2, done)]. 칸을 옮긴 걸음은 화살표, 벽에 막힌 걸음은 동그라미. 숫자는 걸음 번호 t."""
    seen = defaultdict(int)
    for t, (s, a, r, s2, done) in enumerate(steps):
        x1, y1 = center(s)
        if s2 == s:
            dx, dy = VEC[a]
            wall_mark(ax, s, a, color=INK_2, frac=(0.16, 0.36))
            px, py = (x1 + 0.28, y1 + 0.27 * dy) if dx == 0 else (x1 + 0.27 * dx, y1 - 0.28)
            ax.add_patch(Circle((px, py), 0.12, fc="white", ec=INK_2, lw=1.6, zorder=5))
            ax.text(px, py, str(t), ha="center", va="center", fontsize=9, color=INK, weight="bold", zorder=6)
            continue
        x2, y2 = center(s2)
        key = tuple(sorted((s, s2)))
        off = [0.0, 0.18, -0.18][seen[key] % 3]
        seen[key] += 1
        nx, ny = -(y2 - y1), (x2 - x1)
        sx, sy, ex, ey = x1 + off * nx, y1 + off * ny, x2 + off * nx, y2 + off * ny
        col = DANGER if (done and r == 0) else (REWARD if r == 1 else AGENT)
        arrow(ax, (sx + 0.2 * (ex - sx), sy + 0.2 * (ey - sy)), (sx + 0.78 * (ex - sx), sy + 0.78 * (ey - sy)),
              color=col, lw=2.4, ms=16, zorder=4,
              path_effects=[pe.withStroke(linewidth=5, foreground="white")] if r == 1 else None)
        mx, my = (sx + ex) / 2 + 0.15 * nx, (sy + ey) / 2 + 0.15 * ny
        ax.text(mx, my, str(t), ha="center", va="center", fontsize=9, color=INK, weight="bold", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.95))


def fig05_other_episodes():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.9), gridspec_kw={"wspace": 0.1})
    fig.subplots_adjust(bottom=0.1)
    for ax, actions, title in [
        (axes[0], HOLE_ACTIONS, "(가) 구멍에 빠진 판: 4걸음 만에 7번 구멍"),
        (axes[1], BUMPY_ACTIONS, "(나) 벽에 두 번 막힌 판: 8걸음 만에 목표"),
    ]:
        hide_axes(ax, (-0.1, 4.1), (-0.55, 4.1))
        draw_lake(ax, names=False, fs_letter=13)
        steps = walk(actions)
        draw_path_numbered(ax, steps)
        end = steps[-1][3]
        if steps[-1][2] == 0:
            x, y = center(end)
            ax.text(x + 0.24, y - 0.22, "빠짐", ha="center", va="center", fontsize=9.5, color="white",
                    bbox=dict(boxstyle="round,pad=0.2", fc=DANGER, ec="none"), zorder=7)
        else:
            x, y = center(end)
            treat(ax, x + 0.24, y - 0.28, 1.0)
        bori(ax, center(end), r=0.14 if steps[-1][2] == 1 else 0.13, zorder=8)
        ax.set_title(title, pad=6)
        acts = " · ".join(ACTIONS[a] for a in actions)
        ax.text(2.0, -0.3, f"행동: {acts}", ha="center", fontsize=10, color=INK_2)
    handles = [Line2D([0], [0], color=AGENT, lw=2.2, label="한 칸 옮긴 걸음"),
               Line2D([0], [0], color=DANGER, lw=2.2, label="구멍에 빠진 걸음"),
               Line2D([0], [0], color=REWARD, lw=2.2, label="목표에 닿은 걸음"),
               Line2D([0], [0], marker="o", color="white", markeredgecolor=INK_2, markersize=11,
                      label="벽에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.03, "숫자는 걸음 번호 t(0부터 센다)", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig05_other_episodes.png")


# ------------------------------------------------------------------ 그림 6
def fig06_mdp_loop():
    """에이전트(보리)와 환경(빙판길)이 주고받는 고리. 한 바퀴가 한 걸음."""
    fig, ax = plt.subplots(figsize=(11.5, 5.3))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-0.2, 5.1)
    ax.axis("off")
    box(ax, 0.4, 1.3, 3.0, 2.4, fc=AGENT_LIGHT, ec=AGENT, lw=1.6, r=0.15)
    bori(ax, (0.95, 3.2), r=0.2)
    ax.text(2.1, 3.2, "에이전트(보리)", ha="center", va="center", fontsize=13.5, color=INK, weight="bold")
    ax.text(1.9, 2.45, r"정책 $\pi$", ha="center", fontsize=12, color=INK)
    ax.text(1.9, 1.85, "칸 번호를 보고 방향을 고른다", ha="center", fontsize=10, color=INK_2)
    box(ax, 7.6, 0.45, 3.6, 4.05, fc=NEUTRAL_FILL, ec=NEUTRAL, lw=1.6, r=0.15)
    ax.text(9.4, 4.1, "환경(눈 덮인 빙판길)", ha="center", fontsize=13.5, color=INK, weight="bold")
    draw_lake(ax, x0=8.55, y0=1.75, size=0.425, names=False, numbers=False, fs_letter=7.5)
    ax.text(9.4, 1.35, r"전이 규칙 $s' = f(s, a)$", ha="center", fontsize=11, color=INK)
    ax.text(9.4, 0.85, "목표에 닿으면 보상 1", ha="center", fontsize=10, color=INK_2)
    arrow(ax, (3.5, 3.3), (7.5, 3.3), color=AGENT, lw=2.2, ms=16)
    ax.text(5.5, 3.6, r"행동 $a_t$  (0 왼쪽 · 1 아래 · 2 오른쪽 · 3 위)", ha="center", fontsize=11, color=INK)
    ax.text(5.5, 2.95, "env.step(a)", ha="center", fontsize=10, color=INK_2, family="DejaVu Sans Mono")
    arrow(ax, (7.5, 1.75), (3.5, 1.75), color=INK_2, lw=2.2, ms=16)
    ax.text(5.5, 2.05, r"다음 상태 $s_{t+1}$ (칸 번호)", ha="center", fontsize=11, color=INK)
    arrow(ax, (7.5, 1.2), (3.5, 1.2), color=REWARD, lw=2.2, ms=16)
    ax.text(5.5, 0.82, r"보상 $r_t$ (목표면 1, 아니면 0)", ha="center", fontsize=11, color=INK)
    ax.text(5.5, 0.05, "obs, reward, terminated, truncated, info = env.step(a)", ha="center", fontsize=9.5,
            color=INK_2, family="DejaVu Sans Mono")
    ax.text(5.75, 4.75, r"한 바퀴가 한 걸음(스텝): $s_t \rightarrow a_t \rightarrow (r_t,\ s_{t+1}) \rightarrow a_{t+1}"
            r" \rightarrow \cdots$", ha="center", fontsize=11.5, color=INK)
    save(fig, "fig06_mdp_loop.png")


# ------------------------------------------------------------------ 그림 7
def episode_cells(policy_map, start=0, limit=100):
    s, cells, bumps = start, [start], []
    for _ in range(limit):
        a = policy_map[s]
        s2, r, done = nxt(s, a)
        if s2 == s:
            bumps.append((s, a))
            break
        cells.append(s2)
        s = s2
        if done:
            break
    return cells, bumps


def fig07_policies(rates):
    """결정론적 정책 둘(곧장 가는 정책, 늘 오른쪽)과 무작위 정책."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 6.6), gridspec_kw={"wspace": 0.08})
    for ax in axes:
        hide_axes(ax, (-0.1, 4.1), (-1.25, 4.1))
        draw_lake(ax, names=False, letters=False)
        for s, ch in enumerate(DESC):
            if ch in "HG":
                x, y = center(s)
                ax.text(x, y, ch, ha="center", va="center", fontsize=15, color="white", weight="bold")

    def policy_arrows(ax, pmap, cells):
        for s, a in pmap.items():
            x, y = center(s)
            dx, dy = VEC[a]
            on = s in cells[:-1] or (s == cells[-1] and DESC[s] not in "HG")
            arrow(ax, (x - 0.28 * dx, y - 0.28 * dy), (x + 0.3 * dx, y + 0.3 * dy),
                  color=AGENT if on else "#a99be8", lw=3.0 if on else 1.8, ms=21 if on else 15, zorder=4)

    ax = axes[0]
    cells, _ = episode_cells(STRAIGHT)
    policy_arrows(ax, STRAIGHT, cells)
    ax.set_title("(가) 결정론적 정책: '곧장 가는 정책'", pad=6)
    ax.text(2, -0.4, f"성공률 {rates['straight']:.0%}", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(2, -0.85, "칸마다 화살표 하나. 0번 칸에서 0→4→8→9→13→14→15", ha="center", fontsize=10, color=INK_2)

    ax = axes[1]
    right = {s: RIGHT for s, ch in enumerate(DESC) if ch not in "HG"}
    cells, bumps = episode_cells(right)
    policy_arrows(ax, right, cells)
    for s, a in bumps:
        wall_mark(ax, s, a, color=DANGER, lw=2.6, frac=(0.32, 0.44))
    x, y = center(3)
    ax.text(x - 0.05, y - 0.32, "벽", ha="center", va="center", fontsize=10, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc=DANGER_LIGHT, ec=DANGER, lw=1), zorder=6)
    ax.set_title("(나) 결정론적 정책: '늘 오른쪽'", pad=6)
    ax.text(2, -0.4, f"성공률 {rates['right']:.0%}", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(2, -0.85, "0→1→2→3에서 벽에 막혀 제자리. 100걸음째에 잘린다", ha="center", fontsize=10, color=INK_2)

    ax = axes[2]
    for s, ch in enumerate(DESC):
        if ch in "HG":
            continue
        x, y = center(s)
        for a in range(4):
            dx, dy = VEC[a]
            arrow(ax, (x + 0.08 * dx, y + 0.08 * dy), (x + 0.36 * dx, y + 0.36 * dy), color=AGENT, lw=1.5, ms=10)
        ax.text(x + 0.27, y + 0.27, "1/4", ha="center", va="center", fontsize=7.5, color=INK_2)
    ax.set_title("(다) 확률적 정책: 무작위 정책", pad=6)
    ax.text(2, -0.4, f"성공률 {rates['random']:.1%}  (10만 판)", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(2, -0.85, "모든 칸에서 네 방향을 1/4씩 고른다", ha="center", fontsize=10, color=INK_2)
    axes[1].text(2, -1.45, "세 정책 모두 같은 미끄럽지 않은 길에서 걷는다. 무작위인 것은 (다)의 선택뿐이고, 얼음은 늘 내디딘 대로 보낸다.",
                 ha="center", va="top", fontsize=10.5, color=INK_2)
    save(fig, "fig07_policies.png")


# ------------------------------------------------------------------ 그림 8
def first_stream_episodes(seed=0):
    """그림 10의 첫 번째 되풀이와 같은 난수 흐름: 처음 성공할 때까지 무작위로 걸은 판들."""
    env, rng = FrozenLake(slippery=False, seed=seed), np.random.default_rng(seed)
    eps = []
    while True:
        traj = run_episode(env, random_policy, rng)
        states = [s for s, _, _ in traj] + [env.s]
        eps.append([(s, a, r, s2) for (s, a, r), s2 in zip(traj, states[1:])])
        if traj[-1][2] == 1.0:
            return eps


def draw_path_counted(ax, steps):
    """같은 걸음은 한 번만 그리고 '×n'을 붙인다. 벽에 막힌 걸음은 ⊥ 표시와 횟수."""
    moves, bumps = Counter(), Counter()
    for s, a, r, s2 in steps:
        if s2 == s:
            bumps[(s, a)] += 1
        else:
            moves[(s, s2)] += 1
    for (s, s2), n in moves.items():
        (x1, y1), (x2, y2) = center(s), center(s2)
        both = (s2, s) in moves
        off = 0.1 if both else 0.0
        nx, ny = -(y2 - y1), (x2 - x1)
        sx, sy, ex, ey = x1 + off * nx, y1 + off * ny, x2 + off * nx, y2 + off * ny
        last = steps[-1]
        col = AGENT
        if (s, s2) == (last[0], last[3]):
            col = REWARD if last[2] == 1 else DANGER
        arrow(ax, (sx + 0.22 * (ex - sx), sy + 0.22 * (ey - sy)), (sx + 0.78 * (ex - sx), sy + 0.78 * (ey - sy)),
              color=col, lw=2.0, ms=13, zorder=4,
              path_effects=[pe.withStroke(linewidth=4.5, foreground="white")] if col == REWARD else None)
        if n > 1:                                      # 횟수는 화살표 몸통 한가운데(두 칸의 경계)에 얹는다
            mx, my = (sx + ex) / 2 - 0.04 * (ex - sx), (sy + ey) / 2 - 0.04 * (ey - sy)
            ax.text(mx, my, f"×{n}", ha="center", va="center", fontsize=8.5, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=col, lw=0.8))
    for (s, a), n in bumps.items():
        wall_mark(ax, s, a, color=INK_2, lw=1.8, frac=(0.18, 0.36))
        if n > 1:
            x, y = center(s)
            dx, dy = VEC[a]
            tx, ty = (x + 0.2, y + 0.26 * dy) if dx == 0 else (x + 0.24 * dx, y - 0.18)
            ax.text(tx, ty, f"×{n}", ha="center", va="center",
                    fontsize=8.5, color=INK, zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none",
                                                                 alpha=0.9))


def fig08_random_walks(eps):
    show = [0, 1, 2, 3, 4, len(eps) - 1]
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 8.7), gridspec_kw={"wspace": 0.06, "hspace": 0.12})
    for ax, i in zip(axes.flat, show):
        hide_axes(ax, (-0.1, 4.1), (-0.1, 4.1))
        draw_lake(ax, names=False, fs_letter=12)
        draw_path_counted(ax, eps[i])
        last = eps[i][-1]
        end = last[3]
        bori(ax, center(end), r=0.13, zorder=8)
        what = "목표! 처음 성공" if last[2] == 1 else f"{end}번 구멍"
        ax.set_title(f"{i + 1}번째 판: {len(eps[i])}걸음 · {what}", pad=5, fontsize=12,
                     color=INK, weight="bold" if last[2] == 1 else "normal")
    handles = [Line2D([0], [0], color=AGENT, lw=2, label="한 칸 옮긴 걸음(×n: 같은 걸음을 n번)"),
               Line2D([0], [0], color=DANGER, lw=2, label="구멍에 빠진 마지막 걸음"),
               Line2D([0], [0], color=REWARD, lw=2, label="목표에 닿은 마지막 걸음"),
               Line2D([0], [0], color=INK_2, lw=2, marker="|", markersize=12, label="벽에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.025, f"6~{len(eps) - 1}번째 판은 생략. 미끄럽지 않은 길, 무작위 정책, 씨앗 0", ha="center",
             fontsize=10, color=INK_2)
    save(fig, "fig08_random_walks.png")


# ------------------------------------------------------------------ 그림 9
def random_walk_stats(n=100000, seed=1):
    """success_rate(FrozenLake(slippery=False), random_policy, n, seed)와 같은 난수 흐름으로 판마다 끝과 길이를 센다."""
    env, rng = FrozenLake(slippery=False, seed=seed), np.random.default_rng(seed)
    ends, lens, win_lens = Counter(), [], []
    for _ in range(n):
        tr = run_episode(env, random_policy, rng)
        lens.append(len(tr))
        ends[env.s if env.cell(env.s) in "HG" else "잘림"] += 1
        if tr[-1][2] == 1.0:
            win_lens.append(len(tr))
    return ends, np.array(lens), np.array(win_lens)


def fig09_random_outcomes(ends, lens, win_lens):
    n = sum(ends.values())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"wspace": 0.18, "width_ratios": [1, 1.25]})
    ax = axes[0]
    hide_axes(ax, (-0.1, 4.1), (-0.75, 4.1))
    draw_lake(ax, names=False, letters=False, fs_number=9)
    for s, ch in enumerate(DESC):
        if ch not in "HG":
            continue
        x, y = center(s)
        ax.text(x, y + 0.17, ch, ha="center", va="center", fontsize=13, color="white", weight="bold")
        ax.text(x, y - 0.17, f"{ends[s] / n:.1%}", ha="center", va="center", fontsize=12.5, color="white",
                weight="bold")
    bori(ax, center(0), r=0.15)
    ax.set_title("(가) 10만 판이 끝난 곳", pad=6)
    ax.text(2.0, -0.4, f"잘린 판(100걸음): {ends.get('잘림', 0)}판", ha="center", fontsize=10.5, color=INK_2)

    ax = axes[1]
    bins = np.arange(0.5, win_lens.max() + 1.5, 1)
    h, _, patches = ax.hist(win_lens, bins=bins, color=REWARD, alpha=0.9, edgecolor="white", linewidth=0.6)
    six = int((win_lens == 6).sum())
    ax.set_xlabel("성공한 판의 길이(걸음 수)")
    ax.set_ylabel(f"판 수(성공한 {len(win_lens):,}판 가운데)")
    ax.spines[["top", "right"]].set_visible(False)
    top = h.max() * 1.3
    ax.set_ylim(0, top)
    ax.set_xlim(-13, win_lens.max() + 3)              # 왼쪽에 이름표 자리를 둔다
    ax.set_xticks(np.arange(0, win_lens.max() + 1, 10))
    ax.text(5.0, six, f"가장 짧은\n6걸음: {six}판", ha="right", va="center", fontsize=10.5, color=INK)
    m = win_lens.mean()
    ax.axvline(m, color=INK_2, ls=":", lw=1.8)
    ax.text(m + 1.3, top * 0.75, f"평균 {m:.1f}걸음", fontsize=10.5, color=INK_2)
    ax.set_title("(나) 성공한 판은 몇 걸음 걸렸나", pad=6)
    save(fig, "fig09_random_outcomes.png")


# ------------------------------------------------------------------ 그림 10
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


def fig10_first_success(counts):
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
    save(fig, "fig10_first_success.png")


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


def shortest_paths():
    """6걸음 만에 목표에 닿는 행동 열을 모두 찾는다(4^6 = 4,096가지를 다 걸어 본다)."""
    out = []
    for acts in itertools.product(range(4), repeat=6):
        steps = walk(acts)
        if len(steps) == 6 and steps[-1][2] == 1:
            out.append((acts, [0] + [st[3] for st in steps]))
    return out


def transition_tables_match():
    import gymnasium as gym
    P_gym = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False).unwrapped.P
    P_np = FrozenLake(slippery=False).P
    return all(P_gym[s][a] == P_np[s][a] for s in range(16) for a in range(4))


def print_numbers():
    kinds = transition_kinds()
    print("(칸, 행동) 짝:", {k: len(v) for k, v in kinds.items()})
    print("  벽:", [(s, ACTIONS[a]) for s, a, _ in kinds["wall"]])
    print("  구멍:", [(s, ACTIONS[a], s2) for s, a, s2 in kinds["hole"]])
    print("  목표:", [(s, ACTIONS[a]) for s, a, _ in kinds["goal"]])
    for name, acts in [("기준 한 판", REFERENCE_ACTIONS), ("구멍에 빠진 판", HOLE_ACTIONS), ("벽에 막힌 판", BUMPY_ACTIONS),
                       ("직접 계산해 보기 1", [RIGHT, RIGHT, DOWN, DOWN, DOWN, RIGHT]),
                       ("직접 계산해 보기 3", [UP, RIGHT, RIGHT, DOWN, DOWN, LEFT, UP])]:
        print(name, [(s, ACTIONS[a], r, s2, d) for s, a, r, s2, d in walk(acts)])
    sp = shortest_paths()
    print("6걸음 길:", len(sp), [p for _, p in sp])
    print("무작위 정책이 한 길을 그대로 걸을 확률 (1/4)^6 =", 0.25 ** 6, "/ 세 길 중 하나:", 3 * 0.25 ** 6)
    rnd = np.full((16, 4), 0.25)
    print("무작위 걷기 성공률(10만 판, seed=1):", success_rate(FrozenLake(slippery=False), random_policy, 100000, seed=1))
    p = exact_success(FrozenLake(slippery=False), rnd)
    print("무작위 걷기 정확한 값(100걸음):", p, "→ 1/p =", 1 / p, ", 10판 안에 한 번 이상:", 1 - (1 - p) ** 10)
    print("곧장 가는 정책:", success_rate(FrozenLake(slippery=False), straight_policy, 1000, seed=1),
          "/ 늘 오른쪽:", success_rate(FrozenLake(slippery=False), always_right, 1000, seed=1),
          "/ 늘 오른쪽 한 판 길이:", len(run_episode(FrozenLake(slippery=False), always_right, None)))
    ends, lens, win_lens = random_walk_stats()
    print("무작위 걷기 10만 판이 끝난 곳:", {k: f"{v} ({v / 1000:.1f}%)" for k, v in sorted(ends.items(), key=str)})
    print(f"  한 판 평균 {lens.mean():.2f}걸음(중앙값 {np.median(lens):.0f}, 최대 {lens.max()}), 성공한 판 평균 "
          f"{win_lens.mean():.2f}걸음, 6걸음 성공 {(win_lens == 6).sum()}판")
    counts = episodes_to_first_success()
    print(f"처음 성공까지(2,000번): 중앙값 {np.median(counts):.0f}, 평균 {counts.mean():.2f}, "
          f"10판 안 {np.mean(counts <= 10):.3f}, 200판 넘게 {np.mean(counts > 200):.3f}, 최대 {counts.max()}, "
          f"첫 번째 되풀이 {counts[0]}판")
    eps = first_stream_episodes()
    print("그림 8:", [(i + 1, len(e), e[-1][3]) for i, e in enumerate(eps[:5])], "... 처음 성공",
          len(eps), "번째 판", len(eps[-1]), "걸음")
    print("Gymnasium과 rlstudy의 전이 표(미끄럽지 않은 길)가 같은가:", transition_tables_match())


def main():
    if "--numbers" in sys.argv:
        print_numbers()
        return
    rates = {"straight": success_rate(FrozenLake(slippery=False), straight_policy, 1000, seed=1),
             "right": success_rate(FrozenLake(slippery=False), always_right, 1000, seed=1),
             "random": success_rate(FrozenLake(slippery=False), random_policy, 100000, seed=1)}
    fig01_snowy_lake()
    fig02_map_and_actions()
    fig03_transition_rule()
    fig04_reference_episode()
    fig05_other_episodes()
    fig06_mdp_loop()
    fig07_policies(rates)
    fig08_random_walks(first_stream_episodes())
    fig09_random_outcomes(*random_walk_stats())
    fig10_first_success(episodes_to_first_success())


if __name__ == "__main__":
    main()
