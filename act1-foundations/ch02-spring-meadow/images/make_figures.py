"""1.2 봄날의 초원길 README의 그림을 그리고, 본문의 숫자를 다시 계산하는 스크립트.

이야기의 계산(한 판 걷기, 할인된 점수, 점수표 고치기, 탐욕·ε-탐욕, ε 줄이기)은 모두 rlstudy.meadow로 합니다.
이 파일에 있는 것은 그림을 그리는 함수와, 숫자를 세는 짧은 도우미뿐입니다.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch02-spring-meadow/images/make_figures.py            # 그림 16장(1~2분)
    python act1-foundations/ch02-spring-meadow/images/make_figures.py --numbers  # 본문의 숫자(2분 남짓)

색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 초원길 칸은 출발 #efefef, 풀밭 #e6f4d7(풀잎 무늬), 구덩이 #5b4636,
주인(목표) #00b894입니다. 점수표 그림은 칸마다 네 방향 화살표와 그 옆의 점수를 적습니다. 칸에서 가장 큰 점수의
방향은 보라 굵게, 점수가 0인 방향은 흐리게 그립니다.
"""
import itertools
import sys
from collections import Counter, deque
from functools import lru_cache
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
from rlstudy.frozenlake import DOWN, LEFT, MAP_4x4, RIGHT, UP, value_iteration  # noqa: E402
from rlstudy.meadow import (ARROWS, GOAL, HOLES, Meadow, discounted_returns, epsilon_greedy_choice,  # noqa: E402
                            first_optimal, greedy_choice, greedy_path, learn, linear_epsilon, random_choice,
                            walk, write_scores)

INK, INK_2 = "#191919", "#666666"
NEUTRAL, NEUTRAL_FILL = "#666666", "#efefef"
AGENT, AGENT_LIGHT, AGENT_MID, AGENT_DARK = "#6a4ce2", "#e4ddfb", "#a99be8", "#3b2a8f"
REWARD, REWARD_LIGHT = "#00b894", "#d4f3ec"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
GRASS, GRASS_MARK = "#e6f4d7", "#b3d89b"
PIT, PIT_DARK = "#5b4636", "#3d2f25"
FENCE = "#b08d6a"
FAINT = "#c4c4c4"
CELL_FILL = {"S": NEUTRAL_FILL, "F": GRASS, "H": PIT, "G": REWARD}
CELL_NAME = {"S": "출발", "F": "풀밭", "H": "구덩이", "G": "주인"}
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)
DESC = "".join(MAP_4x4)
GAMMA = 0.9
# 지도를 다 보는 우리만 아는 가장 짧은 길(6걸음) 셋
SHORTEST = {"①": [0, 4, 8, 9, 13, 14, 15], "②": [0, 4, 8, 9, 10, 14, 15], "③": [0, 1, 2, 6, 10, 14, 15]}

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})


# ================================================================== 이야기의 계산(모두 rlstudy.meadow)
@lru_cache(None)
def story():
    """이야기의 무작위 판들(처음 성공할 때까지)과, 성공한 판으로 적은 점수표 셋."""
    rng, env = np.random.default_rng(520), Meadow(seed=520)
    episodes = []
    while True:
        traj, end = walk(env, random_choice, rng)
        episodes.append((traj, end))
        if end == "goal":
            break
    success = episodes[-1][0]
    q_last = write_scores(np.zeros((16, 4)), success, 1.0, last_step_only=True)   # 마지막 걸음만
    q_one = write_scores(np.zeros((16, 4)), success, 1.0)                          # 지나온 걸음 모두, 할인 없이
    q_nine = write_scores(np.zeros((16, 4)), success, GAMMA)                       # 지나온 걸음 모두, γ = 0.9
    return episodes, success, q_last, q_one, q_nine


@lru_cache(None)
def explore_story(seed=1013, eps=0.1):
    """γ = 0.9 점수표에서 시작해 ε-탐욕으로 이어서 배운다. 탐욕 길이 6걸음이 될 때까지 판마다 기록.
    learn(60, 0.9, 0.1, seed=1013, Q=Q9.copy())와 같은 난수 흐름이다(print_numbers에서 확인)."""
    q = story()[4].copy()
    rng, env = np.random.default_rng(seed), Meadow(seed=seed)
    log = []
    while True:
        before = q.copy()
        traj, end = walk(env, epsilon_greedy_choice(q, eps), rng)
        write_scores(q, traj, GAMMA)
        path = greedy_path(q)
        log.append((traj, end, before, q.copy(), path))
        if path is not None and len(path) - 1 == 6:
            return log


def episodes_to_optimal_from(q0, eps, seed, limit=5000):
    """learn(…, Q=q0.copy())의 first_optimal과 같은 값을, 최적이 되는 판에서 멈춰 빨리 센다."""
    q = q0.copy()
    rng, env = np.random.default_rng(seed), Meadow(seed=seed)
    for ep in range(1, limit + 1):
        traj, _ = walk(env, epsilon_greedy_choice(q, eps), rng)
        write_scores(q, traj, GAMMA)
        path = greedy_path(q)
        if path is not None and path[-1] == GOAL and len(path) - 1 == 6:
            return ep
    return None


SCHEDULES = {"줄이기": linear_epsilon(1.0, 0.05, 200), "0.1 고정": 0.1, "0.5 고정": 0.5, "무작위(ε = 1)": 1.0}


@lru_cache(None)
def schedule_runs(episodes=300, repeats=200):
    """ε 줄이기와 ε 고정을 처음부터 300판씩, 씨앗 0~199로 200번 되풀이한다."""
    return {name: [learn(episodes, GAMMA, e, seed=seed)[1] for seed in range(repeats)]
            for name, e in SCHEDULES.items()}


@lru_cache(None)
def final_story():
    """이야기의 대표 판: 처음부터 ε 줄이기로 300판(씨앗 10)."""
    return learn(300, GAMMA, SCHEDULES["줄이기"], seed=10)


@lru_cache(None)
def greedy_walks_no_discount(n=10000):
    """할인 없이(γ = 1) 적은 점수표로 탐욕적으로 걷기(동점은 무작위)를 n번."""
    q_one = story()[3]
    rng, env = np.random.default_rng(0), Meadow(seed=0)
    return [walk(env, greedy_choice(q_one), rng) for _ in range(n)]


def distances():
    """초월자의 계산: 칸마다 주인까지 가장 적은 걸음 수(구덩이는 빠진다). 주인 칸에서 거꾸로 넓혀 간다."""
    env = Meadow()
    dist = {GOAL: 0}
    todo = deque([GOAL])
    while todo:
        t = todo.popleft()
        for s in range(16):
            if DESC[s] in "HG" or s in dist:
                continue
            if any(env.P[s][a][0][1] == t for a in range(4)):
                dist[s] = dist[t] + 1
                todo.append(s)
    return dist


def shortest_paths():
    """6걸음 만에 주인에게 닿는 행동 열을 모두 찾는다(4^6 = 4,096가지를 다 걸어 본다)."""
    env, out = Meadow(), []
    for acts in itertools.product(range(4), repeat=6):
        s, path = 0, [0]
        for a in acts:
            _, s, r, done = env.P[s][a][0]
            path.append(s)
            if done:
                break
        if len(path) == 7 and s == GOAL:
            out.append(("".join(ARROWS[a] for a in acts), path))
    return out


def exact_success(probs, horizon=100):
    """정책 probs[s, a]로 horizon걸음 안에 주인에게 닿을 정확한 확률(출발 칸 기준)."""
    env = Meadow()
    v = np.zeros(16)
    for _ in range(horizon):
        v2 = np.zeros(16)
        for s in range(16):
            if DESC[s] in "HG":
                continue
            for a in range(4):
                v2[s] += probs[s, a] * sum(p * (r + (0.0 if d else v[s2])) for p, s2, r, d in env.P[s][a])
        v = v2
    return v[0]


@lru_cache(None)
def random_walk_stats(n=100000, seed=1):
    """무작위로 n판(success_rate(Meadow(), random_policy, n, seed)와 같은 난수 흐름): 성공한 판, 14번 칸에 닿은 판."""
    rng, env = np.random.default_rng(seed), Meadow(seed=seed)
    win = reach14 = 0
    for _ in range(n):
        traj, end = walk(env, random_choice, rng)
        win += end == "goal"
        reach14 += any(s2 == 14 for *_, s2 in traj)
    return win / n, reach14 / n


@lru_cache(None)
def episodes_to_first_success(repeats=2000, seed=0):
    """무작위로 걸어 처음 성공할 때까지 걸린 판 수를 repeats번 잰다."""
    rng, env = np.random.default_rng(seed), Meadow(seed=seed)
    counts = []
    for _ in range(repeats):
        n = 1
        while walk(env, random_choice, rng)[1] != "goal":
            n += 1
        counts.append(n)
    return np.array(counts)


# ================================================================== 그리기 도구
def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.35)


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


def hide_axes(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def grass_tufts(ax, x, y, size, seed, n=3, lw=1.0):
    """풀밭 칸의 풀잎 무늬: 가운데가 긴 풀잎 세 가닥(\\|/)의 풀포기 몇 개. 가운데, 왼쪽 위 번호 자리,
    아래쪽 이름 자리는 비운다."""
    rng = np.random.default_rng(300 + seed)
    pts = []
    while len(pts) < n:
        px, py = rng.uniform(0.1, 0.9), rng.uniform(0.06, 0.78)
        if (abs(px - 0.5) < 0.3 and abs(py - 0.5) < 0.3) or (px < 0.32 and py > 0.64) or \
                (abs(px - 0.5) < 0.28 and py < 0.3):
            continue
        if any(abs(px - qx) < 0.18 and abs(py - qy) < 0.18 for qx, qy in pts):
            continue
        pts.append((px, py))
    for px, py in pts:
        bx, by = x + px * size, y + py * size
        for dx, ang, ln in ((-0.022, -24, 0.055), (0.0, 0, 0.08), (0.022, 24, 0.055)):
            t = np.deg2rad(ang)
            sx = bx + dx * size
            ax.plot([sx, sx + ln * size * np.sin(t)], [by, by + ln * size * np.cos(t)], color=GRASS_MARK, lw=lw,
                    solid_capstyle="round", zorder=1.5)


def draw_meadow(ax, x0=0.0, y0=0.0, size=1.0, numbers=True, names=False, grass=True, fs_number=8.5, fs_name=9,
                goal="text", plain=False, fence=False, tuft_lw=1.0):
    """4×4 초원길. 칸 (r, c)는 그림에서 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다(0행이 맨 위).
    goal: 'text'면 주인 칸 가운데에 큰 '주인', 'treat'면 간식 그림과 오른쪽 위 구석의 작은 '주인', 'corner'면 구석의
    작은 '주인'만, None이면 비운다(주인을 따로 그리는 그림용). plain=True면 모든 칸을 같은 회색으로 그린다
    (보리의 눈: 칸 번호밖에 모른다)."""
    for s, ch in enumerate(DESC):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        fc = NEUTRAL_FILL if plain else CELL_FILL[ch]
        ax.add_patch(Rectangle((x, y), size, size, fc=fc, ec="white", lw=2.5 * min(size, 1) ** 0.5, zorder=1))
        if not plain:
            if ch == "F" and grass:
                grass_tufts(ax, x, y, size, s, lw=tuft_lw)
            if ch == "H":
                ax.add_patch(Ellipse((x + 0.5 * size, y + 0.47 * size), 0.64 * size, 0.42 * size, fc=PIT_DARK,
                                     ec="none", zorder=1.2))
            if ch == "G" and goal == "text":
                ax.text(x + 0.5 * size, y + 0.5 * size, "주인", ha="center", va="center", fontsize=fs_name + 1,
                        color="white", weight="bold", zorder=2)
            if ch == "G" and goal == "treat":
                treat(ax, x + 0.5 * size, y + 0.3 * size, 0.9 * size)
            if ch == "G" and goal in ("treat", "corner"):
                ax.text(x + 0.93 * size, y + 0.93 * size, "주인", ha="right", va="top", fontsize=fs_number,
                        color="white", weight="bold", zorder=2)
        if numbers:
            col = INK_2 if (plain or ch in "SF") else ("#e0d6cc" if ch == "H" else "white")
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=fs_number,
                    color=col, zorder=2)
        if names and not plain and ch != "G":
            col = "white" if ch == "H" else INK_2
            ax.text(x + 0.5 * size, y + 0.16 * size, CELL_NAME[ch], ha="center", va="center", fontsize=fs_name,
                    color=col, zorder=2)
    if fence:
        draw_fence(ax, x0, y0, 4 * size)
    else:
        ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6, zorder=3))


def draw_fence(ax, x0, y0, w):
    """가장자리 울타리: 갈색 테두리와 말뚝."""
    pad = 0.05
    ax.add_patch(Rectangle((x0 - pad, y0 - pad), w + 2 * pad, w + 2 * pad, fill=False, ec=FENCE, lw=3.0, zorder=3))
    for k in np.linspace(0, 1, 9):
        for px, py in ((x0 - pad + k * (w + 2 * pad), y0 - pad), (x0 - pad + k * (w + 2 * pad), y0 + w + pad),
                       (x0 - pad, y0 - pad + k * (w + 2 * pad)), (x0 + w + pad, y0 - pad + k * (w + 2 * pad))):
            ax.add_patch(Rectangle((px - 0.04, py - 0.04), 0.08, 0.08, fc=FENCE, ec="white", lw=0.6, zorder=3.1))


def bori(ax, xy, r=0.17, zorder=6, ghost=False):
    """보리(에이전트): 보라 강아지 얼굴. ghost=True면 걸음 전의 자리에 남긴 옅은 자국."""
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
    """간식(뼈다귀 모양, 청록). 흰 테두리를 둘러 청록 칸 위에서도 보이게 한다."""
    for fc, grow, z in (("white", 0.022, 6.0), (REWARD, 0.0, 6.1)):
        g = grow * s
        ax.add_patch(FancyBboxPatch((x - 0.12 * s - g, y - 0.03 * s - g), 0.24 * s + 2 * g, 0.06 * s + 2 * g,
                                    boxstyle=f"round,pad=0,rounding_size={0.03 * s + g}", fc=fc, ec="none",
                                    zorder=z))
        for dx in (-0.12, 0.12):
            for dy in (-0.035, 0.035):
                ax.add_patch(Circle((x + dx * s, y + dy * s), 0.04 * s + g, fc=fc, ec="none", zorder=z))


def wall_mark(ax, s, a, color=INK_2, lw=2.2, frac=(0.16, 0.40)):
    """칸 s에서 행동 a가 울타리에 막힘: 짧은 선 끝에 가로막대(⊥ 모양)."""
    x, y = center(s)
    dx, dy = VEC[a]
    ax.plot([x + frac[0] * dx, x + frac[1] * dx], [y + frac[0] * dy, y + frac[1] * dy],
            color=color, lw=lw, solid_capstyle="butt", zorder=4)
    bx, by = x + (frac[1] + 0.02) * dx, y + (frac[1] + 0.02) * dy
    ax.plot([bx - 0.11 * dy, bx + 0.11 * dy], [by - 0.11 * dx, by + 0.11 * dx], color=color, lw=lw + 0.6,
            solid_capstyle="butt", zorder=4)


def draw_path_counted(ax, steps, lw=2.0, ms=13, fs=8.5, wall_lw=1.8):
    """steps = [(s, a, r, s2)]. 같은 걸음은 한 번만 그리고 '×n'을 붙인다. 울타리에 막힌 걸음은 ⊥ 표시와 횟수.
    마지막 걸음은 주인에게 닿았으면 청록, 구덩이에 빠졌으면 주황."""
    moves, bumps = Counter(), Counter()
    for s, a, r, s2 in steps:
        if s2 == s:
            bumps[(s, a)] += 1
        else:
            moves[(s, s2)] += 1
    last = steps[-1]
    for (s, s2), n in moves.items():
        (x1, y1), (x2, y2) = center(s), center(s2)
        off = 0.1 if (s2, s) in moves else 0.0
        nx, ny = -(y2 - y1), (x2 - x1)
        sx, sy, ex, ey = x1 + off * nx, y1 + off * ny, x2 + off * nx, y2 + off * ny
        col = AGENT
        if (s, s2) == (last[0], last[3]):
            col = REWARD if last[2] == 1 else DANGER
        arrow(ax, (sx + 0.22 * (ex - sx), sy + 0.22 * (ey - sy)), (sx + 0.78 * (ex - sx), sy + 0.78 * (ey - sy)),
              color=col, lw=lw, ms=ms, zorder=4,
              path_effects=[pe.withStroke(linewidth=lw + 2.5, foreground="white")] if col == REWARD else None)
        if n > 1:
            mx, my = (sx + ex) / 2 - 0.04 * (ex - sx), (sy + ey) / 2 - 0.04 * (ey - sy)
            ax.text(mx, my, f"×{n}", ha="center", va="center", fontsize=fs, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=col, lw=0.8))
    for (s, a), n in bumps.items():
        wall_mark(ax, s, a, color=INK_2, lw=wall_lw, frac=(0.18, 0.36))
        if n > 1:
            x, y = center(s)
            dx, dy = VEC[a]
            tx, ty = (x + 0.2, y + 0.26 * dy) if dx == 0 else (x + 0.24 * dx, y - 0.18)
            ax.text(tx, ty, f"×{n}", ha="center", va="center", fontsize=fs, color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.9))


def draw_path_numbered(ax, steps, color=AGENT, fs=9, lw=2.4, ms=15):
    """steps = [(s, a, r, s2)]. 걸음마다 화살표와 걸음 번호 t. 마지막 걸음이 주인에게 닿았으면 청록."""
    for t, (s, a, r, s2) in enumerate(steps):
        (x1, y1), (x2, y2) = center(s), center(s2)
        col = REWARD if r == 1 else color
        arrow(ax, (x1 + 0.2 * (x2 - x1), y1 + 0.2 * (y2 - y1)), (x1 + 0.8 * (x2 - x1), y1 + 0.8 * (y2 - y1)),
              color=col, lw=lw, ms=ms, zorder=4,
              path_effects=[pe.withStroke(linewidth=lw + 2.5, foreground="white")] if r == 1 else None)
        nx, ny = -(y2 - y1), (x2 - x1)
        ax.text((x1 + x2) / 2 + 0.17 * nx, (y1 + y2) / 2 + 0.17 * ny, str(t), ha="center", va="center",
                fontsize=fs, color=INK, weight="bold", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec="none", alpha=0.95))


def fmt(v):
    """점수 글자: 0은 '0', 나머지는 소수 넷째 자리까지(끝의 0은 지운다)."""
    if v == 0:
        return "0"
    return f"{v:.4f}".rstrip("0").rstrip(".")


def draw_scores(ax, q, fs=8.3, mark_cells=()):
    """점수표: 칸마다 네 방향 화살표와 그 옆의 점수. 칸에서 가장 큰 점수(0보다 큰)의 방향은 보라 굵게,
    0인 방향은 흐리게, 나머지는 회색. ←·→의 점수는 화살표 위에, ↑·↓의 점수는 화살촉 너머에 쓴다.
    mark_cells의 칸에는 보라 점선 테두리를 두른다."""
    for s, ch in enumerate(DESC):
        if ch in "HG":
            continue
        x, y = center(s)
        best = q[s].max()
        for a in range(4):
            v = q[s, a]
            if v == 0:
                col, lw, ms, weight, tcol = FAINT, 1.0, 8, "normal", FAINT
            elif v == best:
                col, lw, ms, weight, tcol = AGENT, 2.4, 11, "bold", AGENT
            else:
                col, lw, ms, weight, tcol = INK_2, 1.3, 9, "normal", INK_2
            dx, dy = VEC[a]
            if dx:
                arrow(ax, (x + 0.05 * dx, y - 0.02), (x + 0.4 * dx, y - 0.02), color=col, lw=lw, ms=ms, zorder=4)
                ax.text(x + 0.25 * dx, y + 0.1, fmt(v), ha="center", va="center", fontsize=fs, color=tcol,
                        weight=weight, zorder=5)
            else:
                arrow(ax, (x, y + 0.05 * dy - 0.02), (x, y + 0.25 * dy - 0.02), color=col, lw=lw, ms=ms, zorder=4)
                ax.text(x, y + 0.35 * dy - 0.02, fmt(v), ha="center", va="center", fontsize=fs, color=tcol,
                        weight=weight, zorder=5)
        ax.add_patch(Circle((x, y - 0.02), 0.028, fc=INK_2 if best > 0 else FAINT, ec="none", zorder=4))
    for s in mark_cells:
        r, c = divmod(s, 4)
        ax.add_patch(Rectangle((c + 0.04, 3 - r + 0.04), 0.92, 0.92, fill=False, ec=AGENT, lw=1.6, ls=(0, (4, 2)),
                               zorder=4.5))


def score_map(ax, q, title, mark_cells=(), fs=8.3, ylim=(-0.05, 4.05)):
    hide_axes(ax, (-0.05, 4.05), ylim)
    draw_meadow(ax, grass=False, fs_number=8)
    draw_scores(ax, q, fs=fs, mark_cells=mark_cells)
    ax.set_title(title, pad=8)


def steps_of(path):
    """칸 번호 길 → [(s, a, r, s2)]."""
    env, out = Meadow(), []
    for s, s2 in zip(path, path[1:]):
        a = next(a for a in range(4) if env.P[s][a][0][1] == s2)
        out.append((s, a, float(s2 == GOAL), s2))
    return out


def arrows_str(traj):
    return " ".join(f"{s}{ARROWS[a]}" for s, a, _, _ in traj)


# ================================================================== 그림 1: 비유 그림
def fig01_spring_meadow():
    fig, ax = plt.subplots(figsize=(11.4, 6.9))
    hide_axes(ax, (-1.8, 10.0), (-2.75, 5.05))
    draw_meadow(ax, names=True, goal=None, fence=True)
    bori(ax, (0.5, 3.55), r=0.15)
    hx, hy = -1.2, 3.25                                     # 보리네 집
    ax.add_patch(Rectangle((hx - 0.32, hy - 0.3), 0.64, 0.5, fc=NEUTRAL_FILL, ec=INK_2, lw=1.2))
    ax.add_patch(plt.Polygon([(hx - 0.42, hy + 0.2), (hx + 0.42, hy + 0.2), (hx, hy + 0.55)], fc=INK_2, ec=INK_2))
    ax.add_patch(Rectangle((hx - 0.08, hy - 0.3), 0.16, 0.26, fc="white", ec=INK_2, lw=1))
    ax.text(hx, hy - 0.52, "보리네 집", ha="center", va="center", fontsize=10, color=INK)
    owner(ax, 3.6, 0.45, s=0.62)                           # 주인(15번 칸)

    def note(y, text, ec=INK_2, target=None):
        ax.text(5.35, y, text, ha="left", va="center", fontsize=10.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=ec, lw=1.0))
        if target is not None:
            arrow(ax, (5.3, y), target, color=ec, lw=1.1, ms=10)

    note(4.45, "출발(0번 칸): 판마다 여기서 시작한다", target=(1.0, 4.05))
    note(3.5, "풀밭: 미끄럽지 않다. 내디딘 방향으로 정확히 한 칸", ec=GRASS_MARK, target=(4.12, 3.5))
    note(2.5, "구덩이(5·7·11·12번): 빠지면 그 판이 끝난다", ec=PIT, target=(4.12, 2.5))
    ax.text(5.35, 1.62, "보리(보라): 지금 몇 번 칸에 있는지만 안다", ha="left", va="center", fontsize=10.5,
            color=INK)
    bori(ax, (5.15, 1.62), r=0.11)
    note(0.5, "주인(15번 칸): 간식을 들고 기다린다. 닿으면 보상 1", ec=REWARD, target=(4.12, 0.5))
    ax.text(2.0, -0.32, "울타리(가장자리)", ha="center", va="center", fontsize=9.5, color=FENCE)
    ax.text(4.1, -1.25, "보리는 왼쪽·아래·오른쪽·위 가운데 한 방향으로 발을 내디딘다. 가장자리는 울타리라서 그쪽으로 "
            "내디디면 제자리에 머문다.", ha="center", fontsize=10.5, color=INK)
    ax.text(4.1, -1.7, "구덩이에 빠지면 주인이 꺼내 주고, 보리는 출발 칸에서 새 판을 시작한다. 한 판은 100걸음까지.",
            ha="center", fontsize=10.5, color=INK)
    ax.text(4.1, -2.2, "칸 왼쪽 위의 작은 숫자가 칸 번호(0~15)다", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig01_spring_meadow.png")


# ================================================================== 그림 2: 문제 정하기
def fig02_problem():
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 6.0), gridspec_kw={"wspace": 0.12, "width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    hide_axes(ax, (-0.95, 4.15), (-1.25, 4.6))
    draw_meadow(ax, numbers=False, grass=False, goal=None)
    for s, ch in enumerate(DESC):
        x, y = center(s)
        col = "white" if ch in "HG" else INK
        ax.text(x, y + 0.06, str(s), ha="center", va="center", fontsize=20, color=col, weight="bold", zorder=2)
        ax.text(x, y - 0.3, CELL_NAME[ch], ha="center", va="center", fontsize=9, color=col, zorder=2)
    for i in range(4):
        ax.text(-0.12, 3.5 - i, f"{i}행", ha="right", va="center", fontsize=10.5, color=INK_2)
        ax.text(i + 0.5, 4.12, f"{i}열", ha="center", va="bottom", fontsize=10.5, color=INK_2)
    ax.text(2.0, -0.42, "상태 = 지금 서 있는 칸의 번호(0~15)", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(2.0, -0.9, "칸 번호 = 행 × 4 + 열 (예: 2행 1열은 9)", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(가) 상태: 칸 번호", pad=24)

    ax = axes[1]
    hide_axes(ax, (-0.25, 3.25), (-1.25, 4.6))
    for c, r in [(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)]:
        ax.add_patch(Rectangle((c, 0.3 + 2 - r), 1, 1, fc=GRASS, ec="white", lw=2.5))
    cx, cy = 1.5, 1.8
    bori(ax, (cx, cy), r=0.2)
    labels = {LEFT: "← 왼쪽", DOWN: "↓ 아래", RIGHT: "→ 오른쪽", UP: "↑ 위"}
    for a in (LEFT, DOWN, RIGHT, UP):
        dx, dy = VEC[a]
        arrow(ax, (cx + 0.27 * dx, cy + 0.27 * dy), (cx + 0.95 * dx, cy + 0.95 * dy), color=AGENT, lw=2.6, ms=18)
        tx, ty = cx + 1.25 * dx, cy + 1.25 * dy
        if a in (LEFT, RIGHT):
            tx, ty = cx + 1.0 * dx, cy - 0.32
        ax.text(tx, ty, labels[a], ha="center", va="center", fontsize=11.5, color=INK, weight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AGENT, lw=1))
    ax.text(1.5, -0.42, "행동 = 네 방향 가운데 하나", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(1.5, -0.9, "미끄럽지 않다: 내디딘 방향으로 정확히 한 칸", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(나) 행동: 네 방향", pad=24)

    ax = axes[2]
    hide_axes(ax, (-0.55, 3.55), (-1.25, 4.6))
    for s in (0, 1, 4, 5):                                 # 초원의 왼쪽 위 2×2와 울타리
        r, c = divmod(s, 4)
        x, y = c * 1.25, 3.3 - (r + 1) * 1.25
        ax.add_patch(Rectangle((x, y), 1.25, 1.25, fc=CELL_FILL[DESC[s]], ec="white", lw=2.5))
        ax.text(x + 0.08, y + 1.17, str(s), ha="left", va="top", fontsize=9,
                color="#e0d6cc" if DESC[s] == "H" else INK_2)
    ax.add_patch(Ellipse((1.875, 1.35), 0.8, 0.52, fc=PIT_DARK, ec="none"))
    ax.plot([-0.06, -0.06, 2.5], [0.8, 3.36, 3.36], color=FENCE, lw=4, solid_capstyle="butt")
    ax.text(-0.2, 2.0, "울타리", ha="right", va="center", fontsize=10, color=FENCE, rotation=90)
    bx, by = 0.625, 3.3 - 0.625
    bori(ax, (bx, by), r=0.17)
    ax.plot([bx - 0.25, bx - 0.5], [by, by], color=INK_2, lw=2.2)          # ←: 울타리에 막혀 제자리
    ax.plot([bx - 0.52, bx - 0.52], [by - 0.13, by + 0.13], color=INK_2, lw=2.8)
    ax.text(bx, by - 0.45, "← 제자리", ha="center", va="center", fontsize=9.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=INK_2, lw=0.8))
    arrow(ax, (bx + 0.25, by), (bx + 1.0, by), color=AGENT, lw=2.4, ms=15)  # →: 1번 칸으로 한 칸
    ax.text(1.95, 3.05, "→ 1번 칸", ha="center", va="center", fontsize=9.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=AGENT, lw=0.8))
    arrow(ax, (1.875, 2.4), (1.875, 1.62), color=DANGER, lw=2.4, ms=15)   # 1번 칸에서 ↓: 구덩이
    ax.text(2.62, 1.5, "↓ 5번 구덩이:\n판이 끝남", ha="left", va="center", fontsize=9.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.2", fc=DANGER_LIGHT, ec=DANGER, lw=0.8))
    ax.text(1.5, -0.42, "보상 = 주인에게 닿는 걸음에서만 1", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(1.5, -0.9, "그 밖의 걸음은 모두 0. 구덩이나 주인에게 닿으면 판이 끝난다", ha="center", fontsize=10.5,
            color=INK_2)
    ax.set_title("(다) 울타리, 구덩이, 보상", pad=24)
    save(fig, "fig02_problem.png")


# ================================================================== 그림 3: 초월자의 눈
def fig03_shortest_paths():
    dist = distances()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.4), gridspec_kw={"wspace": 0.08})
    ax = axes[0]
    hide_axes(ax, (-0.05, 4.05), (-0.95, 4.1))
    draw_meadow(ax, grass=False, goal=None)
    for s, ch in enumerate(DESC):
        x, y = center(s)
        if ch == "H":
            continue
        ax.text(x, y + 0.02, str(dist[s]), ha="center", va="center", fontsize=22, weight="bold",
                color="white" if ch == "G" else INK, zorder=2)
        ax.text(x, y - 0.32, "주인" if ch == "G" else "걸음", ha="center", va="center", fontsize=9,
                color="white" if ch == "G" else INK_2, zorder=2)
    ax.text(2.0, -0.45, "출발 칸에서 주인까지 적어도 6걸음", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(2.0, -0.82, "칸 안의 숫자 = 그 칸에서 주인까지 가장 적은 걸음 수", ha="center", fontsize=10, color=INK_2)
    ax.set_title("(가) 지도를 다 보는 우리의 계산", pad=8)

    ax = axes[1]
    hide_axes(ax, (-0.05, 4.05), (-0.95, 4.1))
    draw_meadow(ax, goal="treat")
    styles = {"①": (AGENT, "-", -0.13), "②": (AGENT_DARK, (0, (4, 2)), 0.0), "③": (AGENT_MID, "-", 0.13)}
    for name, path in SHORTEST.items():
        col, ls, off = styles[name]
        pts = [center(s) for s in path]
        xs = [p[0] + off for p in pts[:-1]] + [pts[-1][0] - 0.22]
        ys = [p[1] - off for p in pts[:-1]] + [pts[-1][1] - off]
        ax.plot(xs, ys, color=col, lw=3.2, ls=ls, solid_capstyle="round", zorder=4,
                path_effects=[pe.withStroke(linewidth=5.4, foreground="white")])
        arrow(ax, (xs[-1] - 0.05, ys[-1]), (xs[-1] + 0.02, ys[-1]), color=col, lw=0, ms=18, zorder=5)
    bori(ax, center(0), r=0.15, zorder=7)
    for name, (x, y) in {"①": (0.25, 2.5), "②": (0.78, 2.12), "③": (1.5, 3.82)}.items():
        ax.text(x, y, name, fontsize=14, color=styles[name][0], weight="bold", ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="circle,pad=0.05", fc="white", ec="none"))
    ax.text(2.0, -0.45, "① ↓↓→↓→→    ② ↓↓→→↓→    ③ →→↓↓↓→", ha="center", fontsize=12, color=INK,
            weight="bold")
    ax.text(2.0, -0.82, "6걸음 길은 이 셋뿐이다. 셋 모두 14번 칸에서 → 로 주인에게 닿는다", ha="center",
            fontsize=10, color=INK_2)
    ax.set_title("(나) 가장 짧은 길(6걸음) 세 개", pad=8)
    save(fig, "fig03_shortest_paths.png")


# ================================================================== 그림 4: 보리의 눈
def fig04_bori_view():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.6), gridspec_kw={"wspace": 0.1})
    ax = axes[0]
    hide_axes(ax, (-0.05, 4.05), (-1.1, 4.1))
    draw_meadow(ax, goal=None, names=True)
    owner(ax, 3.62, 0.42, s=0.62)
    bori(ax, center(0), r=0.15)
    ax.text(2.0, -0.45, "구덩이가 어디인지, 주인이 어디 있는지 다 보인다", ha="center", fontsize=11.5, color=INK,
            weight="bold")
    ax.text(2.0, -0.85, "그래서 6걸음 길을 바로 찾는다(초월자의 눈)", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(가) 우리가 보는 초원", pad=8)

    ax = axes[1]
    hide_axes(ax, (-0.05, 4.05), (-1.1, 4.1))
    draw_meadow(ax, plain=True, fs_number=10)
    for s in range(1, 16):
        x, y = center(s)
        ax.text(x, y - 0.05, "?", ha="center", va="center", fontsize=20, color="#b5b5b5", zorder=2)
    x, y = center(0)
    bori(ax, (x, y - 0.02), r=0.15)
    for a in range(4):
        dx, dy = VEC[a]
        arrow(ax, (x + 0.2 * dx, y + 0.2 * dy - 0.02), (x + 0.42 * dx, y + 0.42 * dy - 0.02), color=AGENT, lw=1.8,
              ms=11, zorder=7)
    ax.text(2.55, 2.95, "\"지금 0번 칸.\n어느 쪽으로 갈까?\"", ha="center", va="center", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=AGENT, lw=1.2), zorder=8)
    ax.text(2.0, -0.45, "보리가 받는 것은 칸 번호 하나와, 판이 끝날 때의 보상뿐", ha="center", fontsize=11.5,
            color=INK, weight="bold")
    ax.text(2.0, -0.85, "구덩이도 주인도 빠지거나 닿아 봐야 안다", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("(나) 보리가 아는 것", pad=8)
    save(fig, "fig04_bori_view.png")


# ================================================================== 그림 5: 무작위로 30판
def fig05_random_30():
    episodes = story()[0]
    fig, axes = plt.subplots(5, 6, figsize=(13.6, 12.6), gridspec_kw={"wspace": 0.06, "hspace": 0.2})
    for i, (ax, (traj, end)) in enumerate(zip(axes.flat, episodes)):
        hide_axes(ax, (-0.08, 4.08), (-0.08, 4.08))
        draw_meadow(ax, numbers=False, grass=False, goal="corner", fs_number=7)
        draw_path_counted(ax, traj, lw=1.6, ms=9, fs=6.5, wall_lw=1.4)
        last = traj[-1][3]
        bori(ax, center(last), r=0.17, zorder=8)
        if end == "goal":
            ax.set_title(f"{i + 1}번째 · {len(traj)}걸음 · 주인!", fontsize=10.5, color=INK, weight="bold", pad=4,
                         bbox=dict(boxstyle="round,pad=0.25", fc=REWARD_LIGHT, ec=REWARD))
        else:
            ax.set_title(f"{i + 1}번째 · {len(traj)}걸음 · {last}번", fontsize=10, color=INK_2, pad=4)
    holes = Counter(t[-1][3] for t, e in episodes[:-1])
    handles = [Line2D([0], [0], color=AGENT, lw=2, label="한 칸 옮긴 걸음(×n: 같은 걸음을 n번)"),
               Line2D([0], [0], color=DANGER, lw=2, label="구덩이에 빠진 마지막 걸음"),
               Line2D([0], [0], color=REWARD, lw=2, label="주인에게 닿은 마지막 걸음"),
               Line2D([0], [0], color=INK_2, lw=2, marker="|", markersize=12, label="울타리에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.045))
    txt = ", ".join(f"{h}번 {n}판" for h, n in sorted(holes.items(), key=lambda kv: -kv[1]))
    fig.text(0.5, 0.025, f"{len(episodes) - 1}판은 구덩이에서 끝났다({txt}). {len(episodes)}번째 판에 처음 주인에게 "
             f"닿았다. 제목의 '…번'은 빠진 구덩이.", ha="center", fontsize=10.5, color=INK)
    save(fig, "fig05_random_30.png")


# ================================================================== 그림 6: 성공한 한 판, 12컷
def fig06_success_12():
    traj = story()[1]
    fig, axes = plt.subplots(3, 4, figsize=(14.2, 11.8), gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    seen = {0}
    for t, (ax, (s, a, r, s2)) in enumerate(zip(axes.flat, traj)):
        hide_axes(ax, (-0.1, 4.1), (-0.72, 4.1))
        draw_meadow(ax, goal="corner", fs_number=8)
        path = [st[0] for st in traj[:t]] + [s]
        if len(path) > 1:
            xs, ys = zip(*[center(p) for p in path])
            ax.plot(xs, ys, color=AGENT, lw=2.2, alpha=0.3, zorder=3, solid_capstyle="round")
        if s2 == s:
            bori(ax, center(s), r=0.17, zorder=7)
            wall_mark(ax, s, a, color=DANGER, lw=2.6, frac=(0.24, 0.44))
            what = "울타리에 막혀 제자리"
        else:
            bori(ax, center(s), r=0.15, ghost=True, zorder=4)
            (x1, y1), (x2, y2) = center(s), center(s2)
            arrow(ax, (x1 + 0.2 * (x2 - x1), y1 + 0.2 * (y2 - y1)), (x1 + 0.72 * (x2 - x1), y1 + 0.72 * (y2 - y1)),
                  color=REWARD if r == 1 else AGENT, lw=2.8, ms=18, zorder=5)
            bori(ax, (x2, y2 + (0.08 if s2 == GOAL else 0.0)), r=0.16, zorder=7)
            what = f"왔던 {s2}번 칸으로 되돌아감" if s2 in seen else f"{s2}번 칸으로 한 칸"
        if s2 == GOAL:
            x2, y2 = center(GOAL)
            treat(ax, x2 - 0.22, y2 - 0.32, 1.0)
            ax.text(2.0, -0.4, "보상 1  ·  주인에게 닿아 판이 끝남", ha="center", fontsize=11.5, color=INK,
                    weight="bold", bbox=dict(boxstyle="round,pad=0.3", fc=REWARD_LIGHT, ec=REWARD))
        else:
            ax.text(2.0, -0.4, f"보상 0  ·  {what}", ha="center", fontsize=11, color=INK)
        seen.add(s2)
        ax.set_title(f"t = {t}:  {s}번 칸에서 {ARROWS[a]}", pad=5, fontsize=12.5)
    fig.text(0.5, 0.075, "점선 동그라미는 걸음 전의 자리, 보라 강아지는 걸음 뒤의 자리, 옅은 선은 지나온 길이다. "
             "주황 ⊥는 울타리에 막힌 걸음.", ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig06_success_12.png")


# ================================================================== 그림 7: 점수표 — 마지막 걸음만
def fig07_scores_last():
    q_last = story()[2]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.8), gridspec_kw={"wspace": 0.05, "width_ratios": [1, 0.95]})
    score_map(axes[0], q_last, "(가) 마지막 걸음만 적은 점수표", mark_cells=(14,))
    ax = axes[1]
    hide_axes(ax, (-0.3, 4.3), (-0.05, 4.05))
    ax.set_title("(나) 점수표 읽는 법(14번 칸을 크게)", pad=8)
    ax.add_patch(Rectangle((0.2, 1.0), 2.4, 2.4, fc="white", ec=INK_2, lw=1.4))
    ax.text(0.3, 3.32, "14", ha="left", va="top", fontsize=12, color=INK_2)
    cx, cy = 1.4, 2.2
    ax.add_patch(Circle((cx, cy), 0.06, fc=INK_2, ec="none"))
    for a in range(4):
        v = q_last[14, a]
        col, lw, w = (AGENT, 3.2, "bold") if v > 0 else (FAINT, 1.4, "normal")
        dx, dy = VEC[a]
        arrow(ax, (cx + 0.12 * dx, cy + 0.12 * dy), (cx + 0.5 * dx, cy + 0.5 * dy), color=col, lw=lw, ms=18)
        tx, ty = (cx + 0.56 * dx, cy) if dx else (cx, cy + 0.72 * dy)
        ax.text(tx, ty, fmt(v), ha="left" if dx > 0 else ("right" if dx < 0 else "center"), va="center",
                fontsize=14, color=col, weight=w)
    ax.text(2.8, 2.6, "보라 굵게: 이 칸에서\n점수가 가장 큰 방향", ha="left", va="center", fontsize=10.5, color=AGENT)
    ax.text(2.8, 1.6, "흐린 0: 아직 아무것도\n적히지 않은 방향", ha="left", va="center", fontsize=10.5, color=INK_2)
    ax.text(0.2, 0.62, "화살표 옆 숫자 = 이 칸에서 이 방향으로 가면 앞으로 받을 점수", ha="left", fontsize=10.5,
            color=INK)
    ax.text(0.2, 0.22, "칸 하나에 점수 네 개. 보상은 그대로 두고, 점수만 적는다", ha="left", fontsize=10.5,
            color=INK_2)
    save(fig, "fig07_scores_last.png")


# ================================================================== 그림 8: 지나온 걸음 모두(γ = 1)와 탐욕 정책
def fig08_scores_all():
    q_one = story()[3]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 7.0), gridspec_kw={"wspace": 0.06})
    visited = sorted({s for s, *_ in story()[1]})
    score_map(axes[0], q_one, "(가) 지나온 걸음 모두에 점수 1(할인 없이)", mark_cells=visited, ylim=(-0.75, 4.05))
    axes[0].text(2.0, -0.38, "보라 점선 테두리 = 성공한 판에서 지나온 칸", ha="center", fontsize=10, color=INK_2)
    ax = axes[1]
    hide_axes(ax, (-0.05, 4.05), (-0.75, 4.05))
    draw_meadow(ax, goal="text")
    for s, ch in enumerate(DESC):
        if ch in "HG":
            continue
        x, y = center(s)
        best = np.flatnonzero(q_one[s] == q_one[s].max())
        if q_one[s].max() == 0:
            ax.text(x, y, "?", ha="center", va="center", fontsize=17, color=FAINT, zorder=4)
            continue
        for a in best:
            dx, dy = VEC[a]
            arrow(ax, (x - 0.05 * dx, y - 0.05 * dy), (x + 0.36 * dx, y + 0.36 * dy), color=AGENT, lw=3.0, ms=19,
                  zorder=5)
        if len(best) > 1:
            ax.text(x + (0.25 if best.tolist() == [0, 3] else 0.0), y - 0.3, "동점", ha="center", va="center",
                    fontsize=9, color=INK, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=DANGER,
                                                              lw=0.9))
    ax.set_title("(나) 칸마다 점수 1등 방향(탐욕 정책)", pad=8)
    ax.text(2.0, -0.38, "동점이면 그 가운데 아무거나(동전 던지기). ?는 점수가 모두 0인 칸: 아무 방향이나", ha="center",
            fontsize=10, color=INK_2)
    save(fig, "fig08_scores_all.png")


# ================================================================== 그림 9: 할인 없이 걸으면 헤맨다
def fig09_wandering():
    walks = greedy_walks_no_discount()
    lens = np.array([len(t) for t, _ in walks])
    fig = plt.figure(figsize=(15.4, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.22)
    for k, i in enumerate((0, 1)):
        ax = fig.add_subplot(gs[0, k])
        hide_axes(ax, (-0.05, 4.05), (-0.6, 4.05))
        draw_meadow(ax, grass=False, goal="treat")
        traj = walks[i][0]
        draw_path_counted(ax, traj, lw=2.0, ms=13, fs=8.5)
        bori(ax, center(GOAL), r=0.14, zorder=8)
        ax.set_title(f"({'가나'[k]}) {i + 1}번째로 걸은 판: {len(traj)}걸음", pad=6)
    ax = fig.add_subplot(gs[0, 2])
    vals, cnts = np.unique(lens, return_counts=True)
    ax.bar(vals, cnts / len(lens) * 100, width=0.8, color=[REWARD if v == 8 else AGENT for v in vals], alpha=0.9)
    top = (cnts / len(lens) * 100).max() * 1.32
    ax.set_ylim(0, top)
    ax.axvline(lens.mean(), ymax=0.84, color=INK, ls="--", lw=1.4)
    ax.text(lens.mean() + 0.4, top * 0.7, f"평균 {lens.mean():.1f}걸음\n(중앙값 {np.median(lens):.0f})", fontsize=10.5,
            color=INK)
    p8 = np.mean(lens == 8) * 100
    ax.annotate(f"가장 짧아도 8걸음({p8:.1f}%)", xy=(8, p8 + 0.2), xytext=(5.6, top * 0.92), fontsize=10.5,
                color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0, relpos=(0.12, 0.0)))
    ax.text(6.0, top * 0.05, "6걸음은\n한 번도\n없다", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xlim(4.6, 30.5)
    ax.set_xticks([6, 8, 10, 15, 20, 25, 30])
    ax.set_xlabel("주인에게 닿기까지 걸음 수")
    ax.set_ylabel(f"비율(%, {len(lens):,}번 걸은 가운데)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"(다) {len(lens):,}번 걸어 보면: 언제나 닿지만 헤맨다", pad=6)
    handles = [Line2D([0], [0], color=AGENT, lw=2, label="한 칸 옮긴 걸음(×n: 같은 걸음을 n번)"),
               Line2D([0], [0], color=INK_2, lw=2, marker="|", markersize=12, label="울타리에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.34, -0.03))
    save(fig, "fig09_wandering.png")


# ================================================================== 그림 10: 같은 판을 두 번 정산
def fig10_settlement():
    traj = story()[1]
    g1 = discounted_returns(traj, 1.0)
    g9 = discounted_returns(traj, GAMMA)
    # 같은 칸에서 더 큰 점수를 받은 다른 걸음이 있는 걸음(점수표에 남지 못한다): 0←, 1↑, 6↓(t=5), 10↑
    beaten = [t for t, (s, *_r) in enumerate(traj) if any(s2 == s and g9[u] > g9[t] for u, (s2, *_q) in enumerate(traj))]
    labels = [f"t={t}\n{s}{ARROWS[a]}" for t, (s, a, _, _) in enumerate(traj)]
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 8.8), gridspec_kw={"hspace": 0.62})
    x = np.arange(len(traj))
    for k, (ax, g, title) in enumerate(((axes[0], g1, "(가) 할인 없이: 지나온 걸음이 모두 1점"),
                                        (axes[1], g9, "(나) 할인율 0.9: 주인에게서 한 걸음 멀어질 때마다 0.9배"))):
        hatched = beaten if k == 1 else []
        bars = ax.bar(x, g, width=0.66, color=[AGENT_MID if t in hatched else AGENT for t in x], edgecolor="white")
        for t in hatched:
            bars[t].set_hatch("///")
        for t, v in enumerate(g):
            ax.text(t, v + 0.03, fmt(round(v, 4)), ha="center", va="bottom", fontsize=9.5,
                    color=INK_2 if t in hatched else INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        for t in beaten:
            ax.get_xticklabels()[t].set_color(DANGER)
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("그 걸음의 점수")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, pad=8, loc="left")
    axes[0].text(11.6, 1.14, "주황 이름 = 헤맨 걸음(울타리 밀기, 왔다 갔다). 할인이 없으면 이 걸음들도 똑같이 1점",
                 ha="right", fontsize=10.5, color=INK)
    fig.text(0.5, 0.015, "같은 칸에서 견주면 나중 걸음이 크다:  0번 칸 ← 0.3138 < → 0.3487  ·  1번 칸 ↑ 0.3874 < → 0.4305  ·  "
             "6번 칸 ↓ 0.5314 < ↓ 0.6561  ·  10번 칸 ↑ 0.5905 < ← 0.729", ha="center", fontsize=10, color=INK)
    fig.text(0.5, -0.02, "빗금 막대 = 같은 칸을 나중에 다시 지나며 더 큰 점수를 받은 걸음. 점수표에는 큰 쪽이 남거나(가장 좋은 "
             "기록), 큰 쪽이 점수 1등이 된다", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig10_settlement.png")


# ================================================================== 그림 11: 할인율 0.9 점수표와 8걸음 길
def fig11_scores_discounted():
    q_nine = story()[4]
    path = greedy_path(q_nine)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 7.0), gridspec_kw={"wspace": 0.06})
    score_map(axes[0], q_nine, "(가) 할인율 0.9로 다시 적은 점수표", mark_cells=path[:-1], ylim=(-0.75, 4.05))
    axes[0].text(2.0, -0.38, "보라 점선 테두리 = 점수 1등을 따라 지나는 칸", ha="center", fontsize=10, color=INK_2)
    ax = axes[1]
    hide_axes(ax, (-0.05, 4.05), (-0.75, 4.05))
    draw_meadow(ax, goal="treat")
    x10, y10 = center(10)
    x14, y14 = center(14)
    arrow(ax, (x10 + 0.2, y10 - 0.12), (x14 + 0.2, y14 + 0.25), color=REWARD, lw=2.4, ms=14, ls="--", zorder=3.5)
    ax.text(3.5, 1.5, "우리만 아는\n지름길:\n10번에서 ↓", ha="center", va="center", fontsize=9.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=REWARD, lw=1.0), zorder=7)
    draw_path_numbered(ax, steps_of(path))
    bori(ax, center(GOAL), r=0.14, zorder=8)
    ax.set_title(f"(나) 점수를 따라 걸은 길: {len(path) - 1}걸음, 헤매지 않는다", pad=8)
    ax.text(2.0, -0.38, "늘 같은 길로 늘 성공한다. 하지만 10번 칸에서 ↓ 하면 두 걸음 줄어든다는 것을 보리는 모른다",
            ha="center", fontsize=10, color=INK_2)
    save(fig, "fig11_scores_discounted.png")


# ================================================================== 그림 12: 탐험 뒤
def fig12_scores_explored():
    log = explore_story()
    traj, end, before, after, path = log[-1]
    n0 = len(story()[0])
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 7.0), gridspec_kw={"wspace": 0.06})
    ax = axes[0]
    hide_axes(ax, (-0.05, 4.05), (-0.75, 4.05))
    draw_meadow(ax, goal="treat")
    draw_path_numbered(ax, traj)
    bori(ax, center(GOAL), r=0.14, zorder=8)
    x, y = center(10)
    ax.add_patch(Circle((x, y - 0.32), 0.15, fill=False, ec=DANGER, lw=2.2, zorder=6))
    ax.text(x - 1.0, y - 0.2, "탐험!\n점수 1등은 ← 인데\n아무 방향이나 골라 ↓", ha="center", va="center",
            fontsize=9.5, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc=DANGER_LIGHT, ec=DANGER, lw=1.0),
            zorder=7)
    arrow(ax, (x - 0.47, y - 0.27), (x - 0.17, y - 0.31), color=DANGER, lw=1.2, ms=10, zorder=7)
    ax.set_title(f"(가) 탐험을 섞어 걸은 {len(log)}번째 판(전체 {n0 + len(log)}번째): {len(traj)}걸음", pad=8)
    ax.text(2.0, -0.38, arrows_str(traj) + " → 15", ha="center", fontsize=10.5, color=INK_2)
    score_map(axes[1], after, f"(나) 그 판까지 적은 점수표: 점수 1등을 따라가면 {len(path) - 1}걸음",
              mark_cells=path[:-1], ylim=(-0.75, 4.05))
    axes[1].text(2.0, -0.38, "10번 칸: ↓ 0.9 > ← 0.729. 길 위 점수 0.5905 → 0.6561 → 0.729 → 0.81 → 0.9 → 1",
                 ha="center", fontsize=10, color=INK_2)
    save(fig, "fig12_scores_explored.png")


# ================================================================== 그림 13: ε 줄이기
def fig13_epsilon():
    eps = SCHEDULES["줄이기"]
    n = np.arange(1, 301)
    e = np.array([eps(k) for k in n])
    fig, ax = plt.subplots(figsize=(11.0, 4.9))
    ax.fill_between(n, 0, e, color=AGENT_LIGHT, alpha=0.9, lw=0)
    ax.plot(n, e, color=AGENT, lw=2.8, label="ε 줄이기: 1.0에서 200판에 걸쳐 0.05까지, 그 뒤로 0.05")
    ax.axhline(0.5, color=INK_2, ls="--", lw=1.4, label="ε = 0.5 고정")
    ax.axhline(0.1, color=INK, ls=":", lw=1.8, label="ε = 0.1 고정")
    ax.plot([100], [eps(100)], "o", color=AGENT, ms=8, zorder=5)
    ax.annotate(f"100번째 판: ε ≈ {eps(100):.3f}", xy=(100, eps(100)), xytext=(118, 0.72), fontsize=10.5,
                color=INK, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))
    ax.plot([200], [0.05], "o", color=AGENT, ms=8, zorder=5)
    ax.annotate("200번째 판부터 바닥값 0.05", xy=(200, 0.05), xytext=(212, 0.3), fontsize=10.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))
    ax.text(32, 0.4, "탐험\n(아무 방향이나)", ha="center", va="center", fontsize=11, color=AGENT, weight="bold")
    ax.text(150, 0.86, "활용(점수 1등 방향)", ha="center", va="center", fontsize=11, color=INK_2, weight="bold")
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("판 번호")
    ax.set_ylabel("ε(탐험할 확률)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig13_epsilon.png")


# ================================================================== 그림 14: 학습 곡선
def fig14_learning():
    runs = schedule_runs()
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2), gridspec_kw={"wspace": 0.25, "width_ratios": [1.6, 1]})
    ax = axes[0]
    style = {"줄이기": (AGENT, "-", 2.8), "0.1 고정": (INK, ":", 2.0), "0.5 고정": (INK_2, "--", 1.6),
             "무작위(ε = 1)": (FAINT, "-", 1.8)}
    w = 10
    for name, hists in runs.items():
        succ = np.mean([[h["end"] == "goal" for h in hist] for hist in hists], axis=0)
        smooth = np.convolve(succ, np.ones(w) / w, mode="valid")
        col, ls, lw = style[name]
        ax.plot(np.arange(w, len(succ) + 1), smooth * 100, color=col, ls=ls, lw=lw, label=name)
    ax.axvspan(251, 300, color=NEUTRAL_FILL, zorder=0)
    ax.text(275.5, 101, "마지막\n50판", ha="center", va="bottom", fontsize=9.5, color=INK_2)
    ax.axvline(200, color=AGENT, lw=0.8, alpha=0.5)
    ax.text(197, 47, "ε가 0.05에\n닿는 판", ha="right", fontsize=9.5, color=AGENT)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("판 번호")
    ax.set_ylabel("그 판에 주인에게 닿은 비율(%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=10, title="ε", title_fontsize=10)
    ax.set_title("(가) 판마다 성공한 비율(200번 되풀이, 10판 이동 평균)", pad=8, loc="left")
    ax = axes[1]
    names = list(runs)
    rates = [np.mean([h["end"] == "goal" for hist in runs[n] for h in hist[-50:]]) * 100 for n in names]
    cols = [AGENT, INK, INK_2, FAINT]
    bars = ax.barh(names[::-1], rates[::-1], color=cols[::-1], height=0.6)
    for b, v in zip(bars, rates[::-1]):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_xlim(0, 115)
    ax.set_xlabel("마지막 50판(251~300번째)의 성공률(%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(나) 다 배운 뒤 얼마나 덜 헤매나", pad=8, loc="left")
    save(fig, "fig14_learning.png")


# ================================================================== 그림 15: 최종 점수표
def fig15_scores_final():
    q, hist = final_story()
    path = greedy_path(q)
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 7.0), gridspec_kw={"wspace": 0.06})
    score_map(axes[0], q, "(가) 300판 뒤의 점수표(ε 줄이기, 대표 한 번)", mark_cells=path[:-1], ylim=(-0.75, 4.05))
    axes[0].text(2.0, -0.38, "보라 점선 테두리 = 점수 1등을 따라 지나는 칸", ha="center", fontsize=10, color=INK_2)
    ax = axes[1]
    hide_axes(ax, (-0.05, 4.05), (-0.75, 4.05))
    draw_meadow(ax, goal="treat")
    draw_path_numbered(ax, steps_of(path))
    bori(ax, center(GOAL), r=0.14, zorder=8)
    for s, a, _, _ in steps_of(path):
        x, y = center(s)
        ax.text(x - 0.22, y - 0.3, fmt(q[s, a]), ha="center", va="center", fontsize=9.5, color=AGENT, weight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=AGENT, lw=0.8), zorder=7)
    ax.set_title(f"(나) 점수를 따라 걸은 길: {len(path) - 1}걸음(가장 짧은 길 ③)", pad=8)
    ax.text(2.0, -0.38, "길 위의 점수 = 0.9를 (남은 걸음 수 − 1)번 곱한 값. 이 길에서 받을 수 있는 가장 큰 점수다",
            ha="center", fontsize=10, color=INK_2)
    save(fig, "fig15_scores_final.png")


# ================================================================== 그림 16: 이야기 흐름도
def fig16_story_flow():
    rows = [
        ("4절", "길을 모른다\n(칸 번호만 본다)", "무작위로 걷는다", "29판은 구덩이,\n30번째 판에 처음 성공"),
        ("6절", "보상은 마지막\n한 걸음에만 온다", "점수표에 마지막 걸음을 적는다", "Q(14, →) = 1 하나뿐.\n14번 칸에서만 쓸모"),
        ("7절", "앞의 걸음들도\n길을 열었다", "지나온 걸음 모두에 점수\n(가장 좋은 기록)", "11개 칸·방향에 1점"),
        ("8절", "점수로 어떻게 걷나", "점수 1등 방향으로\n(탐욕 정책)", "늘 성공.\n하지만 평균 12걸음"),
        ("9절", "빨리 가든 헤매든\n같은 점수", "한 걸음 멀수록 0.9배\n(할인율)", "헤매지 않는 8걸음 길"),
        ("10·11절", "아는 길만 걷는다.\n최적인지 모른다", "가끔 아무 방향이나\n(ε-탐욕: 탐험과 활용)", "23판 뒤 6걸음 길"),
        ("12절", "배운 뒤에도 같은\n비율로 헤맨다", "ε를 1.0에서 0.05까지\n줄인다", "마지막 50판 성공률\n94.2%(0.1 고정은 88.9%)"),
    ]
    fig, ax = plt.subplots(figsize=(13.4, 11.4))
    ax.set_xlim(0, 13.4)
    ax.set_ylim(-1.35, 10.6)
    ax.axis("off")
    for x, w, t, col in ((1.0, 3.4, "문제", DANGER), (5.15, 4.4, "해결", AGENT), (10.25, 3.05, "결과", INK_2)):
        ax.text(x + w / 2, 10.3, t, ha="center", va="center", fontsize=14, color=col, weight="bold")
    h, gap = 1.12, 1.38
    for i, (sec, prob, sol, res) in enumerate(rows):
        y = 9.0 - i * gap
        ax.text(0.45, y + h / 2, sec, ha="center", va="center", fontsize=10.5, color=INK_2)
        box(ax, 1.0, y, 3.4, h, prob, fc=DANGER_LIGHT, ec=DANGER, fs=11)
        box(ax, 5.15, y, 4.4, h, sol, fc=AGENT_LIGHT, ec=AGENT, fs=11, weight="bold")
        box(ax, 10.25, y, 3.05, h, res, fc="white", ec=INK_2, fs=10.5)
        arrow(ax, (4.45, y + h / 2), (5.1, y + h / 2), color=INK_2, lw=1.6, ms=13)
        arrow(ax, (9.6, y + h / 2), (10.2, y + h / 2), color=INK_2, lw=1.6, ms=13)
        if i < len(rows) - 1:
            arrow(ax, (11.2, y - 0.02), (3.6, y - gap + h + 0.03), color=FAINT, lw=1.2, ms=11)
    y = 9.0 - len(rows) * gap
    box(ax, 3.6, y + 0.05, 6.6, h, "최적 정책: 점수를 따라 6걸음(13절)", fc=REWARD_LIGHT, ec=REWARD, fs=13,
        weight="bold")
    arrow(ax, (11.75, y + gap - 0.02), (10.25, y + h / 2 + 0.05), color=REWARD, lw=1.8, ms=14,
          connectionstyle="arc3,rad=-0.25")
    ax.text(6.7, -1.1, "회색 화살표: 한 단계의 결과가 다음 단계의 문제를 낳는다. 이야기 속 생각들의 정식 이름과 식은 1.3에서 붙인다.",
            ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig16_story_flow.png")


# ================================================================== 본문의 숫자
def print_numbers():
    dist = distances()
    print("지도:", MAP_4x4, "구덩이:", HOLES, "주인:", GOAL)
    print("주인까지 거리:", [[dist.get(r * 4 + c, "·") for c in range(4)] for r in range(4)])
    sp = shortest_paths()
    print("6걸음 길:", len(sp), sp)

    episodes, success, q_last, q_one, q_nine = story()
    print("\n[4절] 이야기의 무작위 판(seed 520):", len(episodes), "번째 판에 처음 성공")
    print("  구덩이:", Counter(t[-1][3] for t, e in episodes[:-1]), "/ 판 길이:", [len(t) for t, _ in episodes])
    print("  성공한 판:", arrows_str(success), "→", success[-1][3], "/ 보상:", [r for _, _, r, _ in success])
    win, reach14 = random_walk_stats()
    print(f"  무작위 걷기 10만 판(seed 1): 성공 {win:.5f}, 14번 칸에 닿은 판 {reach14:.5f}")
    print(f"  성공 확률 정확한 값(100걸음): {exact_success(np.full((16, 4), 0.25)):.5f}")
    counts = episodes_to_first_success()
    print(f"  처음 성공까지(2,000번, seed 0): 중앙값 {np.median(counts):.0f}, 평균 {counts.mean():.2f}, "
          f"30판 안 {np.mean(counts <= 30):.3f}")

    print("\n[6절] 마지막 걸음만:", [(s, ARROWS[a], float(q_last[s, a])) for s in range(16) for a in range(4) if q_last[s, a]])
    q = np.zeros((16, 4))
    rng, env = np.random.default_rng(7), Meadow(seed=7)
    wins = 0
    for _ in range(1000):
        traj, end = walk(env, greedy_choice(q), rng)
        wins += end == "goal"
        write_scores(q, traj, 1.0, last_step_only=True)
    print(f"  마지막 걸음만 적으며 1,000판(seed 7): 점수가 적힌 칸·방향 {int((q > 0).sum())}개 "
          f"{[(s, ARROWS[a]) for s in range(16) for a in range(4) if q[s, a]]}, 성공률 {wins / 1000:.3f}")

    print("\n[7절] 할인 없이 지나온 걸음 모두:", [(s, ARROWS[a]) for s in range(16) for a in range(4) if q_one[s, a]])
    walks = greedy_walks_no_discount()
    lens = np.array([len(t) for t, _ in walks])
    print(f"[8~9절] γ = 1 점수표로 탐욕적으로 10,000번(seed 0): 성공 {np.mean([e == 'goal' for _, e in walks]):.3f}, "
          f"평균 {lens.mean():.2f}걸음, 중앙값 {np.median(lens):.0f}, 최소 {lens.min()}, 최대 {lens.max()}, "
          f"8걸음 {np.mean(lens == 8):.4f}")
    print("  처음 두 판:", [(len(t), arrows_str(t)) for t, _ in walks[:2]])

    g9 = discounted_returns(success, GAMMA)
    print("\n[9절] γ = 0.9 정산:", [(t, f"{s}{ARROWS[a]}", round(g, 4)) for t, ((s, a, _, _), g) in enumerate(zip(success, g9))])
    print("  점수표:", [(s, ARROWS[a], round(float(q_nine[s, a]), 4)) for s in range(16) for a in range(4) if q_nine[s, a]])
    path = greedy_path(q_nine)
    print("  탐욕 길:", path, len(path) - 1, "걸음")
    diy = [(0, UP, 0.0, 0)] + steps_of([0, 4, 8, 9, 13, 14, 15])
    print("  직접 계산해 보기(0↑ 0↓ 4↓ 8→ 9↓ 13→ 14→):", [round(g, 6) for g in discounted_returns(diy, GAMMA)])

    q0, h0 = learn(100, GAMMA, 0.0, seed=3, Q=q_nine.copy())
    print("\n[10절] 탐욕만으로 100판 더(ε = 0, seed 3): 탐욕 길", greedy_path(q0), "/ 성공",
          np.mean([h["end"] == "goal" for h in h0]), "/ 걸음 수", sorted({h["steps"] for h in h0}),
          "/ Q(0,→) =", round(float(q0[0, RIGHT]), 4))

    log = explore_story()
    _, hist = learn(60, GAMMA, 0.1, seed=1013, Q=q_nine.copy())
    print("\n[11절] ε = 0.1로 이어서(seed 1013):", len(log), "판 뒤(전체", len(episodes) + len(log), "번째) 탐욕 길",
          log[-1][4], "/ learn()으로 다시 센 값:", first_optimal(hist))
    print("  그동안 구덩이에 빠진 판:", [i + 1 for i, (_, e, *_r) in enumerate(log) if e == "hole"])
    print("  마지막 판:", arrows_str(log[-1][0]), "/ 그 판 전 10번 칸 점수(← ↓ → ↑):", log[-1][2][10].round(4))
    for eps in (0.1, 0.2):
        res = np.array([episodes_to_optimal_from(q_nine, eps, seed) for seed in range(1000, 1200)], float)
        print(f"  ε = {eps}, 200번(seed 1000~1199): 중앙값 {np.median(res):.0f}판, 평균 {res.mean():.1f}판")
    check = [first_optimal(learn(400, GAMMA, 0.1, seed=s, Q=q_nine.copy())[1]) for s in (1000, 1001, 1002)]
    print("  확인(learn과 같은가):", check, [episodes_to_optimal_from(q_nine, 0.1, s) for s in (1000, 1001, 1002)])
    print(f"  ε = 0.1일 때 점수 1등 방향을 고를 확률: {1 - 0.1 + 0.1 / 4:.3f}, 다른 한 방향: {0.1 / 4:.3f}")

    print("\n[12절] ε 줄이기(처음부터 300판, 200번, seed 0~199, γ = 0.9):")
    eps = SCHEDULES["줄이기"]
    print("  ε(1), ε(100), ε(189), ε(190), ε(200), ε(201):", [round(eps(n), 4) for n in (1, 100, 189, 190, 200, 201)])
    runs = schedule_runs()
    for name, hists in runs.items():
        fo = [first_optimal(h) for h in hists]
        none = [s for s, f in enumerate(fo) if f is None]
        fo = np.array([f for f in fo if f is not None], float)
        last = [h for hist in hists for h in hist[-50:]]
        rate = np.mean([h["end"] == "goal" for h in last])
        steps = np.mean([h["steps"] for h in last if h["end"] == "goal"])
        print(f"  {name}: 최적 길이 된 판 중앙값 {np.median(fo):.0f}, 평균 {fo.mean():.1f} (300판 안에 못 닿은 씨앗 "
              f"{none}) / 마지막 50판 성공률 {rate:.3f}, 성공한 판 평균 {steps:.2f}걸음")
    for s in (17, 71):
        h = runs["줄이기"][s]
        print(f"    씨앗 {s}(줄이기): 성공한 판 {sum(x['end'] == 'goal' for x in h)}, 마지막 탐욕 걸음 수 "
              f"{h[-1]['greedy_steps']}")

    qf, hf = final_story()
    first_win = next(h["episode"] for h in hf if h["end"] == "goal")
    print("\n[13절] 대표 판(seed 10, 줄이기): 처음 성공", first_win, "번째 판, 처음 최적", first_optimal(hf),
          "/ 탐욕 길", greedy_path(qf), "/ 마지막 50판 성공률", np.mean([h["end"] == "goal" for h in hf[-50:]]))
    path = greedy_path(qf)
    print("  길 위 점수:", [round(float(qf[s, a]), 5) for s, a, _, _ in steps_of(path)])
    _, q_star, _ = value_iteration(Meadow(), gamma=GAMMA)
    print("  참값(초월자의 계산, 가치 반복):", [round(float(q_star[s, a]), 5) for s, a, _, _ in steps_of(path)])
    print("  점수 ≤ 참값인가:", bool(np.all(qf <= q_star + 1e-12)),
          "/ 길 밖 예: Q(0,↓) =", round(float(qf[0, DOWN]), 4), "참값", round(float(q_star[0, DOWN]), 5),
          "/ Q(9,↓) =", round(float(qf[9, DOWN]), 4), "참값", round(float(q_star[9, DOWN]), 4))
    print("  최적 점수 0.9^(거리−1), 출발 칸:", round(GAMMA ** (dist[0] - 1), 5))


def main():
    if "--numbers" in sys.argv:
        print_numbers()
        return
    fig01_spring_meadow()
    fig02_problem()
    fig03_shortest_paths()
    fig04_bori_view()
    fig05_random_30()
    fig06_success_12()
    fig07_scores_last()
    fig08_scores_all()
    fig09_wandering()
    fig10_settlement()
    fig11_scores_discounted()
    fig12_scores_explored()
    fig13_epsilon()
    fig14_learning()
    fig15_scores_final()
    fig16_story_flow()


if __name__ == "__main__":
    main()
