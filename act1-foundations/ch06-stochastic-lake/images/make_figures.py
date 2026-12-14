"""1.5 README의 그림을 그리고, 본문의 숫자를 다시 계산하는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch06-stochastic-lake/images/make_figures.py               # 그림 10장
    python act1-foundations/ch06-stochastic-lake/images/make_figures.py --numbers     # 본문의 숫자
    python act1-foundations/ch06-stochastic-lake/images/make_figures.py --recompute   # 오래 걸리는 계산을 다시 한다

오래 걸리는 계산(겨울 빙판길에서 1만 판 학습 × 방법 4개 × 씨앗 5개, 10만 판으로 잰 성공률)은 결과를
images/slow_results.json에 저장해 두고 다시 씁니다. 파일이 없거나 --recompute를 붙이면 새로 계산합니다
(CPU 4개로 10분 안팎). 파일에 없는 계산만 있으면 그것만 새로 해서 더합니다. 씨앗을 고정했으므로 다시 계산해도
같은 값이 나옵니다.

숫자는 모두 rlstudy.frozenlake의 함수(FrozenLake, value_iteration, q_from_v, policy_evaluation, success_rate,
run_episode, returns_of, train, greedy_from_q, random_policy)로 계산합니다. 봄 초원길은 미끄럽지 않은 빙판길
(FrozenLake(slippery=False) = rlstudy.meadow.Meadow())이고, 겨울 빙판길은 미끄러운 빙판길(slippery=True)입니다.
지도를 그리는 draw_lake는 1.2의 그림과 생김새를 맞추려고 옛 1.2의 make_figures.py에서 가져왔고, 봄 초원길
(meadow=True)은 풀밭 칸을 연한 풀색에 풀잎 무늬로, 구덩이를 갈색으로 그리며, 겨울 빙판길은 얼음 칸을 무늬 없는
얼음색으로, 구덩이 자리의 얼음 구멍을 짙은 회색으로 그립니다. 색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (ACTIONS, DOWN, LEFT, MAP_4x4, RIGHT, UP, FrozenLake,  # noqa: E402
                                greedy_from_q, policy_evaluation, q_from_v, random_policy, returns_of,
                                run_episode, success_rate, train, value_iteration)

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
AGENT, AGENT_MID = "#6a4ce2", "#9a85ec"
REWARD = "#00b894"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
BLUE, BLUE_LIGHT = "#0e3d7e", "#dce6f3"
CELL_FILL = {"S": "#efefef", "F": "#e3f0fb", "H": "#2f3640", "G": "#00b894"}            # 겨울 빙판길
CELL_FILL_MEADOW = {"S": "#efefef", "F": "#e6f4d7", "H": "#5b4636", "G": "#00b894"}     # 봄 초원길
GRASS = "#8dbf6a"                                                                      # 풀잎 무늬
CELL_NAME = {"S": "출발", "F": "얼음", "H": "구멍", "G": "목표"}
CELL_NAME_MEADOW = {"S": "출발", "F": "풀밭", "H": "구덩이", "G": "목표"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", BLUE])
VEC = {LEFT: (-1, 0), DOWN: (0, -1), RIGHT: (1, 0), UP: (0, 1)}  # 그림 좌표(위가 +y)
CELLS = "".join(MAP_4x4)
NONTERMINAL = [s for s in range(16) if CELLS[s] in "SF"]

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

GAMMA = 0.99                 # 코드 실험의 할인율(1.3·1.5와 같다). 손계산은 0.9
SLIP = FrozenLake(slippery=True)
FLAT = FrozenLake(slippery=False)

# '봄에 익힌 길'(봄의 계획): 1.2의 6걸음 최단 길 ①(0-4-8-9-13-14-15)은 그대로 두고, 미끄러져 닿을 수 있는
# 길 밖의 칸은 봄 초원길의 최적 점수 Q*(γ=0.9, 1.3의 가치 반복)가 가장 큰 행동(1 오른쪽, 2 아래, 3 왼쪽, 6 아래,
# 10 아래)이다. ③번 길(0-1-2-6-10-14-15)은 출발 칸만 '오른쪽'으로 다른데, 빙판에서는 출발 칸의 '아래'와
# '오른쪽'이 똑같이 4번 칸·1번 칸·제자리로 1/3씩 퍼지므로 겨울의 결과(성공 확률)가 ①번 길과 똑같다.
SPRING_PLAN = {0: DOWN, 1: RIGHT, 2: DOWN, 3: LEFT, 4: DOWN, 6: DOWN, 8: RIGHT, 9: DOWN, 10: DOWN, 13: RIGHT,
               14: RIGHT}
SPRING_PLAN_3 = {**SPRING_PLAN, 0: RIGHT}           # ③번 길로 익혔을 때(확인용)
BASE_PATH = [0, 4, 8, 9, 13, 14, 15]

# 주사위로 미끄러짐 정하기: 1·2는 고른 방향, 3·4는 고른 방향을 바라볼 때 왼손 쪽(시계 반대로 90°),
# 5·6은 오른손 쪽(시계 방향으로 90°). 행동 번호(0 왼쪽, 1 아래, 2 오른쪽, 3 위)로는 a, a+1, a−1이다.
DICE_TURN = {1: 0, 2: 0, 3: 1, 4: 1, 5: -1, 6: -1}
DICE_GAME = [5, 1, 2, 4, 1, 2, 3, 4]          # 본문 3절의 한 판
DICE_EXERCISE = {"가": [3, 1, 2, 1, 2, 1], "나": [1, 1, 6]}   # 직접 계산해 보기 2

SEEDS = range(5)
SLOW_FILE = OUT / "slow_results.json"
LEARNERS = {"emax": ("emax", {}), "q_alpha1": ("q", {"alpha": 1.0}), "q": ("q", {"alpha": 0.1}), "mc": ("mc", {})}
RATE_JOBS = ("random_slip", "random_flat", "spring_plan_slip", "spring_plan_flat",
             "opt_0.9_slip", "opt_0.99_slip", "opt_0.9999_slip", "opt_0.99_flat")


def spring_policy(s, rng):
    return SPRING_PLAN.get(s, LEFT)


def probs_of(policy_dict):
    """결정론적 정책 {칸: 행동}을 확률표 probs[s, a]로 바꾼다(끝나는 칸은 아무 행동이나 상관없다)."""
    p = np.zeros((16, 4))
    for s in range(16):
        p[s, policy_dict.get(s, LEFT)] = 1.0
    return p


# ------------------------------------------------------------------ 계산
def dice_walk(dice, plan=SPRING_PLAN):
    """주사위 눈 목록으로 미끄러운 길을 걷는다. [(t, 칸, 계획한 행동, 주사위, 실제 방향, 다음 칸)]과 끝 칸을 돌려준다."""
    s, rows = 0, []
    for t, d in enumerate(dice):
        a = plan[s]
        real = (a + DICE_TURN[d]) % 4
        s2 = FLAT._move(s, real)
        rows.append((t, s, a, d, real, s2))
        s = s2
        if CELLS[s] in "HG":
            break
    return rows, s


def arrival_distribution(env, probs, horizon=100, target="G"):
    """정책 probs[s, a]로 출발 칸에서 걸을 때, t번째 걸음(t = 1, …, horizon)에 목표("G") 또는 구멍("H")에
    닿을 정확한 확률. 전이 확률로 확률 분포를 한 걸음씩 밀어서 계산한다."""
    d, out = np.zeros(16), []
    d[0] = 1.0
    for _ in range(horizon):
        d2, hit = np.zeros(16), 0.0
        for s in NONTERMINAL:
            for a in range(4):
                for p, s2, r, done in env.P[s][a]:
                    w = d[s] * probs[s, a] * p
                    if CELLS[s2] == target:
                        hit += w
                    elif not done:
                        d2[s2] += w
        out.append(hit)
        d = d2
    return np.array(out)


def optimal(gamma=GAMMA, env=SLIP):
    V, Q, sweeps = value_iteration(env, gamma)
    return V, Q, sweeps


def value_iteration_history(env, gamma=GAMMA, tol=1e-10):
    """rlstudy.frozenlake.value_iteration과 같은 계산을 하며 훑기마다의 V를 모은다."""
    V, hist = np.zeros(16), []
    while True:
        V2 = q_from_v(env, V, gamma).max(1)
        hist.append(V2)
        if np.abs(V2 - V).max() < tol:
            return hist
        V = V2


def one_cell_updates(n=60, seed=3):
    """4번 칸의 두 행동 '아래'와 '왼쪽'을 n번씩 해 보며 Q-학습으로 고친다(α = 1과 0.1).
    점수표는 정답 Q*에서 출발하고, 다음 칸의 가치는 6절의 V*(γ=0.99)로 고정한다. 그래서 흔들림은 오직
    미끄러짐(환경의 운)에서만 온다. 두 α는 같은 주사위(같은 씨앗)를 쓴다."""
    V, Q, _ = optimal()
    out = {}
    for alpha in (1.0, 0.1):
        rng = np.random.default_rng(seed)
        q = {DOWN: [Q[4, DOWN]], LEFT: [Q[4, LEFT]]}
        draws = {DOWN: [], LEFT: []}
        for _ in range(n):
            for a in (DOWN, LEFT):
                outs = SLIP.P[4][a]
                i = rng.choice(len(outs), p=[o[0] for o in outs])
                _, s2, r, done = outs[i]
                target = r + (0.0 if done else GAMMA * V[s2])
                q[a].append(q[a][-1] + alpha * (target - q[a][-1]))
                draws[a].append(s2)
        out[alpha] = (q, draws)
    return out, Q


def _slow_job(job):
    kind = job[0]
    if kind == "train":
        _, name, seed = job
        method, kw = LEARNERS[name]
        Q, curve = train(FrozenLake(slippery=True, seed=seed), method, 10_000, seed=seed, eval_every=500,
                         eval_episodes=1000, **kw)
        return f"{name}/{seed}", {"Q": Q.tolist(), "curve": [[int(e), float(r)] for e, r in curve]}
    _, name = job
    if name == "random_slip":
        return name, success_rate(FrozenLake(slippery=True), random_policy, 100_000, seed=1)
    if name == "random_flat":
        return name, success_rate(FrozenLake(slippery=False), random_policy, 100_000, seed=1)
    if name == "spring_plan_slip":
        return name, success_rate(FrozenLake(slippery=True), spring_policy, 100_000, seed=2)
    if name == "spring_plan_flat":
        return name, success_rate(FrozenLake(slippery=False), spring_policy, 100_000, seed=2)
    if name.startswith("opt"):            # opt_0.99_slip 꼴: 가치 반복(미끄러운 길)의 탐욕 정책을 어느 길에서 재나
        _, g, where = name.split("_")
        _, Q, _ = optimal(float(g))
        return name, success_rate(FrozenLake(slippery=(where == "slip")), greedy_from_q(Q), 100_000, seed=2)
    raise ValueError(name)


def slow_results(recompute=False):
    """오래 걸리는 계산. slow_results.json이 있으면 읽고, 없거나 recompute이면 계산해 저장한다.
    파일에 없는 계산(예: 나중에 더한 방법)만 있으면 그것만 새로 해서 더한다."""
    out = {"runs": {}, "rates": {}}
    if SLOW_FILE.exists() and not recompute:
        out = json.loads(SLOW_FILE.read_text(encoding="utf-8"))
    renamed = {"yesterday_slip": "spring_plan_slip", "yesterday_flat": "spring_plan_flat"}   # 옛 이름
    migrated = any(k in renamed for k in out["rates"])
    out["rates"] = {renamed.get(k, k): v for k, v in out["rates"].items()}
    jobs = [("train", n, s) for n in LEARNERS for s in SEEDS if f"{n}/{s}" not in out["runs"]]
    jobs += [("rate", n) for n in RATE_JOBS if n not in out["rates"]]
    if jobs:
        with ProcessPoolExecutor() as ex:
            res = dict(ex.map(_slow_job, jobs))
        out["runs"].update({k: v for k, v in res.items() if "/" in k})
        out["rates"].update({k: v for k, v in res.items() if "/" not in k})
    out["note"] = ("make_figures.py가 만든 값. runs: train(FrozenLake(slippery=True, seed=s), method, 10000, seed=s, "
                   "eval_every=500, eval_episodes=1000), method = emax(가장 좋은 기록), q(alpha=1.0, 0.1), mc. "
                   "rates: success_rate(..., 100000, seed)")
    if jobs or migrated:
        SLOW_FILE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print("saved", SLOW_FILE.name)
    return out


def curves_of(slow, name):
    """방법 name의 씨앗 5개 학습 곡선. (판 수 배열, 성공률 배열[씨앗, 시점])."""
    c = np.array([slow["runs"][f"{name}/{s}"]["curve"] for s in SEEDS])
    return c[0, :, 0], c[:, :, 1]


# ------------------------------------------------------------------ 그리기 도구(1.2와 같은 모양)
def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def center(s, x0=0.0, y0=0.0, size=1.0):
    r, c = divmod(s, 4)
    return x0 + (c + 0.5) * size, y0 + (3 - r + 0.5) * size


GRASS_TUFTS = [(0.18, 0.12), (0.82, 0.14), (0.86, 0.74), (0.14, 0.62), (0.56, 0.84)]   # 칸 안의 풀잎 자리


def grass_tuft(ax, x, y, size):
    """풀잎 세 가닥(가운데는 곧게, 양옆은 비스듬히)을 (x, y)를 밑동으로 그린다."""
    h = 0.11 * size
    for dx in (-0.045, 0.0, 0.045):
        ax.plot([x + dx * size * 0.3, x + dx * size], [y, y + h * (1.0 if dx == 0 else 0.78)], color=GRASS,
                lw=1.1 * min(size, 1) ** 0.5, solid_capstyle="round", zorder=1.5)


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, letters=True, names=True, numbers=True, fs_letter=17, fs_name=9.5,
              meadow=False, values=None, vmax=None, fmt="{:.3f}", value_fs=11, only=None, value_y=0.5):
    """4×4 지도(1.2의 그림과 같은 모양). 칸 (r, c)는 그림에서 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다.
    meadow=True면 봄 초원길(연한 풀색 풀밭에 풀잎 무늬, 갈색 구덩이), False면 겨울 빙판길(무늬 없는 얼음,
    구덩이 자리의 짙은 회색 얼음 구멍). values가 있으면 출발·풀밭(얼음) 칸을 가치 히트맵(파랑 진하기)으로
    칠하고 값을 적는다."""
    vmax = vmax or (max(values) if values is not None else 1.0)
    fills, cell_names = (CELL_FILL_MEADOW, CELL_NAME_MEADOW) if meadow else (CELL_FILL, CELL_NAME)
    for s, ch in enumerate(CELLS):
        if only is not None and s not in only:
            continue
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        use_v = values is not None and ch in "SF"
        fc = VALUE_CMAP(values[s] / vmax) if use_v else fills[ch]
        ax.add_patch(Rectangle((x, y), size, size, fc=fc, ec="white", lw=2.5 * min(size, 1) ** 0.5))
        dark = ch == "H" or (use_v and values[s] / vmax > 0.55)
        txt = "white" if ch in "HG" else INK
        if meadow and ch == "F" and not use_v:
            for dx, dy in GRASS_TUFTS:
                grass_tuft(ax, x + dx * size, y + dy * size, size)
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=8.5 * min(size, 1) ** 0.3,
                    color="#d0d0d0" if dark else ("white" if ch == "G" else INK_2), zorder=3)
        if use_v:
            ax.text(x + 0.5 * size, y + value_y * size, fmt.format(values[s]), ha="center", va="center",
                    fontsize=value_fs, color="white" if dark else INK, zorder=3)
            if ch == "S":
                ax.text(x + 0.93 * size, y + 0.93 * size, "S", ha="right", va="top", fontsize=8.5,
                        color="#d0d0d0" if dark else INK_2, weight="bold", zorder=3)
            continue
        show = (ch in letters) if isinstance(letters, str) else bool(letters)
        if show and (values is None or ch in "HG"):
            ax.text(x + 0.5 * size, y + (0.56 if names else 0.5) * size, ch, ha="center", va="center",
                    fontsize=fs_letter, color=txt, weight="bold", zorder=3)
        elif isinstance(letters, str) and ch == "S":      # 화살표를 그릴 칸: S는 구석에 작게
            ax.text(x + 0.93 * size, y + 0.93 * size, "S", ha="right", va="top", fontsize=9, color=INK_2,
                    weight="bold", zorder=3)
        if names and values is None:
            ax.text(x + 0.5 * size, y + 0.22 * size, cell_names[ch], ha="center", va="center", fontsize=fs_name,
                    color=txt, zorder=3)
    if only is None:
        ax.add_patch(Rectangle((x0, y0), 4 * size, 4 * size, fill=False, ec=INK_2, lw=1.6))


def walker(ax, xy, r=0.13, label=None):
    ax.add_patch(Circle(xy, r, fc=AGENT, ec="white", lw=1.2, zorder=6))
    if label:
        ax.text(xy[0], xy[1] - r - 0.04, label, ha="center", va="top", fontsize=9, color=AGENT, weight="bold",
                zorder=6)


def lake_axes(ax, pad=0.1, bottom=None, top=None):
    ax.set_xlim(-pad, 4 + pad)
    ax.set_ylim(-pad if bottom is None else bottom, 4 + pad if top is None else top)
    ax.set_aspect("equal")
    ax.axis("off")


def plan_arrows(ax, plan, color=AGENT, lw=2.4, ms=18, cells=None, alpha=1.0):
    for s, a in plan.items():
        if cells is not None and s not in cells:
            continue
        x, y = center(s)
        dx, dy = VEC[a]
        arrow(ax, (x - 0.26 * dx, y - 0.26 * dy), (x + 0.3 * dx, y + 0.3 * dy), color=color, lw=lw, ms=ms,
              alpha=alpha, zorder=4)


def draw_die(ax, x, y, n, size=0.5, sx=None, fc="white", ec=INK, pip=INK):
    """주사위 눈 n을 (x, y)를 왼쪽 아래 구석으로 하는 상자에 그린다. 높이는 size, 너비는 sx(축의 가로세로
    눈금이 다를 때 화면에서 정사각형이 되게 맞춘 값)."""
    sx = sx or size
    ax.add_patch(FancyBboxPatch((x, y), sx, size, boxstyle=f"round,pad=0,rounding_size={0.12 * min(sx, size)}",
                                fc=fc, ec=ec, lw=1.3, zorder=5))
    spots = {1: [(0.5, 0.5)], 2: [(0.28, 0.72), (0.72, 0.28)], 3: [(0.26, 0.74), (0.5, 0.5), (0.74, 0.26)],
             4: [(0.28, 0.28), (0.28, 0.72), (0.72, 0.28), (0.72, 0.72)],
             5: [(0.26, 0.26), (0.26, 0.74), (0.5, 0.5), (0.74, 0.26), (0.74, 0.74)],
             6: [(0.28, 0.24), (0.28, 0.5), (0.28, 0.76), (0.72, 0.24), (0.72, 0.5), (0.72, 0.76)]}
    for px, py in spots[n]:
        ax.add_patch(Ellipse((x + px * sx, y + py * size), 0.17 * sx, 0.17 * size, fc=pip, ec="none", zorder=6))


def draw_path(ax, steps):
    """[(칸, 고른 행동, 실제 방향, 다음 칸)]을 빙판길 위에 그린다. 고른 대로 간 걸음은 보라 실선, 미끄러진 걸음은
    주황 점선, 벽에 막혀 제자리인 걸음은 동그라미. 숫자는 걸음 번호 t(0부터)."""
    seen = defaultdict(int)
    for t, (s, a, real, s2) in enumerate(steps):
        intended = real == a
        color, ls = (AGENT, "-") if intended else (DANGER, (0, (4, 2)))
        x1, y1 = center(s)
        if s2 == s:                                  # 벽에 막혀 제자리
            dx, dy = VEC[real]
            px, py = x1 + 0.3 * dx, y1 + 0.3 * dy
            ax.add_patch(Circle((px, py), 0.12, fc="white", ec=color, lw=1.8, ls=ls, zorder=6))
            ax.text(px, py, str(t), ha="center", va="center", fontsize=9, color=INK, weight="bold", zorder=7)
            continue
        x2, y2 = center(s2)
        key = tuple(sorted((s, s2)))
        off = [0.0, 0.2, -0.2, 0.3][seen[key] % 4]
        seen[key] += 1
        (ax1, ay1), (ax2, ay2) = center(key[0]), center(key[1])
        nx, ny = -(ay2 - ay1), (ax2 - ax1)
        sx, sy, ex, ey = x1 + off * nx, y1 + off * ny, x2 + off * nx, y2 + off * ny
        arrow(ax, (sx + 0.18 * (ex - sx), sy + 0.18 * (ey - sy)), (sx + 0.82 * (ex - sx), sy + 0.82 * (ey - sy)),
              color=color, lw=2.2, ms=15, ls=ls, zorder=5)
        mx, my = (sx + ex) / 2, (sy + ey) / 2
        ax.text(mx, my, str(t), ha="center", va="center", fontsize=9, color=INK, weight="bold", zorder=7,
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=color, lw=1.0))


def style_axes(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid, color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 그림 1: 비유
def snowflake(ax, x, y, r=0.07, color="#a9c3df"):
    """눈송이(가지 여섯 개)를 (x, y)에 그린다."""
    for k in range(3):
        t = np.pi / 2 + k * np.pi / 3
        ax.plot([x - r * np.cos(t), x + r * np.cos(t)], [y - r * np.sin(t), y + r * np.sin(t)], color=color, lw=1.2,
                solid_capstyle="round", zorder=2)


def hole_labels(ax, text, skip=()):
    """구멍(구덩이) 칸의 'H' 글자 아래에 작은 이름표를 단다."""
    for s, ch in enumerate(CELLS):
        if ch == "H" and s not in skip:
            x, y = center(s)
            ax.text(x, y - 0.3, text, ha="center", va="center", fontsize=8.5, color="#e0e0e0", zorder=3)


def fig01_winter_meadow(rates):
    """봄 초원길과, 같은 초원이 얼어붙은 겨울 빙판길에 같은 길(봄에 익힌 6걸음 길)을 그린다. 같은 길, 다른 결과."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"wspace": 0.1})
    for ax in axes:
        lake_axes(ax, bottom=-1.25, top=4.6)
    path_plan = {s: SPRING_PLAN[s] for s in BASE_PATH[:-1]}

    ax = axes[0]
    draw_lake(ax, meadow=True, names=False, fs_letter=14, letters="HG")
    hole_labels(ax, "구덩이")
    plan_arrows(ax, path_plan)
    walker(ax, (0.2, 3.5), r=0.11)
    ax.text(0.2, 3.32, "보리", ha="center", va="top", fontsize=9.5, color=AGENT, weight="bold", zorder=7)
    ax.set_title("봄: 풀밭 초원길(미끄럽지 않음)", pad=8)
    ax.text(2, -0.42, "내디딘 방향으로 정확히 한 칸. 봄에 익힌 6걸음 길을 걸으면", ha="center", fontsize=10.5,
            color=INK)
    ax.text(2, -0.88, f"100판에 {100 * rates['spring_plan_flat']:.0f}판 성공", ha="center", fontsize=12.5,
            color=INK, weight="bold")

    ax = axes[1]
    draw_lake(ax, meadow=False, names=False, fs_letter=14, letters="HG")
    hole_labels(ax, "얼음 구멍", skip=(5,))
    plan_arrows(ax, {k: v for k, v in path_plan.items() if k != 4}, alpha=0.35)
    walker(ax, (0.2, 3.5), r=0.11)
    ax.text(0.2, 3.32, "보리", ha="center", va="top", fontsize=9.5, color=AGENT, weight="bold", zorder=7)
    # 4번 칸에서 '아래'를 고르면 세 갈래로 퍼진다
    x, y = center(4)
    arrow(ax, (x, y - 0.1), (x, y - 0.72), color=AGENT, lw=2.6, ms=16, zorder=6)
    arrow(ax, (x + 0.1, y), (x + 0.78, y), color=DANGER, lw=2.4, ms=16, ls=(0, (4, 2)), zorder=6)
    arrow(ax, (x - 0.1, y), (x - 0.44, y), color=DANGER, lw=2.4, ms=14, ls=(0, (4, 2)), zorder=6)
    ax.add_patch(Circle((x, y), 0.06, fc=AGENT, ec="white", lw=1, zorder=7))
    ax.plot([0.02, 0.02], [y - 0.3, y + 0.3], color=INK, lw=3.5, zorder=6)
    ax.text(x + 0.08, y - 0.38, "1/3", ha="left", va="center", fontsize=10, color=AGENT, weight="bold", zorder=7)
    ax.text(x + 1.0, y - 0.3, "구멍 1/3", ha="center", va="center", fontsize=9.5, color=INK, weight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc=DANGER_LIGHT, ec=DANGER, lw=0.8))
    ax.text(x - 0.26, y - 0.3, "벽\n1/3", ha="center", va="center", fontsize=9, color=INK, zorder=7,
            linespacing=1.1)
    for k, (sx, sy) in enumerate([(0.35, 4.3), (0.95, 4.45), (1.55, 4.25), (2.2, 4.42), (2.85, 4.28), (3.5, 4.45)]):
        snowflake(ax, sx, sy, r=0.07 if k % 2 else 0.055)               # 겨울
    ax.set_title("겨울: 초원이 꽁꽁 언 빙판길(미끄러움)", pad=8)
    ax.text(2, -0.42, "같은 길(흐린 화살표)인데 한 걸음이 세 갈래로 퍼진다", ha="center", fontsize=10.5, color=INK)
    ax.text(2, -0.88, f"100판에 {100 * rates['spring_plan_slip']:.2f}판 성공", ha="center", fontsize=12.5,
            color=INK, weight="bold")
    fig.suptitle("같은 길, 다른 결과", fontsize=14, color=INK, y=0.99)
    save(fig, "fig01_winter_meadow.png")


# ------------------------------------------------------------------ 그림 2: 전이 확률
def fig02_transition_fan():
    """9번 칸에서 네 행동을 고를 때 다음 칸의 확률. 위: 봄 초원길(미끄럽지 않음), 아래: 겨울 빙판길(미끄러움)."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.0), gridspec_kw={"wspace": 0.06, "hspace": 0.16})
    local = [4, 5, 6, 8, 9, 10, 12, 13, 14]
    for row, (env, meadow, tag) in enumerate([(FLAT, True, "봄 초원길(미끄럽지 않음)"), (SLIP, False, "겨울 빙판길(미끄러움)")]):
        for col, a in enumerate((LEFT, DOWN, RIGHT, UP)):
            ax = axes[row, col]
            ax.set_xlim(-0.05, 3.05)
            ax.set_ylim(-0.45, 3.05)
            ax.set_aspect("equal")
            ax.axis("off")
            draw_lake(ax, x0=0.0, y0=0.0, size=1.0, names=False, fs_letter=13, meadow=meadow, only=local, letters="HG")
            # 1~3행이 그림의 y 0~3에, 0~2열이 x 0~3에 온다
            cx, cy = center(9)
            walker(ax, (cx, cy), r=0.12)
            for p, s2, r, done in env.P[9][a]:
                tx, ty = center(s2)
                hole = CELLS[s2] == "H"
                d = (tx - cx, ty - cy)
                start = (cx + 0.15 * d[0], cy + 0.15 * d[1])
                end = (cx + 0.88 * d[0], cy + 0.88 * d[1])
                intended = env._move(9, a) == s2
                col_ = DANGER if hole else AGENT
                arrow(ax, start, end, color=col_, lw=2.6 if intended else 2.0, ms=16,
                      ls="-" if intended else (0, (4, 2)), zorder=6)
                lab = "1" if p > 0.99 else "1/3"
                lx, ly = cx + 0.7 * d[0] + 0.22 * (d[1] != 0), cy + 0.7 * d[1] - 0.22 * (d[0] != 0)
                ax.text(lx, ly, lab, ha="center", va="center", fontsize=10.5, weight="bold", zorder=7,
                        color=INK, bbox=dict(boxstyle="round,pad=0.12", fc=DANGER_LIGHT if hole else "white",
                                             ec=DANGER if hole else AGENT, lw=0.8))
            if row == 0:
                ax.set_title(f"9번 칸에서 '{ACTIONS[a]}'", fontsize=12, pad=6)
            outs = ", ".join(f"{s2}번" + (("(구덩이)" if meadow else "(구멍)") if CELLS[s2] == "H" else "")
                             for _, s2, _, _ in sorted(env.P[9][a], key=lambda o: o[1]))
            ax.text(1.5, -0.12, f"다음 칸: {outs}", ha="center", va="top", fontsize=9.5, color=INK_2)
        axes[row, 0].text(-0.25, 1.5, tag, ha="right", va="center", fontsize=12, color=INK, rotation=90,
                          weight="bold")
    handles = [Line2D([0], [0], color=AGENT, lw=2.4, label="고른 방향"),
               Line2D([0], [0], color=AGENT, lw=2, ls=(0, (4, 2)), label="양옆으로 미끄러짐"),
               Line2D([0], [0], color=DANGER, lw=2, label="구덩이·구멍으로 가는 갈래(주황)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, -0.035, "봄 초원길은 갈래가 하나(확률 1), 겨울 빙판길은 셋(1/3씩)이다. 고른 방향의 정반대로는 가지 않는다",
             ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig02_transition_fan.png")


# ------------------------------------------------------------------ 그림 3: 주사위로 한 판
def fig03_dice_episode():
    rows, end = dice_walk(DICE_GAME)
    fig = plt.figure(figsize=(13.2, 6.4))
    ax = fig.add_axes([0.0, 0.06, 0.42, 0.86])
    lake_axes(ax)
    draw_lake(ax, names=False, fs_letter=13, letters="HG")
    plan_arrows(ax, SPRING_PLAN, color=AGENT_MID, lw=1.4, ms=10, alpha=0.45)
    draw_path(ax, [(s, a, real, s2) for _, s, a, _, real, s2 in rows])
    walker(ax, (0.8, 3.2), r=0.1)
    ax.set_title(f"봄에 익힌 길(흐린 화살표)대로 빙판을 걸은 한 판: {len(rows)}걸음 만에 {end}번 구멍", fontsize=11.5, pad=6)

    a2 = fig.add_axes([0.45, 0.06, 0.55, 0.86])
    a2.set_xlim(0, 10)
    n = len(rows)
    a2.set_ylim(-0.2, n + 1.0)
    w_in, h_in = 0.55 * 13.2, 0.86 * 6.4                     # 축의 가로·세로(인치)
    die_sx = 0.6 * (h_in / (n + 1.2)) * (10 / w_in)          # 화면에서 정사각형이 되는 주사위 너비
    a2.axis("off")
    heads = [(0.35, "t"), (1.35, "지금 칸"), (2.85, "계획"), (4.15, "주사위"), (5.95, "실제로 간 방향"), (8.4, "다음 칸")]
    for x, h in heads:
        a2.text(x, n + 0.5, h, ha="center", va="center", fontsize=11, color=INK_2, weight="bold")
    a2.plot([0, 10], [n + 0.12, n + 0.12], color="#d0d0d0", lw=1)
    for i, (t, s, a, d, real, s2) in enumerate(rows):
        y = n - 1 - i + 0.5
        slipped = real != a
        stay = s2 == s
        if i % 2 == 0:
            a2.add_patch(Rectangle((0, y - 0.5), 10, 1, fc="#f7f7f7", ec="none", zorder=0))
        a2.text(0.35, y, str(t), ha="center", va="center", fontsize=11, color=INK)
        a2.text(1.35, y, str(s), ha="center", va="center", fontsize=11, color=INK)
        a2.text(2.85, y, ACTIONS[a], ha="center", va="center", fontsize=11, color=AGENT)
        draw_die(a2, 4.15 - die_sx / 2, y - 0.3, d, size=0.6, sx=die_sx)
        kind = "고른 대로" if not slipped else ("왼손 쪽으로 미끄러짐" if DICE_TURN[d] == 1 else "오른손 쪽으로 미끄러짐")
        a2.text(5.95, y + 0.14, ACTIONS[real], ha="center", va="center", fontsize=11,
                color=DANGER if slipped else AGENT, weight="bold")
        a2.text(5.95, y - 0.22, kind, ha="center", va="center", fontsize=8.5, color=INK_2)
        nxt = f"{s2}" + (" (벽에 막혀 제자리)" if stay else "") + (" 구멍!" if CELLS[s2] == "H" else "")
        a2.text(8.4, y, nxt, ha="center", va="center", fontsize=10.5 if not stay else 9.5,
                color=DANGER if CELLS[s2] == "H" else INK, weight="bold" if CELLS[s2] == "H" else "normal")
    a2.text(5, -0.15, "주사위 1·2: 고른 방향   3·4: 고른 방향을 바라볼 때 왼손 쪽   5·6: 오른손 쪽", ha="center",
            va="center", fontsize=10, color=INK_2)
    handles = [Line2D([0], [0], color=AGENT, lw=2, label="고른 대로 감"),
               Line2D([0], [0], color=DANGER, lw=2, ls=(0, (4, 2)), label="미끄러짐"),
               Line2D([0], [0], marker="o", color="white", markeredgecolor=DANGER, markersize=10,
                      label="벽에 막혀 제자리")]
    fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.02, -0.01))
    save(fig, "fig03_dice_episode.png")


# ------------------------------------------------------------------ 그림 4: 리턴의 분포와 기댓값
def fig04_return_distribution():
    probs = probs_of(SPRING_PLAN)
    goal = arrival_distribution(SLIP, probs)            # L걸음에 목표에 닿을 확률
    L = np.arange(1, 101)
    G = GAMMA ** (L - 1)
    p_fail = 1 - goal.sum()
    mean = (goal * G).sum()
    v_pi = policy_evaluation(SLIP, probs, GAMMA)[0]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), gridspec_kw={"wspace": 0.32, "width_ratios": [0.8, 1.25, 1.25]})
    ax = axes[0]
    ax.bar([GAMMA ** 5], [100], width=0.06, color=REWARD)
    ax.text(GAMMA ** 5, 102, f"{GAMMA ** 5:.3f}\n(6걸음 성공)", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("확률(%)")
    ax.set_xlabel("한 판의 리턴 $G_0$ ($\\gamma$ = 0.99)")
    ax.set_title("(가) 봄 초원길: 리턴이 늘 같다", loc="left", fontsize=11)
    style_axes(ax)

    ax = axes[1]
    edges = np.linspace(0, 1, 41)
    idx = np.clip(np.digitize(G, edges) - 1, 0, 39)
    h = np.zeros(40)
    for i, p in zip(idx, goal):
        h[i] += p
    centers = (edges[:-1] + edges[1:]) / 2
    top = 1.6
    ax.bar(centers, 100 * h, width=0.024, color=REWARD, label="성공한 판")
    ax.bar([0.0], [top * 0.97], width=0.024, color=DANGER, label="구멍에 빠진 판")
    ax.annotate(f"리턴 0: {100 * p_fail:.1f}%\n(막대를 잘라서 그림)", xy=(0.015, top * 0.9), xytext=(0.12, top * 0.9),
                ha="left", va="center", fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.0))
    ax.axvline(mean, color=BLUE, lw=1.8, ls="--")
    ax.text(mean + 0.02, top * 0.55, f"기댓값 = {mean:.3f}", ha="left", va="center", fontsize=10.5, color=BLUE,
            weight="bold")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, top)
    ax.set_xlabel("한 판의 리턴 $G_0$ ($\\gamma$ = 0.99)")
    ax.set_ylabel("확률(%)")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("(나) 겨울 빙판길, 같은 길: 리턴이 판마다 다르다", loc="left", fontsize=11)
    style_axes(ax)

    ax = axes[2]
    for k, seed in enumerate((7, 8, 9)):
        env, rng = FrozenLake(slippery=True, seed=seed), np.random.default_rng(seed)
        g = np.array([returns_of(run_episode(env, spring_policy, rng), GAMMA)[0] for _ in range(20_000)])
        run = np.cumsum(g) / np.arange(1, len(g) + 1)
        ax.plot(np.arange(1, len(g) + 1), run, color=[AGENT, AGENT_MID, "#b9acf2"][k], lw=1.4)
    ax.axhline(v_pi, color=BLUE, lw=1.8, ls="--")
    ax.text(25_000, v_pi, f"기댓값\n{v_pi:.3f}", ha="left", va="center", fontsize=10, color=BLUE, weight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1, 20_000)
    ax.set_ylim(0, 0.2)
    ax.set_xlabel("걸어 본 판 수(로그 눈금)")
    ax.set_ylabel("그때까지 리턴의 평균")
    ax.set_title("(다) 판을 늘리면 평균이 기댓값에 다가간다", loc="left", fontsize=11)
    ax.text(15_000, 0.19, "선 하나가 씨앗 하나(3번 되풀이)", fontsize=9, color=INK_2, va="top", ha="right")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    style_axes(ax)
    save(fig, "fig04_return_distribution.png")


# ------------------------------------------------------------------ 그림 5: 벨만 백업
def fig05_bellman_backup():
    V, Q, _ = optimal()
    fig = plt.figure(figsize=(13.5, 5.8))
    ax = fig.add_axes([0.0, 0.05, 0.36, 0.86])
    ax.set_xlim(-0.05, 4.05)
    ax.set_ylim(-0.6, 2.05)
    ax.set_aspect("equal")
    ax.axis("off")
    local = [8, 9, 10, 12, 13, 14]
    draw_lake(ax, x0=0.0, y0=0.0, size=1.0, names=False, fs_letter=13, only=local + [11, 15], letters="HG")
    cx, cy = 1.35, 0.42                              # 13번 칸 안에서 보리가 선 자리
    walker(ax, (cx, cy), r=0.09)
    for s in local:
        if CELLS[s] in "SF" and s != 13:
            x, y = center(s)
            ax.text(x, y + 0.27, f"$V^*$ = {V[s]:.3f}", ha="center", va="center", fontsize=9.5, color=BLUE)
    ax.text(1.96, 0.66, f"$V^*$ = {V[13]:.3f}", ha="right", va="center", fontsize=9.5, color=BLUE)
    arrow(ax, (cx + 0.1, cy), (2.3, cy), color=AGENT, lw=2.6, ms=16, zorder=6)
    arrow(ax, (cx, cy + 0.1), (cx, 1.3), color=AGENT, lw=2.0, ms=15, ls=(0, (4, 2)), zorder=6)
    arrow(ax, (cx, cy - 0.1), (cx, 0.05), color=AGENT, lw=2.0, ms=13, ls=(0, (4, 2)), zorder=6)
    ax.plot([1.0, 2.0], [-0.02, -0.02], color=INK, lw=3.5)
    ax.text(1.5, -0.12, "벽: 아래로 미끄러지면 제자리", ha="center", va="top", fontsize=9.5, color=INK)
    ax.set_title("13번 칸에서 '오른쪽'을 고르면", fontsize=11.5, pad=4)

    a2 = fig.add_axes([0.38, 0.0, 0.62, 0.95])
    a2.set_xlim(0, 12)
    a2.set_ylim(0, 6.4)
    a2.set_aspect("equal")
    a2.axis("off")
    root = (6.0, 5.75)
    a2.add_patch(Circle(root, 0.22, fc="white", ec=INK, lw=1.6, zorder=4))
    a2.text(root[0] + 0.35, root[1], f"$V^*(13)$ = max = {V[13]:.3f}", ha="left", va="center", fontsize=11.5,
            color=INK, weight="bold")
    acts = [(LEFT, 1.6), (DOWN, 4.0), (RIGHT, 7.6), (UP, 10.4)]
    for a, x in acts:
        best = a == RIGHT
        a2.plot([root[0], x], [root[1] - 0.22, 4.3], color=AGENT if best else INK_3, lw=2 if best else 1.1, zorder=2)
        a2.add_patch(Circle((x, 4.2), 0.12, fc=AGENT if best else INK_3, ec="none", zorder=4))
        a2.text(x, 3.85, f"{ACTIONS[a]}\n$Q^*$ = {Q[13, a]:.3f}", ha="center", va="top", fontsize=10.5,
                color=INK if best else INK_2, weight="bold" if best else "normal")
    kids = [(14, 5.4, "14번 칸(고른 대로)"), (9, 7.6, "9번 칸(위로 미끄러짐)"), (13, 9.8, "13번 칸(아래는 벽)")]
    for s2, x, name in kids:
        a2.plot([7.6, x], [3.0, 1.85], color=AGENT, lw=1.6, zorder=2)
        a2.text((7.6 + x) / 2 + (0.18 if x >= 7.6 else -0.18), 2.45, "1/3", ha="left" if x >= 7.6 else "right",
                va="center", fontsize=10.5, color=INK, weight="bold")
        a2.add_patch(Circle((x, 1.72), 0.2, fc="white", ec=INK, lw=1.4, zorder=4))
        a2.text(x, 1.38, name, ha="center", va="top", fontsize=9.5, color=INK)
        a2.text(x, 0.98, f"0 + 0.99 × {V[s2]:.3f}", ha="center", va="top", fontsize=10, color=BLUE)
    a2.text(7.6, 0.25, f"$Q^*$(13, 오른쪽) = 0.99 × ({V[14]:.3f} + {V[9]:.3f} + {V[13]:.3f}) ÷ 3 = {Q[13, RIGHT]:.3f}",
            ha="center", va="center", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc=BLUE_LIGHT, ec=BLUE, lw=1))
    a2.text(0.3, 5.75, "칸(빈 동그라미)", ha="left", va="center", fontsize=9.5, color=INK_2)
    a2.text(0.3, 4.75, "행동(채운 점):\n행동마다 기댓값", ha="left", va="center", fontsize=9.5, color=INK_2)
    a2.text(0.3, 2.3, "미끄러짐:\n갈래마다 확률을\n곱해 더한다", ha="left", va="center", fontsize=9.5, color=INK_2)
    save(fig, "fig05_bellman_backup.png")


# ------------------------------------------------------------------ 그림 6: 가치 반복
def fig06_value_iteration():
    V, Q, sweeps = optimal()
    pi = Q.argmax(1)
    hist_s = value_iteration_history(SLIP)
    hist_f = value_iteration_history(FLAT)
    fig = plt.figure(figsize=(13.5, 5.6))
    ax = fig.add_axes([0.0, 0.04, 0.38, 0.86])
    lake_axes(ax, pad=0.05)
    draw_lake(ax, values=V, vmax=V.max(), fmt="{:.3f}", value_fs=11, value_y=0.36)
    for s in NONTERMINAL:
        x, y = center(s)
        dx, dy = VEC[int(pi[s])]
        dark = V[s] / V.max() > 0.55
        cy = y + 0.2
        arrow(ax, (x - 0.17 * dx, cy - 0.17 * dy), (x + 0.17 * dx, cy + 0.17 * dy), color="white" if dark else INK,
              lw=2.0, ms=13, zorder=6)
    ax.set_title(f"겨울 빙판길의 최적 가치 $V^*$와 최적 행동 ($\\gamma$ = 0.99)", fontsize=11.5, pad=6)
    cax = fig.add_axes([0.385, 0.12, 0.01, 0.7])
    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, V.max()))
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_edgecolor("#c8c8c8")

    a2 = fig.add_axes([0.5, 0.14, 0.48, 0.72])
    xs = np.arange(1, len(hist_s) + 1)
    a2.plot(xs, [h[0] for h in hist_s], color=AGENT, lw=2.2, label=f"겨울 빙판길: {len(hist_s)}번 훑기")
    xf = np.arange(1, len(hist_f) + 1)
    a2.plot(xf, [h[0] for h in hist_f], color=INK_2, lw=2.0, marker="o", ms=4, ls="--",
            label=f"봄 초원길: {len(hist_f)}번 훑기")
    a2.plot([len(hist_s)], [hist_s[-1][0]], "o", color=AGENT, ms=7)
    a2.annotate(f"{len(hist_s)}번째에 멈춤\n$V(S)$ = {hist_s[-1][0]:.3f}", (len(hist_s), hist_s[-1][0]),
                xytext=(120, 0.2), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1))
    a2.annotate(f"{len(hist_f)}번째에 멈춤\n$V(S)$ = {hist_f[-1][0]:.3f}", (len(hist_f), hist_f[-1][0]),
                xytext=(14, 0.8), fontsize=10, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1))
    a2.annotate("6번째 훑기: 출발 칸에\n처음 값이 닿는다", xy=(6, 0.01), xytext=(1.05, 0.3), fontsize=9.5, color=INK_2,
                arrowprops=dict(arrowstyle="-|>", color=INK_3, lw=1))
    a2.set_xscale("log")
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a2.set_xlim(0.9, 800)
    a2.set_ylim(0, 1.05)
    a2.set_xlabel("가치 반복의 훑기 횟수(로그 눈금)")
    a2.set_ylabel("출발 칸의 값 $V(S)$")
    a2.legend(frameon=False, loc="upper right", fontsize=10)
    a2.set_title("출발 칸의 값이 자리를 잡기까지 ($\\gamma$ = 0.99)", loc="left", fontsize=11.5)
    style_axes(a2, "both")
    save(fig, "fig06_value_iteration.png")


# ------------------------------------------------------------------ 그림 7: 구멍을 등지고 걷기
def fig07_back_to_the_hole():
    V, Q, _ = optimal()
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8), gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 1.3]})

    def local(ax, a, name, note):
        """4번 칸 둘레(0·1열, 0~2행)를 크게 그리고, 행동 a를 골랐을 때 갈 수 있는 세 갈래를 그린다."""
        ax.set_xlim(-0.1, 2.1)
        ax.set_ylim(-0.75, 3.35)
        ax.set_aspect("equal")
        ax.axis("off")
        draw_lake(ax, x0=0.0, y0=-1.0, size=1.0, names=False, fs_letter=13, only=[0, 1, 4, 5, 8, 9], letters="HG")
        for s2 in (0, 1):                                   # 맨 윗줄은 칸 위쪽에, 셋째 줄은 칸 아래쪽에 V*
            ax.text(s2 + 0.5, 2.74, f"$V^*$ = {V[s2]:.3f}", ha="center", va="center", fontsize=9.5, color=BLUE)
        for s2 in (8, 9):
            ax.text(s2 - 8 + 0.5, 0.2, f"$V^*$ = {V[s2]:.3f}", ha="center", va="center", fontsize=9.5, color=BLUE)
        ax.text(0.95, 1.93, f"$V^*$={V[4]:.3f}", ha="right", va="top", fontsize=8.5, color=BLUE)
        ax.add_patch(Rectangle((0.03, 1.03), 0.94, 0.94, fc="none", ec=AGENT, lw=2.5, zorder=5))
        o = (0.38, 1.5)
        ax.add_patch(Circle(o, 0.07, fc=AGENT, ec="white", lw=1, zorder=8))
        ax.plot([0.01, 0.01], [1.2, 1.8], color=INK, lw=4, zorder=6)
        terms = []
        for p, s2, rwd, done in SLIP.P[4][a]:
            hole = CELLS[s2] == "H"
            if s2 == 4:
                arrow(ax, o, (0.06, 1.5), color=AGENT, lw=2.2, ms=12, shrinkA=5, shrinkB=0, zorder=6)
                ax.text(0.18, 1.24, "벽\n1/3", ha="center", va="center", fontsize=9, color=INK, zorder=7,
                        linespacing=1.1)
            elif hole:
                arrow(ax, o, (1.32, 1.5), color=DANGER, lw=2.4, ms=14, shrinkA=5, shrinkB=0, zorder=6)
                ax.text(1.5, 1.2, "빠진다 1/3", ha="center", va="center", fontsize=10, color=INK, weight="bold",
                        zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc=DANGER_LIGHT, ec=DANGER, lw=1.0))
            else:
                up = s2 == 0
                arrow(ax, o, (o[0], 2.32 if up else 0.68), color=AGENT, lw=2.2, ms=13, shrinkA=5, shrinkB=0, zorder=6)
                ax.text(o[0] + 0.08, 2.12 if up else 0.86, "1/3", ha="left", va="center", fontsize=10, color=INK,
                        weight="bold", zorder=7)
            terms.append(0.0 if hole else V[s2])
        expr = " + ".join(f"{t:.3f}" if t else "0" for t in sorted(terms, reverse=True))
        ax.text(1.0, -0.4, f"0.99 × ({expr}) ÷ 3\n= {Q[4, a]:.3f}", ha="center", va="center", fontsize=10,
                color=INK)
        ax.text(1.0, 3.2, note, ha="center", va="center", fontsize=9.5, color=INK_2)
        ax.set_title(f"4번 칸에서 '{name}'\n$Q^*$(4, {name}) = {Q[4, a]:.3f}", fontsize=11.5, pad=4)

    local(axes[0], DOWN, "아래", "목표 쪽이지만 오른쪽이 구멍")
    local(axes[1], LEFT, "왼쪽", "구멍을 등지면 빠질 갈래가 없다")

    ax = axes[2]
    lake_axes(ax, pad=0.08, bottom=-0.95, top=4.45)
    draw_lake(ax, meadow=True, names=False, fs_letter=13, letters="HG")
    pi = Q.argmax(1)
    plan_arrows(ax, {s: int(pi[s]) for s in NONTERMINAL if s != 0}, color=AGENT, lw=1.8, ms=12)
    walker(ax, (0.62, 3.45), r=0.1)
    arrow(ax, (0.52, 3.45), (0.06, 3.45), color=AGENT, lw=2.0, ms=12, zorder=6)
    ax.add_patch(FancyArrowPatch((0.12, 3.62), (0.5, 3.66), connectionstyle="arc3,rad=-0.5", arrowstyle="-|>",
                                 mutation_scale=11, color=DANGER, lw=1.6, zorder=7))
    ax.text(0.5, 3.12, "×100", ha="center", va="center", fontsize=9.5, color=DANGER, weight="bold", zorder=7)
    ax.plot([0.0, 0.0], [3.1, 3.9], color=INK, lw=4, zorder=6)
    ax.text(2.0, -0.35, "출발 칸의 '왼쪽'은 벽에 막혀 늘 제자리", ha="center", fontsize=10, color=INK)
    ax.text(2.0, -0.75, "100걸음 뒤 잘린다: 성공률 0%", ha="center", fontsize=11, color=INK, weight="bold")
    ax.set_title("거꾸로, 겨울의 최적 정책을\n봄 초원길에서 쓰면", fontsize=11.5, pad=4)
    save(fig, "fig07_back_to_the_hole.png")


# ------------------------------------------------------------------ 그림 8: 할인율
def fig08_discount(rates):
    pols = {g: optimal(g) for g in (0.9, 0.99, 0.9999)}
    fig = plt.figure(figsize=(13, 5.2))
    ax = fig.add_axes([0.0, 0.05, 0.36, 0.85])
    lake_axes(ax, pad=0.05, bottom=-0.6)
    draw_lake(ax, names=False, fs_letter=13, letters="HG")
    pi = pols[0.99][1].argmax(1)
    plan_arrows(ax, {s: int(pi[s]) for s in NONTERMINAL if s != 2}, color=AGENT, lw=1.8, ms=12, alpha=0.55)
    x, y = center(2)
    arrow(ax, (x + 0.22, y - 0.3), (x + 0.22, y + 0.36), color=AGENT, lw=2.6, ms=15, zorder=6)
    ax.text(x + 0.12, y + 0.14, "$\\gamma$=0.99", ha="right", va="center", fontsize=8.5, color=AGENT, weight="bold",
            zorder=7)
    arrow(ax, (x + 0.12, y - 0.22), (x - 0.42, y - 0.22), color=DANGER, lw=2.6, ms=15, zorder=6)
    ax.text(x - 0.12, y - 0.06, "$\\gamma$=0.9", ha="center", va="center", fontsize=8.5, color=DANGER, weight="bold",
            zorder=7)
    ax.add_patch(Rectangle((2.03, 3.03), 0.94, 0.94, fc="none", ec=DANGER, lw=2.2, zorder=5))
    ax.text(2.5, 4.27, "2번 칸: $\\gamma$ = 0.99는 '위', $\\gamma$ = 0.9는 '왼쪽'", ha="center", fontsize=10, color=INK)
    ax.text(2.0, -0.35, "나머지 칸의 행동은 세 할인율 모두 같다", ha="center", fontsize=10, color=INK_2)
    ax.set_ylim(-0.6, 4.5)

    a2 = fig.add_axes([0.46, 0.14, 0.52, 0.72])
    gs = [0.9, 0.99, 0.9999]
    vS = [pols[g][0][0] for g in gs]
    sr = [rates["opt_0.9_slip"], rates["opt_0.99_slip"], rates["opt_0.9999_slip"]]
    xs = np.arange(3)
    w = 0.36
    b1 = a2.bar(xs - w / 2, vS, w, color=BLUE, label="출발 칸의 가치 $V^*(S)$")
    b2 = a2.bar(xs + w / 2, sr, w, color=REWARD, label="성공률(100,000판)")
    for rect, v in zip(b1, vS):
        a2.text(rect.get_x() + w / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=10.5, color=INK)
    for rect, v in zip(b2, sr):
        a2.text(rect.get_x() + w / 2, v + 0.02, f"{100 * v:.1f}%", ha="center", va="bottom", fontsize=10.5,
                color=INK, weight="bold")
    a2.set_xticks(xs)
    a2.set_xticklabels([f"$\\gamma$ = {g}\n({pols[g][2]}번 훑기)" for g in gs])
    a2.set_ylim(0, 1.0)
    a2.legend(frameon=False, loc="upper left", fontsize=10, ncol=2)
    a2.set_title("가치는 열 배 넘게 달라지는데, 성공률은 1%p 남짓", loc="left", fontsize=11.5)
    style_axes(a2)
    save(fig, "fig08_discount.png")


# ------------------------------------------------------------------ 그림 9: 덮어쓰기와 평균 내기
def fig09_overwrite_vs_average():
    res, Qs = one_cell_updates()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, alpha in zip(axes, (1.0, 0.1)):
        q, _ = res[alpha]
        n = len(q[DOWN]) - 1
        x = np.arange(0, n + 1)
        qd, ql = np.array(q[DOWN]), np.array(q[LEFT])
        down_wins = qd[1:] > ql[1:]
        for k in np.flatnonzero(down_wins):           # q[k + 1]은 x = k + 1부터 k + 2까지 그려진다
            ax.axvspan(k + 1, k + 2, color=DANGER_LIGHT, lw=0, zorder=0)
        ax.step(x, ql, where="post", color=AGENT, lw=2.0, label="Q(4, 왼쪽)")
        ax.step(x, qd, where="post", color=DANGER, lw=2.0, label="Q(4, 아래)")
        ax.hlines(Qs[4, LEFT], 0, n + 1, color=AGENT, lw=1, ls=":")
        ax.hlines(Qs[4, DOWN], 0, n + 1, color=DANGER, lw=1, ls=":")
        ax.text(n + 1.5, Qs[4, LEFT], f"$Q^*$\n{Qs[4, LEFT]:.3f}", va="center", fontsize=9.5, color=AGENT)
        ax.text(n + 1.5, Qs[4, DOWN], f"$Q^*$\n{Qs[4, DOWN]:.3f}", va="center", fontsize=9.5, color=DANGER)
        share = down_wins.mean()
        name = "덮어쓰기" if alpha == 1 else "평균 내기"
        ax.set_title(f"$\\alpha$ = {alpha:g} ({name}): '아래'가 1등인 때 {100 * share:.0f}%", loc="left", fontsize=11.5)
        ax.set_xlim(0, n + 8)
        ax.set_ylim(-0.03, 0.72)
        ax.set_xlabel("4번 칸에서 두 행동을 각각 해 본 횟수")
        style_axes(ax)
    axes[0].set_ylabel("점수표에 적힌 Q 값")
    axes[1].legend(frameon=False, loc="lower right", fontsize=10.5, ncol=2)
    fig.text(0.5, -0.06, "주황 바탕: 점수표에서 '아래'의 값이 '왼쪽'보다 커서 탐욕 정책이 구멍 옆 '아래'를 고르는 때. "
             "점선은 정답 $Q^*$. 다음 칸의 가치는 $V^*$로 고정했다", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig09_overwrite_vs_average.png")


# ------------------------------------------------------------------ 그림 10: 학습 곡선
def fig10_learning_curves(slow):
    """겨울 빙판길에서 1만 판 동안의 학습 곡선. 위 줄은 한 번의 결과를 믿는 두 방법(가장 좋은 기록, 덮어쓰기),
    아래 줄은 평균을 내는 두 방법(Q-학습 α = 0.1, 몬테카를로)."""
    best = slow["rates"]["opt_0.99_slip"]
    spring = slow["rates"]["spring_plan_slip"]
    fig, axes2 = plt.subplots(2, 2, figsize=(12.5, 8.4), sharey=True, sharex=True,
                              gridspec_kw={"wspace": 0.08, "hspace": 0.22})
    axes = axes2.ravel()
    spec = [("emax", "가장 좋은 기록 (1.2에서 보리가 쓴 규칙)", DANGER),
            ("q_alpha1", "Q-학습, $\\alpha$ = 1 (덮어쓰기)", DANGER),
            ("q", "Q-학습, $\\alpha$ = 0.1 (평균 내기)", AGENT),
            ("mc", "몬테카를로 (1/N 평균)", AGENT_MID)]
    for ax, (name, title, col) in zip(axes, spec):
        x, c = curves_of(slow, name)
        for s in SEEDS:
            ax.plot(x, c[s], color=col, lw=0.9, alpha=0.45, marker="o", ms=2)
        ax.plot(x, c.mean(0), color=col, lw=2.6)
        ax.axhline(best, color=REWARD, ls="--", lw=1.5)
        ax.axhline(spring, color=INK_3, ls=":", lw=1.5)
        at = dict((int(e), i) for i, e in enumerate(x))
        fin = c[:, at[10_000]]
        ax.text(9_900, 0.93, f"1만 판 뒤 평균 {100 * fin.mean():.1f}%\n씨앗마다 {100 * fin.min():.1f}~{100 * fin.max():.1f}%",
                ha="right", va="top", fontsize=10, color=INK, weight="bold")
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_xlim(0, 10_300)
        ax.set_ylim(0, 0.95)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
        style_axes(ax)
    for ax in axes2[1]:
        ax.set_xlabel("학습한 판 수")
    for ax in axes2[:, 0]:
        ax.set_ylabel("탐욕 정책의 성공률(1,000판으로 잼)")
    axes[0].text(300, best + 0.015, f"가치 반복(지도를 앎) {100 * best:.1f}%", fontsize=9.5, color=INK, va="bottom")
    axes[2].text(9_900, spring + 0.02, f"봄에 익힌 6걸음 길 {100 * spring:.2f}%", fontsize=9.5, color=INK_2,
                 va="bottom", ha="right")
    fig.text(0.5, 0.94, "위: 한 번의 결과를 믿는 두 방법   아래: 평균을 내는 두 방법", ha="center", fontsize=11.5,
             color=INK, weight="bold")
    fig.text(0.5, 0.0, "가는 선: 씨앗 하나, 굵은 선: 씨앗 5개 평균. 500판마다 탐험 없이(탐욕 정책으로) 1,000판을 걸어 성공률을 쟀다",
             ha="center", fontsize=10, color=INK_2)
    save(fig, "fig10_learning_curves.png")


# ------------------------------------------------------------------ 본문의 숫자
def print_numbers(slow):
    np.set_printoptions(precision=4, suppress=True)
    r = slow["rates"]
    print("== 성공률(100,000판). 무작위는 씨앗 1, 나머지는 씨앗 2 (slow_results.json)")
    for k, v in r.items():
        print(f"   {k}: {v}")
    probs_y = probs_of(SPRING_PLAN)
    print("== 봄에 익힌 길(①번 길 + 길 밖은 봄의 최적 방향)")
    Vd, Qd, swd = value_iteration(FLAT, 0.9)
    print("   봄 초원길 Q*(γ=0.9)의 argmax와 같은가:",
          all(Qd[s, a] >= Qd[s].max() - 1e-12 for s, a in SPRING_PLAN.items()))
    print("   ③번 길로 익혔을 때 겨울의 정확한 성공 확률:", round(arrival_distribution(SLIP, probs_of(SPRING_PLAN_3)).sum(), 5),
          "/ 출발 칸의 '아래'와 '오른쪽'의 갈래가 같은가:",
          sorted((p, s2) for p, s2, _, _ in SLIP.P[0][DOWN]) == sorted((p, s2) for p, s2, _, _ in SLIP.P[0][RIGHT]))
    goal = arrival_distribution(SLIP, probs_y)
    hole = arrival_distribution(SLIP, probs_y, target="H")
    print(f"   겨울 빙판길, 정확한 값(100걸음): 성공 {goal.sum():.5f}, 구멍 {hole.sum():.5f}, "
          f"잘림 {1 - goal.sum() - hole.sum():.2e}")
    print(f"   6걸음 만에 성공 {goal[5]:.5f}, 한 번도 안 미끄러지고 기준 길 그대로 (1/3)^6 = {(1 / 3) ** 6:.5f}")
    print(f"   구멍에 빠진 걸음 수: 2걸음 {hole[1]:.4f}, 3걸음 이내 {hole[:3].sum():.4f}, 5걸음 이내 {hole[:5].sum():.4f}")
    L = np.arange(1, 101)
    print(f"   리턴(γ=0.99)의 기댓값: 분포로 {(goal * GAMMA ** (L - 1)).sum():.4f}, policy_evaluation으로 "
          f"{policy_evaluation(SLIP, probs_y, GAMMA)[0]:.4f}")
    print("   그 V^π(γ=0.99)\n", policy_evaluation(SLIP, probs_y, GAMMA).reshape(4, 4))
    print("== 주사위로 한 판:", DICE_GAME)
    rows, end = dice_walk(DICE_GAME)
    for t, s, a, d, real, s2 in rows:
        print(f"   t={t} 칸 {s} 계획 {ACTIONS[a]} 주사위 {d} → {ACTIONS[real]} → {s2}")
    for k, dice in DICE_EXERCISE.items():
        rows, end = dice_walk(dice)
        print(f"   직접 계산해 보기 2({k}) {dice}:", [s for _, s, *_ in rows] + [end],
              "리턴(γ=0.9) =", round(0.9 ** (len(rows) - 1), 5) if end == 15 else 0)
    print("== 가치 반복")
    for g in (0.9, 0.99, 0.9999):
        V, Q, sw = value_iteration(SLIP, g)
        print(f"   γ={g}: 훑기 {sw}, V*(S) {V[0]:.4f},",
              [ACTIONS[a] if CELLS[s] in "SF" else "·" for s, a in enumerate(Q.argmax(1))])
        pg = arrival_distribution(SLIP, np.eye(4)[Q.argmax(1)])
        ph = arrival_distribution(SLIP, np.eye(4)[Q.argmax(1)], target="H")
        med = L[np.searchsorted(np.cumsum(pg) / pg.sum(), 0.5)]
        print(f"      정확한 성공 {pg.sum():.4f}, 구멍 {ph.sum():.4f}, 잘림 {1 - pg.sum() - ph.sum():.4f}, "
              f"성공한 판의 걸음 수 중앙값 {med}, 평균 {(L * pg).sum() / pg.sum():.1f}")
    print("   봄 초원길(γ=0.99): 훑기", value_iteration(FLAT, 0.99)[2], "/ (γ=0.9):", value_iteration(FLAT, 0.9)[2])
    V, Q, _ = optimal()
    print("   V*(γ=0.99)\n", V.reshape(4, 4).round(3))
    for s in (0, 4, 13, 14, 2, 6):
        print(f"   Q*({s}, ·) =", dict(zip(ACTIONS, Q[s].round(4))))
    print(f"   손계산 Q*(13, 오른쪽) = 0.99 × ({V[14]:.3f} + {V[9]:.3f} + {V[13]:.3f})/3 = "
          f"{GAMMA * (V[14] + V[9] + V[13]) / 3:.4f}")
    hist = value_iteration_history(SLIP)
    for k in (1, 2, 3, 6, 20, 100):
        print(f"   {k}번째 훑기 V(S) = {hist[k - 1][0]:.4f}, V(14) = {hist[k - 1][14]:.4f}")
    last_bad = max([k for k, Vk in enumerate(hist, 1)
                    if any(Q[s, q_from_v(SLIP, Vk, GAMMA)[s].argmax()] < Q[s].max() - 1e-9 for s in NONTERMINAL)] or [0])
    print("   탐욕 정책이 최적이 된 훑기:", last_bad + 1)
    print("== 할인율 γ=0.9, 0.99의 Q*(2, ·)")
    for g in (0.9, 0.99):
        print("  ", g, dict(zip(ACTIONS, value_iteration(SLIP, g)[1][2].round(4))))
    print("== 4번 칸 손계산(직접 계산해 보기 6): Q(4,아래) = 0.380, α=0.1, 구멍 →",
          round(0.380 + 0.1 * (0 - 0.380), 4), "/ 8번 칸 → 목표", round(GAMMA * V[8], 3))
    res, _ = one_cell_updates()
    for alpha in (1.0, 0.1):
        q, draws = res[alpha]
        print(f"   α={alpha}: '아래' 결과 {draws[DOWN][:6]}, Q {np.round(q[DOWN][:7], 3)}; '왼쪽' Q {np.round(q[LEFT][:7], 3)}")
        qd, ql = np.array(q[DOWN][1:]), np.array(q[LEFT][1:])
        print(f"      '아래'가 1등인 비율 {np.mean(qd > ql):.3f}, 마지막 20번의 '아래' 평균 {qd[-20:].mean():.3f} "
              f"(범위 {qd[-20:].min():.3f}~{qd[-20:].max():.3f})")
    print("== 해 보며 배우기(1만 판, 씨앗 5개)")
    for name in LEARNERS:
        x, c = curves_of(slow, name)
        at = dict((int(e), i) for i, e in enumerate(x))
        for n in (1000, 2000, 5000, 10_000):
            v = c[:, at[n]]
            print(f"   {name} {n}판: 평균 {v.mean():.4f}, 씨앗마다 {np.round(v, 3)}")
        for s in SEEDS:
            Qs = np.array(slow["runs"][f"{name}/{s}"]["Q"])
            wrong = [(c_, ACTIONS[int(Qs[c_].argmax())]) for c_ in NONTERMINAL if Q[c_, Qs[c_].argmax()] < Q[c_].max() - 1e-9]
            print(f"      씨앗 {s}: 출발 칸 max Q {Qs[0].max():.3f}, 최적과 다른 칸 {wrong}")
    print("== 가장 좋은 기록이 1만 판 뒤 적어 둔 점수(씨앗 0~4)와 겨울의 참값 Q*(γ=0.99)")
    for c_ in (0, 4, 10):
        for s in SEEDS:
            Qs = np.array(slow["runs"][f"emax/{s}"]["Q"])
            ties = [ACTIONS[a] for a in np.flatnonzero(Qs[c_] == Qs[c_].max())]
            print(f"   {c_}번 칸, 씨앗 {s}: 기록 {np.round(Qs[c_], 3)} (가장 큰 방향 {ties})")
        print(f"   {c_}번 칸의 참값 Q*: {np.round(Q[c_], 3)}")
    Vd99 = value_iteration(FLAT, 0.99)[0]
    print("   봄 초원길의 최적 가치(γ=0.99) 0, 4, 10번 칸:", np.round(Vd99[[0, 4, 10]], 3))
    rows, end = dice_walk(DICE_EXERCISE["가"])
    G = 0.9 ** np.arange(len(rows) - 1, -1, -1)
    print("   직접 계산해 보기 2(가)의 판을 가장 좋은 기록으로 적으면(γ=0.9):",
          [(s, ACTIONS[a], round(g, 4)) for (_, s, a, _, _, _), g in zip(rows, G)])
    print("== 무작위 정책: 정확한 값(100걸음)")
    rnd = np.full((16, 4), 0.25)
    print("   겨울 빙판길", arrival_distribution(SLIP, rnd).sum(), "/ 봄 초원길", arrival_distribution(FLAT, rnd).sum())
    Pn = lambda env: np.einsum("sa,sat->st", rnd, np.array([[[sum(p for p, s2, _, _ in env.P[s][a] if s2 == t)  # noqa: E731
                                                              for t in range(16)] for a in range(4)] for s in range(16)]))
    print("   두 길의 '칸에서 칸으로' 확률표가 같은가:", np.allclose(Pn(SLIP), Pn(FLAT)))


def main():
    recompute = "--recompute" in sys.argv
    slow = slow_results(recompute)
    if "--numbers" in sys.argv:
        print_numbers(slow)
        return
    rates = slow["rates"]
    fig01_winter_meadow(rates)
    fig02_transition_fan()
    fig03_dice_episode()
    fig04_return_distribution()
    fig05_bellman_backup()
    fig06_value_iteration()
    fig07_back_to_the_hole()
    fig08_discount(rates)
    fig09_overwrite_vs_average()
    fig10_learning_curves(slow)


if __name__ == "__main__":
    main()
