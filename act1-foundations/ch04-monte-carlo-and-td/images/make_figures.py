"""1.4 README의 그림과 숫자를 만드는 스크립트(봄날의 초원길, 결정론적 환경).

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py            # 그림 11장(CPU 4개로 1분 안팎)
    python act1-foundations/ch04-monte-carlo-and-td/images/make_figures.py numbers    # 본문의 숫자(2분 안팎)

숫자는 모두 rlstudy의 함수로 계산합니다. 초원길은 rlstudy.meadow.Meadow()이고, 이것은
rlstudy.frozenlake.FrozenLake(slippery=False)와 같은 환경입니다. 1.2의 이야기 판(씨앗 520)은 rlstudy.meadow의
walk·random_choice·discounted_returns로, 그 밖의 학습과 계산은 rlstudy.frozenlake의 run_episode, random_policy,
returns_of, mc_episode, q_learning_episode, episodic_max_episode(1.2의 '가장 좋은 기록'), train, episodes_to_solve,
value_iteration, policy_evaluation, q_from_v로 합니다. 씨앗을 고정했으므로 다시 실행해도 같은 값이 나옵니다.
손계산과 손계산을 확인하는 그림은 1.2의 이야기처럼 γ = 0.9, '몇 판 만에 길을 익히나' 실험은 1.5의 빙판길과 같은
γ = 0.99입니다. 색은 STYLE_GUIDE.md 6절의 색표를 따르고, 초원 칸은 연한 풀색(#e6f4d7)에 풀잎 무늬, 구덩이는 짙은
갈색(#5b4636)입니다. 점수표(Q 표) 그림은 1.2의 점수표처럼 칸마다 네 방향 화살표와 그 옆의 값을 적습니다.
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

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.frozenlake import (MAP_4x4, METHODS, episodes_to_solve, greedy_from_q,  # noqa: E402
                                policy_evaluation, q_from_v, q_learning_episode, random_policy, returns_of,
                                run_episode, train, value_iteration)
from rlstudy.meadow import ARROWS, Meadow, discounted_returns, random_choice  # noqa: E402
from rlstudy.meadow import walk as meadow_walk  # noqa: E402

INK, INK_2, INK_3 = "#191919", "#666666", "#9a9a9a"
NEUTRAL_FILL = "#efefef"
DATA, DATA_MID, DATA_LIGHT, DATA_SOFT = "#6a4ce2", "#9a85ec", "#b9acf2", "#e4ddfb"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
BLUE, BLUE_SOFT = "#0e3d7e", "#dce6f3"
MEADOW, GRASS, PIT = "#e6f4d7", "#a9cf8e", "#5b4636"
CELL_FILL = {"S": NEUTRAL_FILL, "F": MEADOW, "H": PIT, "G": GOOD}
CELL_NAME = {"S": "출발", "F": "풀밭", "H": "구덩이", "G": "주인"}
VALUE_CMAP = LinearSegmentedColormap.from_list("value", ["#ffffff", "#0e3d7e"])
VEC = {0: (-1, 0), 1: (0, -1), 2: (1, 0), 3: (0, 1)}  # 행동 → 그림 좌표의 방향(위가 +y)
WOOD = "#8a6a4a"  # 산책 일지(나무색 테두리)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

GAMMA_HAND = 0.9                       # 손계산(0.9의 거듭제곱, 1.2의 이야기와 같음)
GAMMA = 0.99                           # '몇 판 만에 길을 익히나' 실험(1.5와 같음)
CELLS = "".join(MAP_4x4)
BASE_PATH = [0, 4, 8, 9, 13, 14, 15]   # 6걸음 최단 길 가운데 하나(↓↓→↓→→)
BASE_ACTIONS = [1, 1, 2, 1, 2, 2]
STORY_SEED = 520                       # 1.2의 이야기: 무작위로 걷다 30번째 판에 처음 주인에게 닿는다
WALK_SEEDS = {"A": 68, "B": 5211, "C": 3932}   # 몬테카를로 예측을 손으로 해 보는 무작위 세 판
PRED_SEED = 0                          # 무작위로 많이 걸어 평균 내기
REAL_SEED = 4                          # Q 표가 채워지는 실제 학습(α = 1, γ = 0.9, ε = 0.1)
SOLVE_RUNS = 200                       # '몇 판 만에'를 되풀이한 횟수


def det_env(seed=0, **kw):
    """봄날의 초원길(= FrozenLake(slippery=False))."""
    return Meadow(seed=seed, **kw)


def cell_name(s):
    return "출발 칸" if s == 0 else f"{s}번 칸"


# ------------------------------------------------------------------ 계산
def story_first_success(seed=STORY_SEED):
    """1.2의 이야기: 무작위로 걷다 처음 주인에게 닿은 판. (몇 번째 판, 궤적 [(칸, 행동, 보상, 다음 칸)])."""
    rng, env = np.random.default_rng(seed), Meadow(seed=seed)
    for k in range(1, 1000):
        traj, end = meadow_walk(env, random_choice, rng)
        if end == "goal":
            return k, traj


def random_walk(seed):
    """씨앗 seed로 무작위로 걸은 한 판: (궤적 [(칸, 행동, 보상)], 지난 칸들(끝 칸 포함))."""
    traj, _ = meadow_walk(det_env(), random_choice, np.random.default_rng(seed))
    return [(s, a, r) for s, a, r, _ in traj], [s for s, _, _, _ in traj] + [traj[-1][3]]


def first_visit_returns(traj, gamma=GAMMA_HAND):
    """칸마다 그 판에서 처음 지난 걸음의 리턴: {칸: (걸음 번호 t, G_t)}."""
    out = {}
    for t, ((s, _, _), g) in enumerate(zip(traj, returns_of(traj, gamma))):
        out.setdefault(s, (t, g))
    return out


def hand_mc_table():
    """세 판의 첫 방문 리턴과 칸마다의 평균."""
    walks = {k: random_walk(sd) for k, sd in WALK_SEEDS.items()}
    fv = {k: first_visit_returns(tr) for k, (tr, _) in walks.items()}
    cells = sorted(set().union(*[set(d) for d in fv.values()]))
    avg = {s: np.mean([fv[k][s][1] for k in fv if s in fv[k]]) for s in cells}
    return walks, fv, avg


def random_value():
    """지도를 아는 우리가 벨만 방정식으로 계산한 무작위 정책의 가치(γ = 0.9)."""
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
    """6걸음 최단 길(↓↓→↓→→)을 passes번 그대로 걸었을 때 Q-학습의 표."""
    Q = np.zeros((16, 4))
    for _ in range(passes):
        for s, a, s2 in zip(BASE_PATH[:-1], BASE_ACTIONS, BASE_PATH[1:]):
            done = CELLS[s2] in "HG"
            target = float(CELLS[s2] == "G") + (0.0 if done else gamma * Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a])
    return Q


def mc_along_base():
    """6걸음 최단 길을 한 번 걸은 뒤 몬테카를로의 표(첫 방문, 평균 = 리턴 하나). 가장 좋은 기록도 같은 표가 된다."""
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
    행동 가치 Q^ε(지도로 벨만 방정식을 풀어 계산). 돌려주는 값: (Q-학습의 Q, 몬테카를로의 Q, V^ε, Q^ε)."""
    Qq, _ = train(det_env(seed), "q", episodes, seed=seed, gamma=GAMMA_HAND, alpha=1.0)
    Qm, _ = train(det_env(seed), "mc", episodes, seed=seed, gamma=GAMMA_HAND)
    probs = np.full((16, 4), 0.1 / 4)
    probs[np.arange(16), Qm.argmax(1)] += 0.9
    Ve = policy_evaluation(det_env(), probs, GAMMA_HAND)
    return Qq, Qm, Ve, q_from_v(det_env(), Ve, GAMMA_HAND)


def emax_reaches_q_star(seed=REAL_SEED, episodes=200_000):
    """1.2의 '가장 좋은 기록'(γ = 0.9, ε = 0.1)으로 배울 때 64줄이 모두 Q*와 같아지는 판."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    _, Qs = optimal_hand()
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    for ep in range(1, episodes + 1):
        METHODS["emax"](env, Q, N, rng, gamma=GAMMA_HAND)
        if np.allclose(Q, Qs, atol=1e-12):
            return ep
    return None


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


def greedy_steps(Q):
    """탐욕 정책(가장 큰 값이 하나뿐일 때)으로 출발 칸에서 걸은 걸음 수. 같은 값이 여럿이거나 닿지 못하면 None."""
    env, s, n = det_env(), 0, 0
    while CELLS[s] not in "HG" and n < 100:
        best = np.flatnonzero(Q[s] == Q[s].max())
        if len(best) > 1:
            return None
        s, n = env._move(s, int(best[0])), n + 1
    return n if CELLS[s] == "G" else None


def solve_trace(method, seed, max_episodes=2000, checks=10, **kw):
    """rlstudy.frozenlake.episodes_to_solve와 똑같은 계산(같은 난수를 같은 순서로 쓴다)을 하면서, 학습 중에 처음
    성공한 판의 번호와 그 판의 걸음 수, 길을 익힌 순간 탐욕 정책의 걸음 수도 함께 돌려준다."""
    env, rng = det_env(seed), np.random.default_rng(seed)
    Q, N = np.zeros((env.nS, env.nA)), np.zeros((env.nS, env.nA))
    first = first_len = None
    for ep in range(1, max_episodes + 1):
        traj = METHODS[method](env, Q, N, rng, **kw)
        if first is None and traj[-1][2] == 1.0:
            first, first_len = ep, len(traj)
        pol = greedy_from_q(Q)
        if all(run_episode(env, pol, rng)[-1][2] == 1.0 for _ in range(checks)):
            return ep, first, first_len, greedy_steps(Q)
    return None, first, first_len, None


def _solve_job(args):
    name, method, kw = args
    res = [solve_trace(method, s, **kw) for s in range(SOLVE_RUNS)]
    solved = np.array([r[0] for r in res], dtype=float)
    ref = [episodes_to_solve(det_env(s), method, seed=s, **kw) for s in range(SOLVE_RUNS)]
    assert np.array_equal(solved, np.array(ref, dtype=float)), "episodes_to_solve와 다르다"
    return name, solved, np.array([r[1] for r in res], float), [r[2] for r in res], [r[3] for r in res]


def solve_all():
    """'몇 판 만에 길을 익히나'(γ = 0.99, ε = 0.1): 가장 좋은 기록, 몬테카를로, Q-학습 α = 0.1, Q-학습 α = 1."""
    jobs = [("emax", "emax", {}), ("mc", "mc", {}), ("q", "q", {}), ("q1", "q", {"alpha": 1.0})]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(_solve_job, jobs))
    return {name: (solved, first, first_len, steps) for name, solved, first, first_len, steps in res}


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
    """200번 가운데, 몬테카를로가 처음 성공한 직후의 탐욕 정책(가장 큰 값 하나)이 주인에게 닿는 횟수와
    출발 칸에서 울타리 쪽 행동(←·↑)을 골라 제자리걸음하는 횟수."""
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


TUFTS = [(0.20, 0.24), (0.78, 0.30), (0.40, 0.64), (0.84, 0.80), (0.56, 0.12)]


def grass(ax, x, y, size, s):
    """초원 칸의 풀잎 무늬: 짧은 선 세 개로 된 풀포기 몇 개(칸마다 조금씩 다른 자리)."""
    k = s % 3
    for i, (u, v) in enumerate(TUFTS):
        if (i + k) % 3 == 2:
            continue
        bx, by, h = x + u * size, y + v * size, 0.075 * size
        for dx, lean in ((-0.022, -0.35), (0.0, 0.0), (0.022, 0.35)):
            ax.plot([bx + dx * size, bx + dx * size + lean * h * 0.45], [by, by + h * (0.8 if lean else 1.0)],
                    color=GRASS, lw=0.9 * min(size, 1) ** 0.3, solid_capstyle="round", zorder=1)


def draw_lake(ax, x0=0.0, y0=0.0, size=1.0, letters=True, names=True, numbers=True, fs_letter=17, fs_name=9.5,
              with_grass=True, name_corner=False, name_cells="SFHG"):
    """4×4 초원길. 칸 (r, c)는 x = x0 + c·size, y = y0 + (3 − r)·size 에 놓는다. 칸 번호는 왼쪽 위에 작게."""
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = x0 + c * size, y0 + (3 - r) * size
        ax.add_patch(Rectangle((x, y), size, size, fc=CELL_FILL[ch], ec="white", lw=2.5 * min(size, 1) ** 0.5))
        if with_grass and ch == "F":
            grass(ax, x, y, size, s)
        txt = "white" if ch in "HG" else INK
        if numbers:
            ax.text(x + 0.07 * size, y + 0.93 * size, str(s), ha="left", va="top", fontsize=8.5,
                    color="#e0d6cc" if ch == "H" else ("white" if ch == "G" else INK_2), zorder=3)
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
    """구덩이·주인 칸: 이름만 가운데에, 칸 번호는 왼쪽 위에."""
    ch = CELLS[s]
    ax.add_patch(Rectangle((x, y), 1, 1, fc=CELL_FILL[ch], ec="white", lw=2.0))
    ax.text(x + 0.5, y + 0.5, CELL_NAME[ch], ha="center", va="center", fontsize=10 if small else 11.5,
            color="white", weight="bold" if ch == "G" else "normal")
    ax.text(x + 0.07, y + 0.93, str(s), ha="left", va="top", fontsize=7.5, color="#e0d6cc" if ch == "H" else "white")


def draw_values(ax, values, vmax=1.0, fmt="{:.3f}", show=None, actions=None, value_fs=10.5, arrow_cols=None):
    """칸마다의 값을 파랑 진하기로 칠한 초원길. show[s]가 False인 칸은 '—'로 비워 둔다."""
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


def qfmt(v, short=False):
    """Q 값 글자: 손계산 그림은 0.9의 거듭제곱을 그대로(0.59049), 칸이 빽빽한 그림은 셋째 자리까지(0.590)."""
    if v == 0:
        return "0"
    if short:
        return f"{v:.3f}"
    return f"{v:.5f}".rstrip("0").rstrip(".")


# 점수표 그림: 행동마다 (화살표 방향, 글자 자리). 글자는 가로 화살표의 위, 세로 화살표의 끝에 둔다.
NUM_POS = {0: (0.23, 0.635), 1: (0.5, 0.1), 2: (0.77, 0.635), 3: (0.5, 0.9)}


def draw_qtable(ax, Q, highlight=(), fs=7.6, zeros=False, short=False):
    """점수표(Q 표) 그림(1.2의 점수표와 같은 모양): 칸마다 네 방향 화살표와 그 옆의 값. 칸에서 가장 큰 방향은
    보라로 굵게, 값이 0인 방향은 흐리게(숫자는 zeros=True일 때만). highlight의 (칸, 행동)은 숫자를 보라 테두리의
    연보라 상자로 표시한다(그 판에서 바뀐 값)."""
    lake_axes(ax)
    hl = set(highlight)
    for s, ch in enumerate(CELLS):
        r, c = divmod(s, 4)
        x, y = c, 3 - r
        if ch in "HG":
            terminal_tile(ax, s, x, y, small=True)
            continue
        ax.add_patch(Rectangle((x, y), 1, 1, fc=CELL_FILL[ch], ec="white", lw=2.0))
        ax.text(x + 0.06, y + 0.95, str(s), ha="left", va="top", fontsize=6.8, color=INK_2, zorder=3)
        best = Q[s].max()
        for a in range(4):
            v = Q[s, a]
            top = v > 0 and np.isclose(v, best)
            col = DATA if top else (INK if v > 0 else "#b3c4a4")
            dx, dy = VEC[a]
            arrow(ax, (x + 0.5 + 0.05 * dx, y + 0.5 + 0.05 * dy), (x + 0.5 + 0.33 * dx, y + 0.5 + 0.33 * dy),
                  color=col, lw=2.2 if top else (1.4 if v > 0 else 1.0), ms=10 if top else 7, zorder=4)
            if v != 0 or zeros:
                tx, ty = NUM_POS[a]
                bb = dict(boxstyle="round,pad=0.16", fc=DATA_SOFT, ec=DATA, lw=1.3) if (s, a) in hl else None
                ax.text(x + tx, y + ty, qfmt(v, short), ha="center", va="center", fontsize=fs if v else fs - 0.6,
                        color=col if v else INK_3, weight="bold" if top else "normal", zorder=6, bbox=bb)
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


def path_arrows(ax, states, color=DATA, lw=1.8, ms=11, x0=0.0, y0=0.0, size=1.0):
    """지난 칸들을 화살표로 잇는다(울타리에 막혀 제자리인 걸음은 bump로 따로 그린다)."""
    for s, s2 in zip(states[:-1], states[1:]):
        if s == s2:
            continue
        arrow(ax, center(s, x0, y0, size), center(s2, x0, y0, size), color=color, lw=lw, ms=ms, shrinkA=5,
              shrinkB=5, zorder=5)


def bump(ax, s, a, color=DATA, size=1.0, x0=0.0, y0=0.0):
    """칸 s에서 행동 a로 울타리에 막혀 제자리: 칸 가운데 조금 옆에서 울타리까지 짧은 점선, 끝에 막대."""
    cx, cy = center(s, x0, y0, size)
    dx, dy = VEC[a]
    px, py = abs(dy), abs(dx)  # 울타리와 나란한 방향(왼쪽·아래로 비킨다)
    start = (cx - 0.17 * px * size + 0.08 * dx * size, cy - 0.17 * py * size + 0.08 * dy * size)
    end = (cx - 0.17 * px * size + 0.47 * dx * size, cy - 0.17 * py * size + 0.47 * dy * size)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-[, widthB=0.55, lengthB=0.0", mutation_scale=10,
                                 color=color, lw=1.6, ls=(0, (2, 1.5)), zorder=5))


# ------------------------------------------------------------------ 그림
def fig01_walk_diary():
    """비유: 보리의 산책 일지. 몬테카를로(산책을 마친 뒤 한꺼번에) 대 Q-학습(걸으면서 한 걸음마다)."""
    fig, ax = plt.subplots(figsize=(13.6, 5.9))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(-0.45, 5.05)
    ax.set_aspect("equal")
    ax.axis("off")
    w, y0 = 0.8, 0.75

    def diary(x, width, title, foot):
        box(ax, x, 0.45, width, 3.75, fc="#fbfaf6", ec=WOOD, lw=1.3, r=0.05)
        ax.text(x + width / 2, 3.88, title, ha="center", va="center", fontsize=11, color=INK, weight="bold")
        ax.text(x + width / 2, 0.78, foot, ha="center", va="center", fontsize=8.5, color=INK_2, linespacing=1.3)

    def meadow(x0):
        draw_lake(ax, x0, y0, w, letters=False, names=False, numbers=True)
        for s in (5, 7, 11, 12):
            cx, cy = center(s, x0, y0, w)
            ax.text(cx, cy - 0.04, "구덩이", ha="center", va="center", fontsize=7.8, color="white")
        gx, gy = center(15, x0, y0, w)
        ax.text(gx, gy - 0.2, "주인", ha="center", va="center", fontsize=8.5, color="white", weight="bold")
        return gx, gy

    # 왼쪽: 몬테카를로
    x0 = 0.25
    gx, gy = meadow(x0)
    path_arrows(ax, BASE_PATH, x0=x0, y0=y0, size=w, ms=10)
    walker(ax, (gx, gy + 0.12), r=0.12)
    ax.text(x0 + 2 * w, y0 - 0.14, "다 걸었다! 돌아보며 한꺼번에 적는다", ha="center", va="top", fontsize=9.5, color=DATA,
            weight="bold")
    dx0 = 4.0
    diary(dx0, 2.72, "산책 일지: 판이 끝난 뒤", "지나온 걸음마다 '그 뒤 받은 리턴'\n(1.2는 가장 좋은 기록, 교과서는 평균)")
    G = returns_of([(s, a, float(i == 5)) for i, (s, a) in enumerate(zip(BASE_PATH[:-1], BASE_ACTIONS))],
                   GAMMA_HAND)
    for i, (s, a, g) in enumerate(zip(BASE_PATH[:-1], BASE_ACTIONS, G)):
        ax.text(dx0 + 0.25, 3.42 - 0.38 * i, f"{cell_name(s)}  {ARROWS[a]}", ha="left", va="center", fontsize=9.8,
                color=INK)
        ax.text(dx0 + 2.45, 3.42 - 0.38 * i, f"{g:.2f}", ha="right", va="center", fontsize=9.8, color=DATA,
                weight="bold")
    arrow(ax, (x0 + 4 * w + 0.05, y0 + 1.6), (dx0 - 0.06, y0 + 1.6), color=WOOD, lw=1.3, ms=11)
    ax.text(3.35, 4.75, "몬테카를로(1.2의 방법): 산책을 마친 뒤에 일지를 쓴다", ha="center", va="center", fontsize=12,
            color=INK, weight="bold")

    # 오른쪽: Q-학습
    x0 = 7.25
    meadow(x0)
    path_arrows(ax, BASE_PATH[:5], x0=x0, y0=y0, size=w, ms=10, color=DATA_LIGHT)
    c13, c14 = center(13, x0, y0, w), center(14, x0, y0, w)
    arrow(ax, c13, (c14[0] - 0.12, c14[1]), color=DATA, lw=2.6, ms=13, shrinkA=6, shrinkB=1, zorder=5)
    walker(ax, (c14[0] - 0.02, c14[1]), r=0.12)
    bx, by = c14[0] + 0.12, c14[1] + 0.26
    box(ax, bx - 0.17, by - 0.1, 0.34, 0.2, "1", fc="white", ec=WOOD, fs=8.5, lw=1.2, r=0.03)
    ax.text(x0 + 2 * w, y0 - 0.14, "14번 칸에 닿자, 14번 칸에 적힌 가장 큰 값(1)을 본다", ha="center", va="top",
            fontsize=9.5, color=WOOD, weight="bold")
    dx0 = 10.95
    diary(dx0, 2.6, "산책 일지: 걸으면서", "판이 끝나기를 기다리지 않고\n한 걸음마다 바로 고쳐 적는다")
    lines = [("13번 칸  →", INK, "bold"), ("전에 적은 값  0", INK_2, "normal"),
             ("14번 칸의 가장 큰 값 1을 보고", INK_2, "normal"), ("0 + 0.9 × 1 = 0.9", INK, "normal"),
             ("그대로 덮어쓴다(α = 1)", INK, "normal"), ("→  0.9", DATA, "bold")]
    for i, (t, col, wt) in enumerate(lines):
        ax.text(dx0 + 1.3, 3.42 - 0.38 * i, t, ha="center", va="center", fontsize=9.3, color=col, weight=wt)
    arrow(ax, (x0 + 4 * w + 0.05, y0 + 1.6), (dx0 - 0.06, y0 + 1.6), color=WOOD, lw=1.3, ms=11)
    ax.text(10.4, 4.75, "Q-학습: 걸으면서 한 걸음마다 고쳐 적는다", ha="center", va="center", fontsize=12,
            color=INK, weight="bold")
    ax.plot([6.95, 6.95], [0.05, 4.5], color="#dddddd", lw=1.0)
    ax.text(6.8, -0.25, "보리에게는 지도가 없다. 직접 걸어 보며 칸과 방향마다 '앞으로 받을 점수'(Q)를 적는다. "
            "두 그림 모두 같은 6걸음 길(0 → 4 → 8 → 9 → 13 → 14 → 15)을 걷는다. 보라 점이 보리.", ha="center", va="center", fontsize=10.2,
            color=INK)
    save(fig, "fig01_walk_diary.png")


def fig02_long_episode():
    """1.2의 이야기에서 처음 주인에게 닿은 판(12걸음). 판이 끝나야 배우는 방법과 한 걸음마다 배우는 방법:
    언제 점수를 고치고, 그때까지 무엇을 기억해야 하나."""
    k, traj = story_first_success()
    G = discounted_returns(traj, GAMMA_HAND)
    n = len(traj)
    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    ax.set_xlim(-2.75, n + 1.05)
    ax.set_ylim(-0.2, 7.6)
    ax.axis("off")
    tw, th = 0.82, 0.66

    def tiles(yc, memory, tlabels=True):
        for t, (s, a, r, s2) in enumerate(traj):
            fc = CELL_FILL[CELLS[s]]
            box(ax, t + 0.09, yc - th / 2, tw, th, f"{s} {ARROWS[a]}", fc=fc, ec="#b9c9aa", fs=11.5, r=0.08)
            if tlabels:
                ax.text(t + 0.5, yc + th / 2 + 0.1, f"t = {t}", ha="center", va="bottom", fontsize=8, color=INK_3)
            if t < n - 1:
                arrow(ax, (t + 0.91, yc), (t + 1.09, yc), color=INK_3, lw=1.0, ms=7)
            m = memory(t)
            ax.text(t + 0.5, yc - th / 2 - 0.12, f"기억 {m}", ha="center", va="top", fontsize=8,
                    color=ACCENT if m > 1 else INK_2)
        box(ax, n + 0.09, yc - th / 2, tw, th, "15\n주인", fc=GOOD, ec=GOOD, color="white", fs=9.5, weight="bold", r=0.08)
        arrow(ax, (n - 0.09, yc), (n + 0.09, yc), color=GOOD, lw=1.4, ms=8)
        ax.text(n + 0.5, yc - th / 2 - 0.12, "보상 1", ha="center", va="top", fontsize=8.5, color=GOOD, weight="bold")

    # 위: 판이 끝나야 배운다
    ya = 4.75
    ax.text(-2.65, 7.2, "판이 끝나야 배운다 — 몬테카를로(1.2에서 보리가 쓴 방법)", ha="left", va="center", fontsize=13,
            color=INK, weight="bold")
    tiles(ya, lambda t: t + 1)
    ax.text(-2.65, ya + 0.05, "걷는 동안\n점수표는\n그대로", ha="left", va="center", fontsize=9.5, color=INK_2, linespacing=1.3)
    # 판이 끝난 뒤 끝에서부터 거꾸로 적는 점수
    yg = ya + 1.25
    yl = yg + 0.5
    ax.plot([n + 0.5, n + 0.5], [ya + th / 2 + 0.05, yl], color=DATA, lw=1.5, zorder=2)
    arrow(ax, (n + 0.5, yl), (0.25, yl), color=DATA, lw=1.5, ms=13, zorder=2)
    for t, g in enumerate(G):
        ax.text(t + 0.5, yg, f"{g:.3f}", ha="center", va="center", fontsize=9.2, color=DATA, weight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=DATA, lw=0.9), zorder=4)
    ax.text(n + 0.3, yl + 0.1, "판이 끝난 뒤에야 끝에서부터 거꾸로 정산해 열두 걸음에 한꺼번에 점수를 적는다($\\gamma$ = 0.9)",
            ha="right", va="bottom", fontsize=9.5, color=DATA)

    # 아래: 한 걸음마다 배운다
    yb = 1.55
    ax.plot([-2.7, n + 1.0], [3.05, 3.05], color="#dddddd", lw=1.0)
    ax.text(-2.65, 2.75, "한 걸음마다 배운다 — 시간차 학습·Q-학습(이 장의 4~7절)", ha="left", va="center", fontsize=13,
            color=INK, weight="bold")
    tiles(yb, lambda t: 1, tlabels=False)
    ax.text(-2.65, yb + 0.05, "걸음마다\n바로\n고친다", ha="left", va="center", fontsize=9.5, color=INK_2, linespacing=1.3)
    for t in range(n):
        ax.add_patch(FancyArrowPatch((t + 1.4, yb + th / 2 + 0.04), (t + 0.6, yb + th / 2 + 0.04),
                                     connectionstyle="arc3,rad=0.5", arrowstyle="-|>", mutation_scale=8,
                                     color=BLUE, lw=1.0, zorder=3))
    ax.text(n + 0.1, yb + th / 2 + 0.55, "한 걸음 가면 곧바로, 닿은 칸에 적힌 점수를 보고 방금 떠난 칸의 점수를 고친다",
            ha="right", va="bottom", fontsize=9.5, color=BLUE)
    ax.text(-2.65, 0.2, "칸 안의 글자: 그 걸음의 칸과 방향(1.2의 이야기에서 무작위로 걷다 30번째 판에 처음 주인에게 닿은 12걸음). "
            "'기억 n': 점수를 고치기 전까지 들고 있어야 하는 걸음 수.\n12걸음이면 12개지만, 판이 1,000걸음이면 1,000개다. "
            "끝이 없는 과제라면 판이 끝나기를 기다릴 수조차 없다.", ha="left", va="center", fontsize=9.5, color=INK_2,
            linespacing=1.4)
    save(fig, "fig02_long_episode.png")


def fig03_three_walks(walks, fv):
    """무작위로 걸은 세 판과, 칸마다 처음 지난 걸음의 리턴(γ = 0.9)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.3), gridspec_kw={"wspace": 0.08})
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
        res = "주인에게 닿음(보상 1)" if ok else f"{end}번 구덩이에 빠짐(보상 0)"
        acts = " ".join(ARROWS[a] for _, a, _ in traj)
        ax.set_title(f"판 {k} (씨앗 {WALK_SEEDS[k]}): {len(traj)}걸음, {res}", fontsize=11, pad=22, color=INK)
        ax.text(2, 4.17, acts, ha="center", va="bottom", fontsize=10, color=INK_2)
    fig.text(0.5, 0.1, "보라 화살표: 보리가 지난 길. 울타리까지 가는 짧은 점선: 울타리에 막혀 제자리. 칸 오른쪽 위 숫자: 그 판에서 그 칸을 처음 지난 "
             "걸음의 리턴($\\gamma$ = 0.9). 다시 지난 걸음은 세지 않는다(첫 방문)", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig03_three_walks.png")


def fig04_mc_prediction(avg3, preds, Vr):
    """세 판의 평균 → 1,000판 → 10만 판 → 지도로 계산한 참값."""
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.6), gridspec_kw={"wspace": 0.07})
    v3, show3 = np.zeros(16), np.zeros(16, bool)
    for s, v in avg3.items():
        v3[s], show3[s] = v, True
    panels = [("손으로 평균 낸 세 판(그림 3)", v3, show3)]
    for n, (vals, cnt) in preds.items():
        panels.append((f"무작위로 {'10만 판' if n == 100_000 else f'{n:,}판'} 걸은 평균", vals, cnt > 0))
    panels.append(("지도로 계산한 참값(벨만 방정식)", Vr, None))
    for ax, (title, vals, show) in zip(axes, panels):
        draw_values(ax, vals, vmax=1.0, fmt="{:.4f}", show=show, value_fs=10)
        ax.set_title(title, fontsize=11, pad=6)
    colorbar(fig, axes, 1.0, "무작위 정책의 가치 $V(s)$ ($\\gamma$ = 0.9)", shrink=0.85)
    fig.text(0.45, 0.06, "칸의 숫자: 그 칸을 처음 지난 걸음의 리턴을 모아 낸 평균. '—'는 아직 한 번도 지나지 않은 칸. "
             f"1,000판과 10만 판은 씨앗 {PRED_SEED}", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig04_mc_prediction.png")


def fig05_gpi_sampled():
    """평가 ↔ 개선의 고리(GPI). 1.3은 지도로 계산했고, 나머지 셋은 해 본 경험으로 어림한다."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.4), gridspec_kw={"wspace": 0.06, "hspace": 0.1})
    eg = "개선\nε-탐욕\n(대개 탐욕,\n가끔 무작위)"
    panels = [
        ("1.3 지도로 계산하기", "가치 반복",
         "평가\n벨만 방정식에\n지도(전이 규칙)를\n넣어 계산", "개선\n탐욕\n$\\mathrm{argmax}_a\\, Q(s,a)$", INK_2,
         "지도가 필요하다"),
        ("1.2 가장 좋은 기록", "한 판이\n끝날 때마다",
         "평가\n겪은 리턴이\n적힌 값보다 크면\n바꿔 적는다", eg, DATA, "지도 없이, 걸어 본 판만으로"),
        ("몬테카를로 제어(교과서)", "한 판이\n끝날 때마다",
         "평가\n겪은 리턴을\n평균 내어\n$Q \\approx Q^{\\pi}$", eg, DATA, "지도 없이, 걸어 본 판만으로"),
        ("Q-학습", "한 걸음마다",
         "평가\n$r + \\gamma\\, \\max\\, Q(s',\\cdot)$\n쪽으로 고친다\n(탐욕 정책의 가치)", eg, BLUE,
         "지도 없이, 걸어 본 걸음만으로"),
    ]
    for ax, (title, sub, ev, im, col, foot) in zip(axes.flat, panels):
        ax.set_xlim(-0.3, 10.6)
        ax.set_ylim(0, 8)
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((-0.25, 0.05), 10.8, 7.9, boxstyle="round,pad=0,rounding_size=0.25", fc="none",
                                    ec="#e3e3e3", lw=1.0))
        box(ax, 3.2, 5.7, 3.6, 1.0, "정책 $\\pi$", fc=DATA_SOFT, ec=DATA, fs=11.5)
        box(ax, 3.2, 1.4, 3.6, 1.2, "행동 가치 $Q$\n(칸·방향마다의 표)", fc=BLUE_SOFT, ec=BLUE, fs=10.5)
        ax.add_patch(FancyArrowPatch((6.3, 5.62), (6.3, 2.68), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                     mutation_scale=16, color=col, lw=1.8))
        ax.add_patch(FancyArrowPatch((3.7, 2.68), (3.7, 5.62), connectionstyle="arc3,rad=-0.3", arrowstyle="-|>",
                                     mutation_scale=16, color=col, lw=1.8))
        ax.text(8.85, 4.15, ev, ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.35)
        ax.text(1.45, 4.15, im, ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.35)
        ax.text(5.0, 7.45, title, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
        ax.text(5.0, 4.15, sub, ha="center", va="center", fontsize=10, color=col, weight="bold", linespacing=1.3)
        ax.text(5.0, 0.6, foot, ha="center", va="center", fontsize=10, color=col)
    save(fig, "fig05_gpi_sampled.png")


def fig06_mc_vs_td_target():
    """같은 6걸음 길에서 4번 칸의 값을 고칠 때, 몬테카를로의 목표와 시간차 학습의 목표."""
    fig, ax = plt.subplots(figsize=(13.4, 4.9))
    ax.set_xlim(-0.3, 13.3)
    ax.set_ylim(-0.4, 4.6)
    ax.axis("off")
    xs = [0.6 + 2.0 * i for i in range(7)]
    y = 2.1
    for i, (x, s) in enumerate(zip(xs, BASE_PATH)):
        ch = CELLS[s]
        ec = DATA if s == 4 else ("white" if ch == "G" else "#b9c9aa")
        ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.45), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=CELL_FILL[ch], ec=ec, lw=2.6 if s == 4 else 1.2))
        label = {0: "0\n출발", 15: "15\n주인"}.get(s, f"{s}")
        ax.text(x, y, label, ha="center", va="center", fontsize=11, color="white" if ch == "G" else INK,
                weight="bold", linespacing=1.15)
        ax.text(x, y - 0.62, f"$s_{i}$", ha="center", va="center", fontsize=10, color=INK_2)
    for i, (x, a) in enumerate(zip(xs[:-1], BASE_ACTIONS)):
        arrow(ax, (x + 0.5, y), (xs[i + 1] - 0.5, y), color=INK_2, lw=1.3, ms=11)
        r = 1 if i == 5 else 0
        ax.text((x + xs[i + 1]) / 2, y + 0.2, ARROWS[a], ha="center", va="bottom", fontsize=11, color=INK_2)
        ax.text((x + xs[i + 1]) / 2, y - 0.2, f"$r_{i}$ = {r}", ha="center", va="top", fontsize=9,
                color=GOOD if r else INK_2, weight="bold" if r else "normal")
    top = 3.25
    ax.plot([xs[1], xs[1], xs[6], xs[6]], [y + 0.55, top, top, y + 0.55], color=DATA, lw=1.6)
    ax.text((xs[1] + xs[6]) / 2, top + 0.12, "몬테카를로의 목표: 4번 칸부터 판이 끝날 때까지 실제로 받은 리턴\n"
            "$G_1$ = 0 + 0.9×0 + 0.81×0 + 0.729×0 + 0.6561×1 = 0.6561   →  판이 끝나야 안다",
            ha="center", va="bottom", fontsize=10.2, color=DATA, linespacing=1.45)
    bot = 0.85
    ax.plot([xs[1], xs[1], xs[2], xs[2]], [y - 0.85, bot, bot, y - 0.85], color=BLUE, lw=1.6)
    ax.text(xs[1] - 0.3, bot - 0.15, "시간차 학습의 목표: 한 걸음의 보상 + 할인한 8번 칸의 추정값\n"
            "$r_1 + \\gamma\\, V(8)$ = 0 + 0.9 × (표에 적어 둔 8번 칸의 값)   →  한 걸음 뒤에 바로 안다",
            ha="left", va="top", fontsize=10.2, color=BLUE, linespacing=1.45)
    ax.text(xs[0] - 0.55, 4.45, "6걸음 최단 길($\\gamma$ = 0.9)에서 4번 칸의 값을 고치려 할 때", ha="left", va="center",
            fontsize=11.5, color=INK, weight="bold")
    save(fig, "fig06_mc_vs_td_target.png")


def fig07_q_table_by_hand(snaps):
    """실제 학습(씨앗 4, α = 1, γ = 0.9)에서 Q 표가 처음 바뀐 여덟 판. 판마다 한 칸씩 거꾸로 번진다."""
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 9.4), gridspec_kw={"wspace": 0.06, "hspace": 0.28})
    for ax, (ep, ok, n, traj, changed, Q) in zip(axes.flat, snaps):
        hl = [(s, a) for s, a, _, _ in changed]
        draw_qtable(ax, Q, highlight=hl, zeros=False, fs=7.6)
        s, a, old, new = changed[0]
        res = "성공" if ok else "구덩이에 빠짐"
        ax.set_title(f"판 {ep} ({n}걸음, {res})", fontsize=11.2, pad=20, color=INK if ok else ACCENT)
        s2 = det_env()._move(s, a)
        if CELLS[s2] == "G":
            calc = f"Q({s}, {ARROWS[a]}) = 1 + 0 = 1"
        else:
            calc = f"Q({s}, {ARROWS[a]}) = 0 + 0.9 × {qfmt(round(new / GAMMA_HAND, 10))} = {qfmt(new)}"
        ax.text(2, 4.08, calc, ha="center", va="bottom", fontsize=9.6, color=DATA, weight="bold")
    fig.text(0.5, 0.075, "칸마다 네 방향 화살표와 그 옆의 Q 값(숫자가 없는 흐린 화살표는 0). 칸에서 가장 큰 방향은 보라로 굵게. "
             "보라 상자는 그 판에서 바뀐 값. 그 사이의 판들에서는 아무 값도 바뀌지 않았다", ha="center", fontsize=9.8,
             color=INK_2)
    save(fig, "fig07_q_table_by_hand.png")


def fig08_mc_vs_q_one_pass(Qs):
    """6걸음 길을 한 번 걸은 뒤: 몬테카를로(가장 좋은 기록도 같다)는 길 전체, Q-학습은 주인 바로 앞 한 칸. 오른쪽은 Q*."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.3), gridspec_kw={"wspace": 0.07})
    base = list(zip(BASE_PATH[:-1], BASE_ACTIONS))
    panels = [("몬테카를로: 6걸음 길을 한 번 걸은 뒤", mc_along_base(), base, False),
              ("Q-학습(α = 1): 같은 길을 한 번 걸은 뒤", q_along_base(1), [(14, 2)], False),
              ("가치 반복으로 계산한 $Q^*$ ($\\gamma$ = 0.9)", Qs, [], True)]
    for ax, (title, Q, hl, zeros) in zip(axes, panels):
        draw_qtable(ax, Q, highlight=hl, zeros=zeros, fs=7.6, short=True)
        ax.set_title(title, fontsize=11.2, pad=6)
    fig.text(0.5, 0.07, "보라 상자: 한 판을 걸은 뒤 값이 적힌 곳. 몬테카를로(1.2의 가장 좋은 기록도 같다)가 한 판 만에 적은 여섯 값은 "
             "오른쪽 $Q^*$의 같은 자리와 똑같다(0.59049, 0.6561, 0.729, 0.81, 0.9, 1을 셋째 자리까지 적었다)", ha="center",
             fontsize=9.8, color=INK_2)
    save(fig, "fig08_mc_vs_q_one_pass.png")


def fig09_q_fills_up(snaps, equal_at):
    """실제 학습(씨앗 4)을 더 이어 가면: 길 위는 금방, 길에서 먼 칸은 탐험으로 천천히 채워져 Q*와 같아진다."""
    eps = sorted(snaps)[:3]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.3), gridspec_kw={"wspace": 0.07})
    _, Qs = optimal_hand()
    for ax, ep in zip(axes, eps):
        Q = snaps[ep]
        same = int(np.isclose(Q, Qs, atol=1e-12).sum())
        draw_qtable(ax, Q, zeros=False, fs=7.6, short=True)
        note = " (모두 같다)" if ep == equal_at else ""
        ax.set_title(f"판 {ep:,}: $Q^*$와 같은 값 {same}/64{note}", fontsize=11, pad=6)
    fig.text(0.5, 0.07, f"씨앗 {REAL_SEED}, α = 1, $\\gamma$ = 0.9, ε = 0.1. 0인 값은 숫자를 비웠다(구덩이로 가는 행동은 $Q^*$도 0). "
             "길에서 먼 2·3번 칸은 탐험으로 가끔 들를 때만 고쳐진다", ha="center", fontsize=9.8, color=INK_2)
    save(fig, "fig09_q_fills_up.png")


def fig10_on_off_policy(V, Qq, Qm, Qe):
    """1만 판 배운 뒤(γ = 0.9): Q-학습은 V*에, 몬테카를로는 ε-탐욕 정책의 가치에 다가간다."""
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.9), gridspec_kw={"wspace": 0.07})
    pi = Qm.argmax(1)
    panels = [("가치 반복으로 계산한 $V^*$ (최적 정책의 가치)", V, None),
              ("Q-학습(α = 1), 1만 판 뒤", Qq.max(1), Qq.argmax(1)),
              ("몬테카를로, 1만 판 뒤", Qm.max(1), pi),
              ("몬테카를로의 화살표를 ε-탐욕으로 따를 때", Qe[np.arange(16), pi], pi)]
    for ax, (title, vals, acts) in zip(axes, panels):
        draw_values(ax, vals, vmax=1.0, fmt="{:.3f}", actions=acts, value_fs=10)
        ax.set_title(f"{title}\n출발 칸 {vals[0]:.3f}", fontsize=10.8, pad=6)
    colorbar(fig, axes, 1.0, "가치 (칸마다 화살표 방향의 Q)", shrink=0.85)
    fig.text(0.45, 0.03, f"씨앗 {REAL_SEED}, $\\gamma$ = 0.9, 행동은 두 방법 모두 ε-탐욕(ε = 0.1). 화살표는 칸마다 값이 가장 큰 행동. "
             "맨 오른쪽은 그 화살표를 ε-탐욕(ε = 0.1)으로 따를 때 화살표 방향의 Q를 지도로(벨만 방정식) 계산한 것",
             ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig10_on_off_policy.png")


def fig11_episodes_to_solve(rand_first, res):
    """몇 판 만에 길을 익히나(왼쪽)와, 첫 성공 뒤 몇 판이 더 걸렸나(오른쪽). γ = 0.99, ε = 0.1."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.4, 5.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.34})
    rng = np.random.default_rng(0)

    def strip(ax, y, xs, color, label_dx=0.0):
        jitter = rng.uniform(-0.17, 0.17, len(xs))
        ax.scatter(xs, y + jitter, s=8, color=color, alpha=0.5, lw=0)
        ax.boxplot([xs], positions=[y], widths=0.5, showfliers=False, patch_artist=True, **HORIZONTAL,
                   boxprops=dict(fc="none", ec=INK, lw=1.2), medianprops=dict(color=INK, lw=2.2),
                   whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
        med = np.median(xs)
        label = f"{len(xs)}번 모두 0판(처음 성공한 바로 그 판에 익힌다)" if not np.any(xs) else f"중앙값 {med:g}판"
        ax.text(med + label_dx, y + 0.33, label, ha="left" if label_dx else "center", va="bottom",
                fontsize=10, color=INK, weight="bold")

    rows = [(rand_first, INK_3, "무작위로 걷기\n처음 성공까지"),
            (res["emax"][0], DATA_LIGHT, "가장 좋은 기록(1.2)\n길을 익히기까지"),
            (res["mc"][0], DATA_MID, "몬테카를로(평균)\n길을 익히기까지"),
            (res["q"][0], DATA, "Q-학습(α = 0.1)\n길을 익히기까지"),
            (res["q1"][0], DATA, "Q-학습(α = 1)\n길을 익히기까지")]
    top = len(rows) - 1
    for i, (xs, col, _) in enumerate(rows):
        strip(a1, top - i, xs, col)
    a1.set_yticks(list(range(top, -1, -1)))
    a1.set_yticklabels([r[2] for r in rows], fontsize=10)
    a1.set_xlim(0, 400)
    a1.set_ylim(-0.6, top + 0.75)
    cut = sum(int((r[0] > 400).sum()) for r in rows)
    a1.set_xlabel(f"판 수 (400판이 넘는 {cut}개는 그리지 않음)")
    a1.set_title("몇 판 만에 길을 익히나 (무작위 2,000번, 학습은 방법마다 200번)", loc="left", fontsize=11.5)
    style_axes(a1)
    a1.grid(axis="y", visible=False)

    gaps = [(res["emax"][0] - res["emax"][1], DATA_LIGHT, "가장 좋은 기록(1.2)"),
            (res["mc"][0] - res["mc"][1], DATA_MID, "몬테카를로(평균)"),
            (res["q"][0] - res["q"][1], DATA, "Q-학습(α = 0.1)")]
    for i, (g, col, _) in enumerate(gaps):
        strip(a2, 2 - i, g, col, label_dx=-4 if not np.any(g) else 0.0)
    a2.set_yticks([2, 1, 0])
    a2.set_yticklabels([g[2] for g in gaps], fontsize=10)
    a2.set_xlim(-8, 250)
    a2.set_ylim(-0.6, 2.75)
    cut = int(sum((g[0] > 250).sum() for g in gaps))
    a2.set_xlabel(f"처음 성공한 뒤 더 걸린 판 수 (250판이 넘는 {cut}개는 그리지 않음)")
    a2.set_title("첫 성공 뒤에 더 걸린 판", loc="left", fontsize=11.5)
    style_axes(a2)
    a2.grid(axis="y", visible=False)
    save(fig, "fig11_episodes_to_solve.png")


# ------------------------------------------------------------------ 본문의 숫자
def numbers():
    np.set_printoptions(precision=4, suppress=True)
    V, Qs = optimal_hand()
    print("== 가치 반복의 V*(γ = 0.9)\n", V.reshape(4, 4))
    k, traj = story_first_success()
    print(f"== 1절: 1.2의 이야기(씨앗 {STORY_SEED}) {k}번째 판에 처음 성공, {len(traj)}걸음:",
          " ".join(f"{s}{ARROWS[a]}" for s, a, _, _ in traj))
    print("   걸음마다의 리턴(γ = 0.9)", [round(g, 4) for g in discounted_returns(traj, GAMMA_HAND)])
    env, rng = det_env(1), np.random.default_rng(1)
    lens = np.array([len(run_episode(env, random_policy, rng)) for _ in range(100_000)])
    print(f"   무작위로 걸은 한 판의 길이(씨앗 1, 10만 판): 평균 {lens.mean():.2f}걸음, 중앙값 {np.median(lens):g}, "
          f"가장 길게 {lens.max()}걸음, 100걸음에서 잘린 판 {int((lens >= 100).sum())}")
    print("   아타리 84×84 화면 486걸음:", 84 * 84 * 486, " 27,000걸음:", 84 * 84 * 27_000)

    walks, fv, avg = hand_mc_table()
    print("== 2절: 무작위로 걸은 세 판(γ = 0.9)")
    for key, (tr, states) in walks.items():
        print(f"   판 {key} (씨앗 {WALK_SEEDS[key]}): {len(tr)}걸음, 칸 {states}, 행동",
              "".join(ARROWS[a] for _, a, _ in tr), "보상", [r for _, _, r in tr])
        print("      걸음마다의 리턴", [round(g, 4) for g in returns_of(tr, GAMMA_HAND)])
        print("      첫 방문 리턴", {s: (t, round(g, 4)) for s, (t, g) in fv[key].items()})
    print("   세 판 평균", {s: round(float(v), 4) for s, v in avg.items()})
    best = {}
    for tr, _ in walks.values():
        for (s, a, _), g in zip(tr, returns_of(tr, GAMMA_HAND)):
            best[(s, a)] = max(best.get((s, a), 0.0), g)
    print("   세 판의 가장 좋은 기록(칸·방향, 모든 방문)", {(s, ARROWS[a]): round(g, 4) for (s, a), g in sorted(best.items())})
    print("   (4, ↓)의 리턴 0, 0.59049, 0.6561: 평균", round((0 + 0.59049 + 0.6561) / 3, 4), "가장 좋은 기록 0.6561, Q*",
          round(Qs[4, 1], 5), "/ 9번 칸 평균", round(float(avg[9]), 4), "V*(9)", round(V[9], 4))
    Vr = random_value()
    print("== 무작위 정책의 참값(지도로 계산, γ = 0.9)\n", Vr.reshape(4, 4))
    preds = mc_prediction()
    for n, (vals, cnt) in preds.items():
        print(f"   씨앗 {PRED_SEED}, {n:,}판 평균\n", vals.reshape(4, 4), "\n   모은 개수", cnt.reshape(4, 4))
    for n in (1000, 100_000):
        v14 = [mc_prediction(sd, (n,))[n][0][14] for sd in range(5)]
        print(f"   씨앗 0~4, {n:,}판 뒤 V(14) 범위 {min(v14):.3f} ~ {max(v14):.3f}")
    print("== 3절: ε-탐욕 ε = 0.1, 행동 4개: 탐욕 행동", 0.9 + 0.1 / 4, "다른 행동 각각", 0.1 / 4)

    print("== 6절: 6걸음 길(↓↓→↓→→)을 k번 걸은 Q-학습(α = 1, γ = 0.9)")
    for kk in range(1, 7):
        Q = q_along_base(kk)
        print(f"   {kk}번:", {(int(s), ARROWS[a]): round(Q[s, a], 5) for s, a in zip(*np.nonzero(Q))})
    print("   α = 0.1로 한 번:", q_along_base(1, alpha=0.1)[14, 2], " 두 번:", q_along_base(2, alpha=0.1)[[13, 14], 2])
    log, snaps, equal_at = real_q_run()
    print(f"== 6절: 실제 Q-학습(씨앗 {REAL_SEED}, α = 1, γ = 0.9, ε = 0.1): 표가 바뀐 판")
    for ep, ok, n, tr, changed in log[:10]:
        print(f"   판 {ep}: {'성공' if ok else '실패'}, {n}걸음, 길", " ".join(f"{s}{ARROWS[a]}" for s, a, _ in tr))
        print("        바뀐 값", [(s, ARROWS[a], round(o, 5), round(nw, 5)) for s, a, o, nw in changed])
    for ep, Q in snaps.items():
        print(f"   판 {ep}: Q*와 같은 값 {int(np.isclose(Q, Qs, atol=1e-12).sum())}/64, V = V*인가",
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
    print("   몬테카를로 max Q\n", Qm.max(1).reshape(4, 4), "\n   몬테카를로의 탐욕 행동", "".join(ARROWS[a] for a in pi))
    print("   ε-탐욕 정책의 V\n", Ve.reshape(4, 4), "\n   ε-탐욕 정책의 화살표 방향 Q\n",
          Qe[np.arange(16), pi].reshape(4, 4))
    env, rng = det_env(REAL_SEED), np.random.default_rng(REAL_SEED)
    Q, N = np.zeros((16, 4)), np.zeros((16, 4))
    for _ in range(10_000):
        METHODS["mc"](env, Q, N, rng, gamma=GAMMA_HAND)
    print("   몬테카를로가 1만 판 동안 칸마다 리턴을 모은 수(첫 방문)", N.sum(1).reshape(4, 4))
    print("   14번 칸 확인: 0.925 × 1 + 0.025 × 0.9 × (V(13) + V(14) + V(10)) =",
          round(0.925 + 0.025 * 0.9 * (Ve[13] + Ve[14] + Ve[10]), 4))
    Qe10k, _ = train(det_env(REAL_SEED), "emax", 10_000, seed=REAL_SEED, gamma=GAMMA_HAND)
    print("   가장 좋은 기록 1만 판 뒤 Q*와 같은 값", int(np.isclose(Qe10k, Qs, atol=1e-12).sum()), "/64,",
          "64줄이 모두 Q*가 된 판", emax_reaches_q_star())

    rf = random_first_successes()
    print(f"== 8절: 무작위로 처음 성공까지(2,000번): 중앙값 {np.median(rf)}판, 평균 {rf.mean():.1f}판")
    res = solve_all()
    for name, (solved, first, first_len, steps) in res.items():
        gap = solved - first
        dist = {s: steps.count(s) for s in sorted({x for x in steps if x is not None})}
        print(f"   {name}: 길을 익힌 판 중앙값 {np.median(solved)}(평균 {solved.mean():.2f}, 사분위 "
              f"{np.percentile(solved, 25):g}~{np.percentile(solved, 75):g}, 최대 {solved.max():g}), "
              f"첫 성공 중앙값 {np.median(first)}(평균 {first.mean():.2f}), "
              f"첫 성공 뒤 더 걸린 판 중앙값 {np.median(gap)}(평균 {gap.mean():.1f}), 첫 성공 판에 바로 익힘 "
              f"{int(np.sum(gap == 0))}번, 익힌 순간 탐욕 길의 걸음 수 {dist}(같은 값이 있어 못 셈 {steps.count(None)})")
        if name == "emax":
            fl = np.array(first_len)
            print(f"      첫 성공 판의 걸음 수: 중앙값 {np.median(fl):g}, 가장 짧게 {fl.min()}, 가장 길게 {fl.max()}, "
                  f"6걸음 {int((fl == 6).sum())}번")
    same = res["q"][0] == res["q1"][0]
    print(f"   Q-학습 α = 0.1과 α = 1이 같은 판에서 익힌 씨앗: {int(same.sum())}/200, 다른 씨앗",
          [(int(i), res['q'][0][i], res['q1'][0][i]) for i in np.flatnonzero(~same)])
    ep, tr, qS, nS = mc_right_after_first_success(0)
    print(f"   몬테카를로, 씨앗 0: {ep}번째 판에 처음 성공, {len(tr)}걸음", " ".join(f"{s}{ARROWS[a]}" for s, a, _ in tr))
    print("      그 직후 Q[S] =", dict(zip(ARROWS, qS.round(3))), " N[S] =", dict(zip(ARROWS, nS)))
    print("      리턴(γ = 0.99)", [round(g, 3) for g in returns_of(tr, GAMMA)][:3])
    print("   몬테카를로, 첫 성공 직후 탐욕 정책: (주인에게 닿음, 출발 칸에서 울타리 쪽)", stuck_after_first_success())


if __name__ == "__main__":
    if "numbers" in sys.argv:
        numbers()
    else:
        V, Qs = optimal_hand()
        fig01_walk_diary()
        fig02_long_episode()
        walks, fv, avg = hand_mc_table()
        fig03_three_walks(walks, fv)
        fig04_mc_prediction(avg, mc_prediction(), random_value())
        fig05_gpi_sampled()
        fig06_mc_vs_td_target()
        log, snaps, equal_at = real_q_run()
        fig07_q_table_by_hand(first_snapshots(log, 8))
        fig08_mc_vs_q_one_pass(Qs)
        fig09_q_fills_up(snaps, equal_at)
        Qq, Qm, _, Qe = on_off_policy()
        fig10_on_off_policy(V, Qq, Qm, Qe)
        res = solve_all()
        fig11_episodes_to_solve(random_first_successes(), res)
