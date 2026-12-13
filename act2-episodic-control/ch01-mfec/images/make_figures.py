"""2.1 MFEC 장의 그림과 숫자를 만든다.

    cd /home/user/rl-study
    python3 act2-episodic-control/ch01-mfec/images/make_figures.py frames       # 4~5절: 실제 화면으로 거리·투영 재기(1~2분)
    python3 act2-episodic-control/ch01-mfec/images/make_figures.py frozenlake   # 9절: 초원길·빙판길 비교(몇 분)
    python3 act2-episodic-control/ch01-mfec/images/make_figures.py run_atari    # 13절: Ms. Pac-Man 짧은 학습(이 컴퓨터에서 약 20분)
    python3 act2-episodic-control/ch01-mfec/images/make_figures.py check SRC    # 11절: episodic-control(SRC = 저장소의 src)과 같은 어림값인지
    python3 act2-episodic-control/ch01-mfec/images/make_figures.py              # 그림 전부(위에서 만든 json 파일을 읽는다)

숫자는 모두 rlstudy 꾸러미로 계산하고, 씨앗(seed)을 고정했다.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

RUN_JSON = os.path.join(HERE, "short_run.json")
FRAMES_JSON = os.path.join(HERE, "frames_measure.json")


# ============================================================== 13절: 짧게 돌려 보기
def run_atari(steps=200_000, random_steps=100_000, seed=0):
    """rlstudy.mfec.MFEC(논문 값)로 Ms. Pac-Man을 steps걸음(= 4×steps 프레임) 학습한다.
    비교로 random_steps걸음 동안 무작위로 누른 점수도 잰다."""
    from rlstudy.atari import AtariEnv
    from rlstudy.mfec import MFEC, play_episode

    out = {"steps": steps, "random_steps": random_steps, "seed": seed, "mfec": [], "random": []}
    env = AtariEnv("MsPacman", seed=seed)
    agent = MFEC(84 * 84, env.num_actions, seed=seed)
    t0, total = time.time(), 0
    while total < steps:
        n, R, info = play_episode(env, agent)
        total += n
        out["mfec"].append({"steps": total, "reward": R, "game_over": info["game_over"],
                            "game_score": info["game_score"], "memory": agent.memory_size(),
                            "updates": agent.updates, "repeats": agent.repeats,
                            "seconds": round(time.time() - t0, 1)})
        if len(out["mfec"]) % 50 == 0:
            print("mfec", total, info["game_score"], agent.memory_size(),
                  round(agent.repeats / agent.updates, 3), round(time.time() - t0), flush=True)
    out["mfec_seconds"] = round(time.time() - t0, 1)
    out["per_action"] = [m.size for m in agent.memories]

    env = AtariEnv("MsPacman", seed=seed)
    rng = np.random.default_rng(seed)
    total = 0
    while total < random_steps:
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(int(rng.integers(env.num_actions)))
            total += 1
        out["random"].append({"steps": total, "game_over": info["game_over"], "game_score": info["game_score"]})
    with open(RUN_JSON, "w") as f:
        json.dump(out, f)
    print("saved", RUN_JSON, out["mfec_seconds"], "s")


# ============================================================== 4~5절: 실제 화면의 거리와 투영
FRAMES_NPZ = os.path.join(HERE, "frames_sample.npz")


def collect_frames(games=4, seed=1):
    """무작위로 누르며 Ms. Pac-Man을 games판(목숨 모두) 해서 84×84 관측을 모은다."""
    from rlstudy.atari import AtariEnv
    env = AtariEnv("MsPacman", life_loss_ends_episode=False, seed=seed)
    rng = np.random.default_rng(seed)
    obs, game, step = [], [], []
    for g in range(games):
        o, done, t = env.reset(), False, 0
        while not done:
            obs.append(o)
            game.append(g)
            step.append(t)
            o, _, done, _ = env.step(int(rng.integers(env.num_actions)))
            t += 1
    return np.array(obs), np.array(game), np.array(step)


def measure_frames():
    from rlstudy.knn import knn_indices, random_projection_matrix
    obs, game, step = collect_frames()
    X = obs.reshape(len(obs), -1).astype(np.float64)
    rng = np.random.default_rng(0)
    out = {"n_frames": len(X), "frames_per_game": np.bincount(game).tolist()}

    def dist(i, j):
        return np.sqrt(((X[i] - X[j]) ** 2).sum(-1))

    # 시간 간격에 따른 거리(같은 판 안)
    gaps = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    out["gap_median"] = {}
    for g in gaps:
        i = np.flatnonzero((np.roll(game, -g) == game) & (np.arange(len(X)) + g < len(X)))
        out["gap_median"][g] = float(np.median(dist(i, i + g)))
    i1 = np.flatnonzero((np.roll(game, -1) == game) & (np.arange(len(X)) + 1 < len(X)))
    d1 = dist(i1, i1 + 1)
    pairs = rng.integers(len(X), size=(20000, 2))
    same = pairs[(game[pairs[:, 0]] == game[pairs[:, 1]]) & (np.abs(pairs[:, 0] - pairs[:, 1]) >= 100)]
    diff = pairs[game[pairs[:, 0]] != game[pairs[:, 1]]]
    d_far, d_other = dist(same[:, 0], same[:, 1]), dist(diff[:, 0], diff[:, 1])
    r1 = lambda v: np.round(v, 1).tolist()
    out["d_consecutive"], out["d_far_same_game"], out["d_other_game"] = r1(d1), r1(d_far), r1(d_other[:3000])
    # 똑같은 화면이 다시 나온 비율, 이웃한 두 화면에서 달라진 픽셀 수
    seen, lags = {}, []
    for i, o in enumerate(obs):
        b = o.tobytes()
        if b in seen and game[seen[b]] == game[i]:
            lags.append(i - seen[b])
        elif b in seen:
            lags.append(-1)                                   # 다른 판의 화면과 같음
        seen[b] = i
    lags = np.array(lags)
    out["exact_repeat_rate"] = len(lags) / len(obs)
    out["repeat_same_game"] = float(np.mean(lags > 0))
    out["repeat_lag_8_or_16"] = float(np.mean((lags == 8) | (lags == 16)))
    changed = (obs[i1] != obs[i1 + 1]).reshape(len(i1), -1).sum(1)
    out["changed_pixels_median"] = float(np.median(changed))
    # 픽셀 거리로 찾은 가장 가까운 11장은 어디서 왔나: 같은 판의 앞뒤 10걸음 안 / 같은 판의 먼 때 / 다른 판
    where = np.zeros(3)
    for q in range(0, len(X), 10):
        dq = np.sqrt(((X - X[q]) ** 2).sum(1))
        dq[q] = np.inf
        for j in np.argsort(dq)[:11]:
            where[0 if (game[j] == game[q] and abs(step[j] - step[q]) <= 10) else 1 if game[j] == game[q] else 2] += 1
    out["nn_source"] = (where / where.sum()).tolist()
    # 그림에 쓸 예시 화면
    ex = int(i1[len(i1) // 3])
    far = ex + 150
    other = int(np.flatnonzero(game != game[ex])[300])
    out["examples"] = {"t": ex, "t1": ex + 1, "far": far, "other": other,
                       "d_t_t1": float(dist(ex, ex + 1)), "d_t_far": float(dist(ex, far)), "d_t_other": float(dist(ex, other))}

    # 무작위 투영: 화면 600장의 쌍별 거리, 투영 뒤 거리
    sub = np.sort(rng.choice(len(X), 600, replace=False))
    Xs = X[sub]
    iu = np.triu_indices(len(sub), 1)

    def pdist(Z):
        sq = (Z ** 2).sum(1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0)
        return np.sqrt(D2)

    D = pdist(Xs)
    out["proj"] = {}
    for dim in [16, 64, 256]:
        cors, ratios, overlaps = [], [], []
        for ps in range(5):
            A = random_projection_matrix(X.shape[1], dim, seed=100 + ps).astype(np.float64)
            P = Xs @ A.T
            Dp = pdist(P)
            cors.append(float(np.corrcoef(D[iu], Dp[iu])[0, 1]))
            ratios.append(float(np.median(Dp[iu] / np.maximum(D[iu], 1e-9))))
            # 600장 가운데 100장을 물음으로: 나머지 599장에서 가장 가까운 11장이 투영 뒤에도 남는 비율
            ov = []
            for q in range(0, 600, 6):
                others = np.delete(np.arange(600), q)
                a = set(others[knn_indices(Xs[others], Xs[q], 11)])
                b = set(others[knn_indices(P[others], P[q], 11)])
                ov.append(len(a & b) / 11)
            overlaps.append(float(np.mean(ov)))
            if ps == 0:
                pick = rng.choice(len(iu[0]), 2000, replace=False)
                out["proj"].setdefault("scatter", {})[dim] = [r1(D[iu][pick]), r1(Dp[iu][pick])]
                nz = D[iu] > 0
                rel = Dp[iu][nz] / np.sqrt(dim) / D[iu][nz]
                within10, within20 = float(np.mean(np.abs(rel - 1) < 0.1)), float(np.mean(np.abs(rel - 1) < 0.2))
        out["proj"][dim] = {"corr": float(np.mean(cors)), "corr_min": float(np.min(cors)),
                            "within10": within10, "within20": within20, "zero_pairs": int((D[iu] == 0).sum()),
                            "ratio": float(np.mean(ratios)), "overlap": float(np.mean(overlaps)),
                            "overlap_min": float(np.min(overlaps)), "overlap_max": float(np.max(overlaps))}
    # 비교: 아무렇게나 고른 11장이 맞을 비율
    out["overlap_chance"] = 11 / 599
    np.savez_compressed(FRAMES_NPZ, t=obs[ex], t1=obs[ex + 1], far=obs[far], other=obs[other])
    with open(FRAMES_JSON, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("d_") and k != "proj"}, indent=1))
    print({d: out["proj"][d] for d in [16, 64, 256]})


# ============================================================== 11절: episodic-control과 같은가
def check_against_episodic_control(src="/home/user/minbang/episodic-control/src"):
    """rlstudy.mfec.ActionMemory와 episodic-control의 LRU_KNN(정확한 검색)에 같은 기억 연산을 넣고 어림값을 비교한다.
    (저장소를 내려받은 경로를 src로 준다. 버퍼가 차지 않는 크기로 시험한다.)"""
    sys.path.insert(0, src)
    from rl.episodic.qec_table import LRU_KNN
    from rlstudy.mfec import ActionMemory
    rng = np.random.default_rng(0)
    pool = rng.standard_normal((300, 8)).astype(np.float32)        # 상태 300개에서 뽑아 정확히 같은 상태가 자주 나오게
    ref, mine = LRU_KNN(100000, 8, index="exact"), ActionMemory(100000, 8)
    diff, n = 0.0, 0
    for _ in range(300):                                            # 300판, 판마다 20걸음
        idx, R = rng.integers(300, size=20), rng.normal(0, 10, 20)
        ref.update_batch(pool[idx], R)
        for i, r in zip(idx, R):
            mine.update(pool[i], r)
        for q in rng.integers(300, size=10):                        # 정확히 같은 상태 반, 살짝 다른 상태 반
            key = pool[q] if rng.random() < 0.5 else (pool[q] + 0.01 * rng.standard_normal(8)).astype(np.float32)
            diff, n = max(diff, abs(ref.knn_value(key, 11) - mine.estimate(key, 11))), n + 1
    print(f"{n}번 물어본 어림값의 가장 큰 차이: {diff}")


# ============================================================== 9절: 초원길(미끄럽지 않은 길)과 빙판길(미끄러운 길)
LAKE_JSON = os.path.join(HERE, "frozenlake.json")


def frozenlake():
    """미끄럽지 않은 길: 몇 판 만에 익혔나(200번), 처음 성공한 판. 미끄러운 길: 10,000판 학습 곡선(씨앗 5개)과 학습된 Q."""
    from rlstudy.frozenlake import (FrozenLake, episodes_to_solve, episodic_max_episode, greedy_from_q,
                                    run_episode, train, value_iteration)
    out = {"solve": {}, "first_success": [], "curves": {}, "Q": {}}
    for m in ["mc", "q", "emax"]:
        out["solve"][m] = [episodes_to_solve(FrozenLake(slippery=False, seed=s), m, s) for s in range(200)]
    # emax: 처음 성공한 판과 길을 익힌 판이 같은가
    for s in range(200):
        env, rng = FrozenLake(slippery=False, seed=s), np.random.default_rng(s)
        Q, N, first = np.zeros((16, 4)), np.zeros((16, 4)), None
        for ep in range(1, 2001):
            traj = episodic_max_episode(env, Q, N, rng)
            if first is None and traj[-1][2] == 1.0:
                first = ep
            if all(run_episode(env, greedy_from_q(Q), rng)[-1][2] == 1.0 for _ in range(10)):
                out["first_success"].append([first, ep])
                break
    for m in ["mc", "q", "emax"]:
        out["curves"][m], out["Q"][m] = [], []
        for s in range(5):
            Q, curve = train(FrozenLake(slippery=True, seed=s), m, 10000, seed=s, eval_every=1000, eval_episodes=1000)
            out["curves"][m].append(curve)
            out["Q"][m].append(Q.tolist())
    V, Qstar, _ = value_iteration(FrozenLake(slippery=True), gamma=0.99)
    out["V_star"], out["Q_star"] = V.tolist(), Qstar.tolist()
    with open(LAKE_JSON, "w") as f:
        json.dump(out, f)
    print("saved", LAKE_JSON)


# ============================================================== 그림
PURPLE, PURPLE_L = "#6a4ce2", "#e4ddfb"
GRAY, GRAY_L = "#666666", "#efefef"
TEAL, TEAL_L = "#00b894", "#d4f3ec"
ORANGE, ORANGE_L = "#f47230", "#fde3d6"
NAVY = "#0e3d7e"
INK = "#222222"


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import koreanize_matplotlib  # noqa: F401  (나눔고딕)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.unicode_minus": False, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    return plt


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(os.path.join(HERE, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def box(ax, x, y, w, h, text, fc=GRAY_L, ec=GRAY, fs=10, color=INK, lw=1.2, weight="normal", ha="center"):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.12
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, linespacing=1.4)


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.5, style="-|>", ls="-", rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"))


def canvas(plt, w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def fig01_notebook(plt):
    """비유: 맛집 수첩."""
    fig, ax = canvas(plt, 12, 5.0, 12, 5.0)
    # 왼쪽: 짜장면 수첩에 적힌 동네들의 지도
    box(ax, 0.1, 0.25, 5.2, 4.5, "", fc="#fafafa", ec="#cccccc")
    ax.text(0.3, 4.5, "동네 지도 — 짜장면 수첩에 적힌 곳", fontsize=11, weight="bold", va="center", color=INK)
    places = [(1.0, 3.2, 6), (2.0, 3.9, 6), (3.6, 3.85, 9), (4.4, 2.6, 8), (2.2, 1.3, 4), (1.1, 1.6, 5),
              (4.9, 4.3, 3), (4.6, 1.35, 7)]
    new = (3.5, 2.75)
    d = [np.hypot(x - new[0], y - new[1]) for x, y, _ in places]
    near = np.argsort(d)[:3]
    for i in near:
        ax.plot([new[0], places[i][0]], [new[1], places[i][1]], ls="--", color=PURPLE, lw=1.3, zorder=1)
    for i, (x, y, s) in enumerate(places):
        hit = i in near
        ax.scatter([x], [y], s=260, marker="s", color=PURPLE_L if hit else "white", edgecolor=PURPLE if hit else GRAY,
                   lw=1.6, zorder=2)
        ax.text(x, y - 0.38, f"{s}점", ha="center", va="center", fontsize=9.5, color=INK, zorder=4,
                bbox=dict(fc="#fafafa", ec="none", pad=0.6))
    ax.scatter([new[0]], [new[1]], s=380, marker="*", color=PURPLE, zorder=3)
    ax.text(new[0] - 0.25, new[1] + 0.25, "처음 가 본 동네", ha="right", fontsize=10, color=PURPLE, weight="bold")
    vals = [places[i][2] for i in near]
    ax.text(2.7, 0.5, f"가장 가까운 세 곳의 평균: ({vals[0]} + {vals[1]} + {vals[2]}) ÷ 3 = {np.mean(vals):.0f}점",
            ha="center", fontsize=10, color=INK)
    # 오른쪽: 메뉴마다 수첩 한 권
    ax.text(5.8, 4.5, "메뉴마다 수첩 한 권 — 동네별 최고 점수만 적는다", fontsize=11, weight="bold", va="center")
    books = [("짜장면 수첩", ["역 앞 · 9점", "시장 · 7점", "학교 앞 · 8점"]),
             ("김밥 수첩", ["역 앞 · 6점", "공원 · 8점", "시장 · 5점"]),
             ("국수 수첩", ["시장 · 9점", "역 앞 · 4점", "강가 · 7점"])]
    for j, (title, lines) in enumerate(books):
        x0 = 5.8 + j * 2.05
        box(ax, x0, 2.15, 1.85, 2.0, "", fc="white", ec=PURPLE, lw=1.4)
        ax.add_patch(plt.Rectangle((x0, 3.72), 1.85, 0.43, color=PURPLE_L, zorder=1))
        ax.text(x0 + 0.92, 3.93, title, ha="center", va="center", fontsize=10, weight="bold", color=INK)
        for k, ln in enumerate(lines):
            ax.text(x0 + 0.18, 3.38 - k * 0.42, ln, fontsize=9.5, va="center", color=INK)
        ax.text(x0 + 0.92, 2.32, "…", ha="center", fontsize=10, color=GRAY)
    box(ax, 5.8, 0.6, 6.0, 1.2,
        "시장에서 짜장면을 또 먹었다\n"
        "· 오늘 5점이면 → 수첩의 7점을 그대로 둔다\n"
        "· 오늘 10점이면 → 10점으로 고쳐 적는다(최고 기록)",
        fc=GRAY_L, ec=GRAY, fs=10, ha="left")
    arrow(ax, 6.7, 1.83, 6.7, 2.12, color=GRAY)
    return fig


def fig02_knn_toy(plt):
    """2차원 장난감 예: 기억 30개와 k = 1, 3, 11."""
    from rlstudy.knn import knn_estimate, knn_indices
    rng = np.random.default_rng(1)
    true_v = lambda p: 10 * np.exp(-((p[..., 0] - 0.8) ** 2 + (p[..., 1] - 0.75) ** 2) / 0.12)
    keys = rng.random((30, 2)).astype(np.float32)
    vals = true_v(keys) + rng.normal(0, 0.6, 30)
    q = np.array([0.62, 0.58], np.float32)
    g = np.linspace(0, 1, 121)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2).astype(np.float32)
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("v", ["#ffffff", NAVY])
    ax = axs[0]
    ax.imshow(true_v(G).reshape(121, 121), origin="lower", extent=(0, 1, 0, 1), cmap=cmap, vmin=0, vmax=10)
    ax.scatter(keys[:, 0], keys[:, 1], s=34, c=vals, cmap=cmap, vmin=0, vmax=10, edgecolor=GRAY, lw=0.9)
    ax.scatter([q[0]], [q[1]], s=200, marker="*", color=PURPLE, edgecolor="white", lw=1.0, zorder=3)
    ax.set_title(f"참값(에이전트는 모름)과 기억 30개\n별의 참값 {true_v(q):.1f}", fontsize=10)
    res = {}
    for ax, k in zip(axs[1:], [1, 3, 11]):
        est = np.array([knn_estimate(keys, vals, p, k) for p in G]).reshape(121, 121)
        ax.imshow(est, origin="lower", extent=(0, 1, 0, 1), cmap=cmap, vmin=0, vmax=10)
        idx = knn_indices(keys, q, k)
        for i in idx:
            ax.plot([q[0], keys[i, 0]], [q[1], keys[i, 1]], color="white", lw=2.6)
            ax.plot([q[0], keys[i, 0]], [q[1], keys[i, 1]], color=PURPLE, lw=1.2)
        ax.scatter(keys[:, 0], keys[:, 1], s=34, c=vals, cmap=cmap, vmin=0, vmax=10, edgecolor=GRAY, lw=0.9)
        ax.scatter(keys[idx, 0], keys[idx, 1], s=120, facecolor="none", edgecolor="white", lw=3.2)
        ax.scatter(keys[idx, 0], keys[idx, 1], s=120, facecolor="none", edgecolor=PURPLE, lw=1.8)
        ax.scatter([q[0]], [q[1]], s=200, marker="*", color=PURPLE, edgecolor="white", lw=1.0, zorder=3)
        e = knn_estimate(keys, vals, q, k)
        res[k] = (e, np.round(vals[idx], 1).tolist())
        ax.set_title(f"k = {k}: 별의 어림값 {e:.1f}", fontsize=10)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#cccccc")
    print("toy kNN:", {k: (round(v[0], 2), v[1]) for k, v in res.items()}, "true", round(float(true_v(q)), 2))
    return fig


def fig05_buffers(plt):
    """행동마다 기억 버퍼, 식 2로 어림하고 가장 큰 행동을 고른다."""
    fig, ax = canvas(plt, 12.5, 5.4, 12.5, 5.4)
    box(ax, 0.1, 2.25, 1.8, 1.1, "화면 $x$\n84×84 = 7,056개", fc=GRAY_L, ec=GRAY)
    arrow(ax, 1.9, 2.8, 2.5, 2.8)
    ax.text(2.2, 3.6, "$\\phi(x) = Ax$", ha="center", fontsize=10)
    box(ax, 2.5, 2.25, 1.7, 1.1, "상태 $s$\n숫자 64개", fc=PURPLE_L, ec=PURPLE)
    rows = [("행동 위의 기억", ["[ 3.1, 0.4, … ]   120", "[ 2.7, 5.0, … ]     80", "[ 0.2, 1.9, … ]     35"],
             "정확히 같은 $s$가 있다\n→ 적힌 값 120", 120.0),
            ("행동 왼쪽의 기억", ["[ 3.0, 0.6, … ]   110", "[ 6.2, 1.1, … ]     70", "[ 1.4, 2.2, … ]     95"],
             "없다 → 가장 가까운\n11개의 평균 95.5", 95.5),
            ("행동 오른쪽의 기억", ["[ 5.5, 3.3, … ]     20", "[ 2.9, 0.1, … ]     60", "[ 0.8, 4.4, … ]     10"],
             "없다 → 가장 가까운\n11개의 평균 40.0", 40.0)]
    ys = [4.0, 2.25, 0.5]
    for (title, lines, res, v), y in zip(rows, ys):
        box(ax, 5.0, y, 3.0, 1.25, "", fc="white", ec=PURPLE)
        ax.text(5.12, y + 1.04, title, fontsize=9.5, weight="bold", va="center")
        ax.text(7.85, y + 1.04, "키 → 값", fontsize=8.5, va="center", ha="right", color=GRAY)
        for k, ln in enumerate(lines):
            ax.text(5.15, y + 0.74 - k * 0.27, ln, fontsize=8.5, va="center", family="monospace", color=INK)
        arrow(ax, 4.2, 2.8, 5.0, y + 0.62, color=PURPLE, lw=1.2)
        box(ax, 8.35, y + 0.15, 2.0, 0.95, res, fc=PURPLE_L if v == 120 else GRAY_L, ec=PURPLE if v == 120 else GRAY,
            fs=9)
        arrow(ax, 10.35, y + 0.62, 10.75, 2.8, color=GRAY, lw=1.0)
    ax.text(6.5, 0.12, "… 행동 9개 모두 같은 방식", ha="center", fontsize=9, color=GRAY)
    box(ax, 10.75, 2.2, 1.65, 1.2, "가장 큰 값을\n주는 행동:\n위", fc=PURPLE, ec=PURPLE, color="white", weight="bold")
    return fig


def fig06_flow(plt):
    """알고리즘 1의 흐름: 한 판 동안 고르고, 판이 끝나면 거꾸로 적는다."""
    fig, ax = canvas(plt, 12.5, 6.2, 12.5, 6.2)
    ax.text(0.1, 5.95, "① 한 판 하는 동안 (걸음마다)", fontsize=11, weight="bold", va="center")
    xs = [0.1, 2.35, 4.6, 7.15, 9.7]
    labels = ["화면 $x_t$", "$s_t = \\phi(x_t)$\n(무작위 투영)", "행동마다\n$Q^{EC}(s_t, a)$ 어림\n(식 2)",
              "$a_t$ 고르기\n0.995: 가장 큰 행동\n0.005: 무작위", "환경\n보상 $r_t$, 다음 화면"]
    ws = [1.8, 1.8, 2.1, 2.1, 2.1]
    for x, w, t in zip(xs, ws, labels):
        is_env = t.startswith("환경")
        box(ax, x, 4.15, w, 1.35, t, fc=GRAY_L if is_env or t.startswith("화면") else PURPLE_L,
            ec=GRAY if is_env or t.startswith("화면") else PURPLE, fs=9.5)
    for i in range(4):
        arrow(ax, xs[i] + ws[i], 4.82, xs[i + 1], 4.82)
    arrow(ax, 10.75, 4.15, 0.95, 4.15, color=GRAY, rad=-0.18)
    ax.text(5.9, 3.0, "$(s_t, a_t, r_t)$를 이번 판 목록에 적어 두고, 다음 화면으로", ha="center", fontsize=9.5, color=GRAY)
    ax.text(0.1, 2.55, "② 판이 끝나면: 끝에서부터 거꾸로 $R_t = r_t + \\gamma R_{t+1}$ ($\\gamma = 1$), 그리고 식 1",
            fontsize=11, weight="bold", va="center")
    r = [0, 10, 0, 0, 50]
    R = np.cumsum(r[::-1])[::-1]
    for t in range(5):
        x = 0.3 + t * 1.75
        box(ax, x, 1.15, 1.45, 1.0, f"$t = {t + 1}$\n$r = {r[t]}$\n$R = {R[t]}$", fc="white", ec=PURPLE, fs=9.5)
        if t < 4:
            arrow(ax, x + 1.75, 1.65, x + 1.45, 1.65, color=PURPLE)
    ax.text(4.65, 0.8, "← 리턴을 뒤에서부터 더해 온다", ha="center", fontsize=9, color=PURPLE)
    box(ax, 9.15, 0.8, 3.25, 1.7, "버퍼 $a_t$에 $(s_t, R_t)$를 적는다\n· 있던 $s_t$: max(옛 값, $R_t$)\n"
        "· 없던 $s_t$: 새 줄 추가\n· 가득 차면 가장 오래 안 쓴 줄을 지움", fc=PURPLE_L, ec=PURPLE, fs=9.3, ha="left")
    arrow(ax, 8.95, 1.65, 9.15, 1.65, color=PURPLE)
    ax.text(0.1, 0.25, "평가: $Q^{EC}$ = 지금까지 본 최고 리턴 (식 1)      개선: $Q^{EC}$가 가장 큰 행동을 고른다 (ε-탐욕)",
            fontsize=9.5, color=GRAY)
    return fig


def fig11_code_map(plt):
    """episodic-control 저장소의 구조와 rlstudy/mfec.py의 대응."""
    fig, ax = canvas(plt, 12.5, 6.4, 12.5, 6.4)
    ax.text(0.1, 6.15, "episodic-control 저장소 (src/)", fontsize=11, weight="bold", va="center")
    ax.text(7.9, 6.15, "이 강의의 rlstudy/", fontsize=11, weight="bold", va="center")
    box(ax, 0.1, 5.05, 3.3, 0.8, "gui/  Tkinter 화면\n게임 고르기 · 설정 · 학습 보기", fc=GRAY_L, ec=GRAY, fs=9)
    box(ax, 0.1, 3.75, 3.3, 0.85, "trainer/  학습 루프\ntrainer.py · cli.py · logger.py", fc=GRAY_L, ec=GRAY, fs=9)
    arrow(ax, 1.75, 5.05, 1.75, 4.6)
    box(ax, 0.1, 0.1, 3.3, 3.15, "", fc="white", ec=PURPLE, lw=1.4)
    ax.text(0.25, 3.0, "rl/episodic/  MFEC (환경을 모른다)", fontsize=9.5, weight="bold", va="center")
    rl_files = [("config.py", "MFECConfig: 논문 값 기본값"), ("embedding.py", "RandomProjection: φ(x) = Ax"),
                ("qec_table.py", "LRU_KNN · QECTable: 식 1, 식 2"), ("agent.py", "MFECAgent: act · observe · end_episode")]
    for k, (f, d) in enumerate(rl_files):
        y = 2.45 - k * 0.6
        ax.text(0.3, y, f, fontsize=9, family="monospace", va="center", color=PURPLE)
        ax.text(0.3, y - 0.24, d, fontsize=8.5, va="center", color=INK)
    box(ax, 4.0, 0.1, 3.3, 3.15, "", fc="white", ec=GRAY, lw=1.4)
    ax.text(4.15, 3.0, "envs/  아타리 환경", fontsize=9.5, weight="bold", va="center")
    env_files = [("atari.py", "AtariEnv: 전처리, 목숨 = 에피소드"), ("config.py", "AtariConfig: 프레임 건너뛰기 4 …"),
                 ("reward.py", "보상 변환 · 죽음 벌점"), ("paper_results.py", "논문 점수 표(NEC 표 3)")]
    for k, (f, d) in enumerate(env_files):
        y = 2.45 - k * 0.6
        ax.text(4.2, y, f, fontsize=9, family="monospace", va="center", color=GRAY)
        ax.text(4.2, y - 0.24, d, fontsize=8.5, va="center", color=INK)
    arrow(ax, 1.75, 3.75, 1.75, 3.25)
    arrow(ax, 2.6, 3.75, 5.6, 3.25)
    # 오른쪽: rlstudy (같은 일을 하는 저장소 쪽 이름을 함께 적는다)
    mine = [(4.6, "mfec.py  ActionMemory", "↔ qec_table.py  LRU_KNN (행동 하나의 기억)"),
            (3.4, "mfec.py  MFEC · play_episode", "↔ agent.py  MFECAgent,  trainer.py  루프"),
            (2.2, "knn.py", "↔ embedding.py RandomProjection, qec_table.py 이웃 찾기"),
            (1.0, "atari.py  AtariEnv", "↔ envs/atari.py  AtariEnv (줄인 것)")]
    for y, f, d in mine:
        box(ax, 7.9, y, 4.5, 0.95, "", fc=PURPLE_L, ec=PURPLE)
        ax.text(8.05, y + 0.63, f, fontsize=9, family="monospace", va="center", color=PURPLE)
        ax.text(8.05, y + 0.3, d, fontsize=8.5, va="center", color=INK)
    ax.text(7.9, 0.5, "↔ 오른쪽 이름: 저장소에서 같은 일을 하는 부분", fontsize=8.5, color=GRAY)
    return fig


def draw_all(only=None):
    plt = setup()
    figs = {"fig01_restaurant_notebook.png": fig01_notebook, "fig02_knn_toy.png": fig02_knn_toy,
            "fig05_qec_buffers.png": fig05_buffers, "fig06_algorithm_flow.png": fig06_flow,
            "fig11_code_map.png": fig11_code_map}
    figs.update(DATA_FIGS)
    for name, fn in figs.items():
        if only and not any(o in name for o in only):
            continue
        save(fn(plt), name)


def fig03_frame_distances(plt):
    """실제 Ms. Pac-Man 화면 사이의 유클리드 거리."""
    f = json.load(open(FRAMES_JSON))
    ex = np.load(FRAMES_NPZ)
    e = f["examples"]
    fig = plt.figure(figsize=(12.5, 6.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05], hspace=0.35, wspace=0.25)
    imgs = [(ex["t"], "기준 화면 $x_t$"), (ex["t1"], f"한 걸음 뒤 $x_{{t+1}}$\n거리 {e['d_t_t1']:,.0f}"),
            (ex["far"], f"150걸음 뒤\n거리 {e['d_t_far']:,.0f}"), (ex["other"], f"다른 판의 화면\n거리 {e['d_t_other']:,.0f}")]
    for i, (im, t) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(t, fontsize=9.5)
        ax.axis("off")
    ax = fig.add_subplot(gs[0, 4])
    diff = np.abs(ex["t"].astype(int) - ex["t1"].astype(int))
    base = 0.78 + 0.22 * (ex["t"] / 255.0)
    rgb = np.repeat(base[..., None], 3, axis=2)
    rgb[diff > 0] = [0x6a / 255, 0x4c / 255, 0xe2 / 255]
    ax.imshow(rgb)
    ax.set_title(f"$x_t$와 $x_{{t+1}}$가 다른 픽셀\n{int((diff > 0).sum())}개 / 7,056개", fontsize=9.5)
    ax.axis("off")
    ax = fig.add_subplot(gs[1, :3])
    bins = np.linspace(0, 1500, 61)
    groups = [("d_consecutive", "한 걸음 차이", PURPLE), ("d_far_same_game", "같은 판, 100걸음 넘게 차이", GRAY),
              ("d_other_game", "다른 판", NAVY)]
    for k, lab, c in groups:
        v = np.array(f[k])
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=c, label=f"{lab} (중앙값 {np.median(v):,.0f})")
    ax.set_xlabel("두 화면 사이의 유클리드 거리 (84×84 픽셀, 밝기 0~255)")
    ax.set_ylabel("비율")
    ax.set_yticks([])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"무작위로 누른 {f['n_frames']:,}개 화면(4판)에서 잰 거리", fontsize=10)
    ax = fig.add_subplot(gs[1, 3:])
    gaps = sorted(int(g) for g in f["gap_median"])
    ax.plot(gaps, [f["gap_median"][str(g)] for g in gaps], "o-", color=PURPLE, lw=2, ms=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(gaps)
    ax.set_xticklabels([str(g) for g in gaps])
    ax.set_ylim(0, 1100)
    ax.axhline(np.median(f["d_other_game"]), color=NAVY, ls="--", lw=1.2)
    ax.text(gaps[0], np.median(f["d_other_game"]) + 25, "다른 판끼리의 중앙값", color=NAVY, fontsize=9)
    ax.set_xlabel("같은 판에서 몇 걸음 떨어진 화면인가")
    ax.set_ylabel("거리의 중앙값")
    ax.set_title("걸음 차이에 따른 거리", fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    return fig


def fig04_projection(plt):
    """무작위 투영: 원래 거리와 투영한 거리, 가장 가까운 11개가 남는 비율."""
    f = json.load(open(FRAMES_JSON))
    P = f["proj"]
    fig, axs = plt.subplots(1, 4, figsize=(13.4, 3.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    for ax, dim in zip(axs[:3], ["16", "64", "256"]):
        a, b = map(np.array, P["scatter"][dim])
        b = b / np.sqrt(int(dim))
        ax.scatter(a, b, s=4, color=PURPLE, alpha=0.35, lw=0)
        ax.plot([0, 1500], [0, 1500], color=GRAY, lw=1, ls="--")
        ax.set_xlim(0, 1500)
        ax.set_ylim(0, 1500)
        ax.set_aspect("equal")
        ax.set_title(f"{dim}차원: 상관 {P[dim]['corr']:.2f}\n±10% 안에 든 쌍 {P[dim]['within10'] * 100:.0f}%", fontsize=10)
        ax.set_xlabel("원래 거리 (7,056차원)")
        if dim == "16":
            ax.set_ylabel("투영한 거리 ÷ √차원")
    ax = axs[3]
    dims = ["16", "64", "256"]
    vals = [P[d]["overlap"] * 100 for d in dims]
    bars = ax.bar(dims, vals, color=[PURPLE_L, PURPLE, PURPLE_L], edgecolor=PURPLE, width=0.6)
    for bx, v, d in zip(bars, vals, dims):
        ax.text(bx.get_x() + bx.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=10)
    ax.axhline(f["overlap_chance"] * 100, color=GRAY, ls=":", lw=1.2)
    ax.text(-0.3, 93, f"점선: 아무렇게나 고른 11장 {f['overlap_chance'] * 100:.1f}%", ha="left", fontsize=8.5, color=GRAY)
    ax.set_ylim(0, 100)
    ax.set_xlabel("투영한 차원")
    ax.set_title("가장 가까운 11장이\n투영 뒤에도 남은 비율", fontsize=10)
    return fig


def lake_colors():
    return {"mc": (GRAY, "몬테카를로"), "q": (NAVY, "Q-학습"), "emax": (PURPLE, "가장 좋은 기록(MFEC 식 1)")}


def fig07_frozenlake(plt):
    """봄 초원길(미끄럽지 않은 길)에서 몇 판 만에 익혔나, 겨울 빙판길(미끄러운 길)의 학습 곡선. 1.4·1.5와 같은 숫자."""
    d = json.load(open(LAKE_JSON))
    C = lake_colors()
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axs[0]
    order = ["emax", "mc", "q"]
    for i, m in enumerate(order):
        v = np.array(d["solve"][m], float)
        bp = ax.boxplot(v, positions=[i], orientation="horizontal", widths=0.5, showfliers=False, patch_artist=True,
                        medianprops=dict(color=C[m][0], lw=2.5), boxprops=dict(facecolor="white", edgecolor=C[m][0]),
                        whiskerprops=dict(color=C[m][0]), capprops=dict(color=C[m][0]))
        ax.text(np.percentile(v, 75) + 8, i + 0.3, f"중앙값 {np.median(v):g}판", fontsize=9.5, color=INK, va="center")
    ax.axvline(48, color=TEAL, ls="--", lw=1.3)
    ax.text(50, 2.62, "무작위로 걸어 처음 성공: 중앙값 48판", color=INK, fontsize=9)
    ax.set_yticks(range(3))
    ax.set_yticklabels([C[m][1] for m in order])
    ax.set_ylim(-0.6, 2.85)
    ax.set_xlabel("길을 익힐 때까지 걸린 판 수 (200번 되풀이)")
    ax.set_title("봄 초원길(결정론적): 몇 판 만에 길을 익혔나", fontsize=10.5)
    ax = axs[1]
    for m in ["q", "mc", "emax"]:
        arr = np.array([[p[1] for p in cv] for cv in d["curves"][m]])
        x = [p[0] for p in d["curves"][m][0]]
        mean = arr.mean(0)
        ax.fill_between(x, arr.min(0), arr.max(0), color=C[m][0], alpha=0.08 if m == "mc" else 0.12, lw=0)
        ax.plot(x, mean, "o-", color=C[m][0], lw=2, ms=4)
        ax.text(x[-1] + 250, mean[-1] + (0.015 if m == "emax" else 0), f"{C[m][1]} {mean[-1]:.3f}", color=INK,
                fontsize=9.5, va="center")
    ax.axhline(0.743, color=TEAL, ls="--", lw=1.2)
    ax.text(1000, 0.765, "지도를 알 때의 최적 정책 0.743", color=INK, fontsize=9)
    ax.axhline(0.014, color=GRAY, ls=":", lw=1.2)
    ax.text(10250, 0.0, "무작위로 걷기 0.014", color=GRAY, fontsize=8.5, va="center")
    ax.set_xlim(0, 10000)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("학습한 판 수")
    ax.set_ylabel("탐욕 정책의 성공률 (1,000판)")
    ax.set_title("겨울 빙판길(확률적): 학습 곡선 (씨앗 5개의 평균, 띠는 최소~최대)", fontsize=10.5)
    ax.grid(axis="y", color="#eeeeee")
    return fig


def fig08_lucky_q(plt):
    """겨울 빙판길에서 배운 값: 참값 V*, Q-학습, 가장 좋은 기록(MFEC 식 1)."""
    d = json.load(open(LAKE_JSON))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("v", ["#ffffff", NAVY])
    desc = ["SFFF", "FHFH", "FFFH", "HFFG"]
    panels = [(np.array(d["V_star"]).reshape(4, 4), "참값 $V^*(s)$ (지도로 계산)"),
              (np.array(d["Q"]["q"]).max(2).mean(0).reshape(4, 4), "Q-학습: $\\max_a Q(s,a)$"),
              (np.array(d["Q"]["emax"]).max(2).mean(0).reshape(4, 4), "가장 좋은 기록: $\\max_a Q(s,a)$")]
    fig, axs = plt.subplots(1, 4, figsize=(13.4, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, (M, t) in zip(axs[:3], panels):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
        for r in range(4):
            for c in range(4):
                ch = desc[r][c]
                if ch == "H":
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#2f3640"))
                    ax.text(c, r, "구멍", ha="center", va="center", color="white", fontsize=8.5)
                elif ch == "G":
                    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=TEAL))
                    ax.text(c, r, "목표", ha="center", va="center", color="white", fontsize=9, weight="bold")
                else:
                    ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=9.5,
                            color="white" if M[r, c] > 0.55 else INK)
        ax.set_title(t, fontsize=10, pad=12)
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axs[3]
    acts = ["왼쪽", "아래", "오른쪽", "위"]
    qs = np.array(d["Q_star"])[0]
    qe = np.array(d["Q"]["emax"])[:, 0, :].mean(0)
    xx = np.arange(4)
    ax.bar(xx - 0.2, qs, 0.38, color="white", edgecolor=NAVY, label="참값 $Q^*$")
    ax.bar(xx + 0.2, qe, 0.38, color=PURPLE, edgecolor=PURPLE, label="가장 좋은 기록")
    for i in range(4):
        ax.text(i - 0.2, qs[i] + 0.02, f"{qs[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, qe[i] + 0.02, f"{qe[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels(acts)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("출발 칸의 행동 네 개", fontsize=10)
    return fig


def fig09_atari_scores(plt):
    """논문 점수: NEC 논문 표 3(1,000만 프레임)의 다섯 게임, 표 1의 사람 기준 점수 중앙값."""
    NEC_TABLE3, TABLE3_COLUMNS = PAPER_TABLE3, PAPER_COLUMNS
    HUMAN_NORMALISED_FRAMES, HUMAN_NORMALISED = PAPER_HN_FRAMES, PAPER_HN
    games = ["ms_pacman", "qbert", "riverraid", "frostbite", "space_invaders"]
    algs = [("A3C", "#bbbbbb"), ("Nature DQN", GRAY), ("MFEC", PURPLE), ("NEC", "#b3a5f0")]
    fig = plt.figure(figsize=(13.4, 6.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05], hspace=0.55, wspace=0.35)
    fig.text(0.5, 0.97, "NEC 논문 표 3: 1,000만 프레임 학습 뒤의 점수 (MFEC 논문의 다섯 게임)", ha="center", fontsize=11)
    for i, g in enumerate(games):
        ax = fig.add_subplot(gs[0, i])
        row = NEC_TABLE3[g]
        v = [row[1 + TABLE3_COLUMNS.index(a)] for a, _ in algs]
        ax.bar(range(4), v, color=[c for _, c in algs], width=0.7)
        for j, x in enumerate(v):
            ax.text(j, x + max(v) * 0.02, f"{x:,.0f}", ha="center", fontsize=7.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["A3C", "DQN", "MFEC", "NEC"], fontsize=8.5)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(row[0], fontsize=10)
        ax.set_ylim(0, max(v) * 1.15)
    ax = fig.add_subplot(gs[1, :3])
    x = np.array(HUMAN_NORMALISED_FRAMES) / 1e6
    for name, c in [("Nature DQN", GRAY), ("MFEC", PURPLE), ("NEC", "#b3a5f0")]:
        y = HUMAN_NORMALISED["median"][name]
        ax.plot(x, y, "o-", color=c, lw=2, ms=5)
        ax.text(x[-1] + 1.2, y[-1], {"Nature DQN": "DQN"}.get(name, name) + f" {y[-1]:.1f}", fontsize=9.5,
                va="center", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["1", "2", "4", "10", "20", "40"])
    ax.set_xlim(0, 47)
    ax.set_xlabel("학습한 프레임 수 (백만)")
    ax.set_ylabel("사람 기준 점수 (%), 57게임의 중앙값")
    ax.grid(axis="y", color="#eeeeee")
    ax.set_title("NEC 논문 표 1: 학습 초반일수록 MFEC가 크게 앞선다", fontsize=10)
    ax = fig.add_subplot(gs[1, 3:])
    w, n = PAPER_MFEC_WINS
    ax.barh([1, 0], [w, n - w], color=[PURPLE, GRAY], height=0.55)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for yy, v, lab in [(1, w, "MFEC가 더 높은 게임"), (0, n - w, "DQN이 더 높은 게임")]:
        ax.text(0.8, yy, lab, va="center", fontsize=9.5, color="white", weight="bold")
        ax.text(v + 0.5, yy, f"{v}게임", va="center", fontsize=10)
    ax.set_xlim(0, 45)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"1,000만 프레임에서 MFEC와 DQN 비교\n(NEC 논문 표 3, {n}게임)", fontsize=10)
    return fig


def fig10_short_run(plt):
    """13절: rlstudy/mfec.py로 Ms. Pac-Man을 짧게 학습한 결과."""
    d = json.load(open(RUN_JSON))
    eps = d["mfec"]
    games = [(e["steps"] * 4 / 1e3, e["game_score"]) for e in eps if e["game_over"]]
    rnd = [e["game_score"] for e in d["random"] if e["game_over"]]
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.9), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axs[0]
    gx, gy = np.array(games).T
    ax.scatter(gx, gy, s=12, color=PURPLE, alpha=0.45, lw=0)
    win = 20
    if len(gy) >= win:
        ma = np.convolve(gy, np.ones(win) / win, mode="valid")
        ax.plot(gx[win - 1:], ma, color=PURPLE, lw=2.2)
        ax.text(0.02, 0.97, f"굵은 선: 최근 {win}게임의 평균 (마지막 {ma[-1]:,.0f}점)", transform=ax.transAxes,
                fontsize=9, va="top", color=INK)
    ax.axhline(np.mean(rnd), color=GRAY, ls="--", lw=1.3)
    ax.text(gx[-1], np.mean(rnd) + 40, f"무작위로 누르기: 평균 {np.mean(rnd):,.0f}점 ({len(rnd)}게임)", fontsize=9,
            color=GRAY, ha="right", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set_ylim(0, max(gy) * 1.12)
    ax.set_xlabel("학습한 프레임 수 (천)")
    ax.set_ylabel("한 게임의 점수 (목숨 3개)")
    ax.set_title("게임마다의 점수 (점 하나 = 한 게임)", fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    ax = axs[1]
    x = np.array([e["steps"] * 4 / 1e3 for e in eps])
    ax.plot(x, [e["memory"] / 1e3 for e in eps], color=PURPLE, lw=2)
    ax.plot(x, [e["steps"] / 1e3 for e in eps], color=GRAY, lw=1.2, ls="--")
    ax.text(x[-1] * 0.5, eps[-1]["steps"] / 1e3 * 0.6, "지금까지의 걸음 수", color=GRAY, fontsize=9, ha="right")
    ax.text(x[-1] * 0.6, eps[-1]["memory"] / 1e3 * 0.45, "기억의 크기\n(행동 9개 합)", color=PURPLE, fontsize=9)
    ax.set_xlabel("학습한 프레임 수 (천)")
    ax.set_ylabel("개수 (천)")
    ax.set_title(f"기억은 계속 커진다: {eps[-1]['memory']:,}개", fontsize=10)
    ax.grid(axis="y", color="#eeeeee")
    ax = axs[2]
    upd = np.array([e["updates"] for e in eps], float)
    rep = np.array([e["repeats"] for e in eps], float)
    ax.plot(x, rep / np.maximum(upd, 1) * 100, color=PURPLE, lw=2, label="처음부터 누적")
    du, dr = np.diff(upd, prepend=0), np.diff(rep, prepend=0)
    k = 30
    ru = np.convolve(du, np.ones(k), "valid")
    rr = np.convolve(dr, np.ones(k), "valid")
    ax.plot(x[k - 1:], rr / ru * 100, color=PURPLE, lw=1, alpha=0.6, label=f"최근 {k}판(목숨 하나 = 한 판)")
    ax.axhline(50, color=TEAL, ls="--", lw=1.2)
    ax.text(x[0], 52, "논문: 약 50% (Ms. Pac-Man)", fontsize=9, color=INK, zorder=5,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set_ylim(0, 80)
    ax.set_xlabel("학습한 프레임 수 (천)")
    ax.set_ylabel("이미 적혀 있던 (상태, 행동) 비율 (%)")
    ax.set_title("같은 상태·행동이 다시 나온 비율", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(axis="y", color="#eeeeee")
    return fig


# 논문 값. episodic-control 저장소의 src/envs/paper_results.py(PDF와 대조한 값)에서 옮겨 적었다.
# NEC 논문(Pritzel et al. 2017) 부록 표 3 "Scores at 10 Million Frames"의 다섯 게임
PAPER_COLUMNS = ("A3C", "Nature DQN", "MFEC", "NEC")
PAPER_TABLE3 = {"ms_pacman": ("Ms. Pac-Man", 770.0, 1657.0, 3802.7, 4142.8),
                "qbert": ("Q*bert", 438.9, 2372.5, 12500.4, 7419.2),
                "riverraid": ("River Raid", 2312.6, 3144.9, 4195.0, 5498.1),
                "frostbite": ("Frostbite", 218.9, 339.1, 925.1, 2747.4),
                "space_invaders": ("Space Invaders", 201.0, 642.2, 2027.8, 1016.0)}
# 같은 표의 57게임 가운데 MFEC 점수가 Nature DQN보다 높은 게임 수(paper_results.NEC_TABLE3로 셈)
PAPER_MFEC_WINS = (34, 57)
# NEC 논문 표 1: 사람 기준 점수(%)의 57게임 중앙값
PAPER_HN_FRAMES = (1_000_000, 2_000_000, 4_000_000, 10_000_000, 20_000_000, 40_000_000)
PAPER_HN = {"median": {"MFEC": (12.8, 16.7, 26.6, 45.4, 55.9, 61.9), "NEC": (16.7, 27.8, 36.0, 54.6, 72.0, 83.3),
                       "Nature DQN": (-0.7, 0.0, 2.4, 15.7, 26.8, 52.7)}}

DATA_FIGS = {"fig03_frame_distances.png": fig03_frame_distances, "fig04_random_projection.png": fig04_projection,
             "fig07_frozenlake_mfec.png": fig07_frozenlake, "fig08_lucky_memory.png": fig08_lucky_q,
             "fig09_atari_scores.png": fig09_atari_scores, "fig10_short_run.png": fig10_short_run}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "figures"
    if cmd in ("figures", "fig"):
        draw_all(sys.argv[2:])
    if cmd == "run_atari":
        run_atari()
    elif cmd == "frozenlake":
        frozenlake()
    elif cmd == "frames":
        measure_frames()
    elif cmd == "check":
        check_against_episodic_control(*sys.argv[2:3])
