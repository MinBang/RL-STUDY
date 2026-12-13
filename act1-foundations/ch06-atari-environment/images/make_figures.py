"""1.6 아타리 오락실 — 그림과 본문 숫자를 만드는 코드.

저장소 맨 위 폴더에서 실행합니다(시간은 CPU로 1분 남짓).

    python3 act1-foundations/ch06-atari-environment/images/make_figures.py

그림 7장을 이 폴더에 저장하고, 본문에 쓴 숫자(무작위 에이전트 점수, 다시 나온 화면의 비율,
깜빡임 때문에 보이는 유령 수)를 화면에 찍습니다. 씨앗을 고정했으므로 다시 실행해도 같은 숫자가 나옵니다.
"""
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import koreanize_matplotlib  # noqa: F401  (그림 속 한글: 나눔고딕)
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))           # 저장소 맨 위(rlstudy가 있는 곳)
from rlstudy.atari import AtariEnv                  # noqa: E402

import gymnasium as gym                             # noqa: E402
import ale_py                                       # noqa: E402
gym.register_envs(ale_py)

# 색표(STYLE_GUIDE 6절)
PURPLE, PURPLE_L = "#6a4ce2", "#e4ddfb"
GRAY, GRAY_L = "#666666", "#efefef"
TEAL, TEAL_L = "#00b894", "#d4f3ec"
ORANGE, ORANGE_L = "#f47230", "#fde3d6"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# Ms. Pac-Man 화면의 색(ALE 팔레트). 유령 넷은 보통 때 이 색으로 그려진다.
GHOST_COLORS = {"주황": (180, 122, 48), "빨강": (200, 72, 72), "분홍": (198, 89, 179), "청록": (84, 184, 153)}
MS_PACMAN_COLOR = (210, 164, 74)


def save(fig, name):
    fig.savefig(HERE / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("저장:", name)


# --------------------------------------------------------------------------- 데이터
def record_raw_game(seed=0):
    """전처리 없이 한 판을 기록한다: 프레임마다 컬러·흑백 화면. 행동은 4프레임마다 무작위로 고른다."""
    env = gym.make("ALE/MsPacman-v5", frameskip=1, repeat_action_probability=0.0)
    env.reset(seed=seed)
    ale = env.unwrapped.ale
    rng = np.random.default_rng(seed)
    rgb, gray, steps = [], [], []          # steps[k] = k번째 걸음의 마지막 프레임 번호
    done = False
    while not done:
        a = int(rng.integers(9))
        for _ in range(4):
            obs, r, term, trunc, info = env.step(a)
            rgb.append(obs)
            gray.append(ale.getScreenGrayscale())
            if term or trunc:
                done = True
                break
        steps.append(len(rgb) - 1)
    return np.array(rgb), np.array(gray), steps


def ghosts_in(frame, min_pixels=20):
    """보통 색 유령 가운데 이 프레임에 그려진 것들: {이름: (행, 열) 중심}."""
    out = {}
    for name, c in GHOST_COLORS.items():
        ys, xs = np.nonzero((frame == np.array(c)).all(-1))
        if len(ys) > min_pixels:
            out[name] = (ys.mean(), xs.mean())
    return out


def centroid(frame, color):
    ys, xs = np.nonzero((frame == np.array(color)).all(-1))
    return ys.mean(), xs.mean()


def ghost_visibility(rgb, steps):
    """걸음마다 보이는 유령 수: 마지막 한 프레임 / 마지막 두 프레임 / 한 걸음의 네 프레임 전부.
    보통 색의 유령이 네 프레임 가운데 어디에든 있는 걸음만 센다."""
    one, two, four = [], [], []
    for k in steps:
        if k < 3:
            continue
        g_last, g_prev = set(ghosts_in(rgb[k])), set(ghosts_in(rgb[k - 1]))
        g_step = set().union(*[set(ghosts_in(rgb[j])) for j in range(k - 3, k + 1)])
        if not g_step:
            continue
        one.append(len(g_last))
        two.append(len(g_last | g_prev))
        four.append(len(g_step))
    one, two, four = np.array(one), np.array(two), np.array(four)
    return {"steps": len(steps), "counted": len(one), "one_mean": one.mean(), "two_mean": two.mean(),
            "one_all4": (one == 4).mean(), "two_all4": (two == 4).mean(), "four_all4": (four == 4).mean()}


def random_scores(n_games=100):
    """본문 7절의 코드와 같다: 목숨을 다 쓸 때까지를 한 판으로, 무작위로 n_games판."""
    env = AtariEnv("MsPacman", seed=0, life_loss_ends_episode=False)
    rng = np.random.default_rng(0)
    scores, lengths = [], []
    for game in range(n_games):
        obs = env.reset()
        score, steps = 0.0, 0
        while True:
            obs, reward, done, info = env.step(rng.integers(env.num_actions))
            score += reward
            steps += 1
            if done:
                break
        scores.append(score)
        lengths.append(steps)
    return np.array(scores), np.array(lengths)


def repeated_screens(n_games=100):
    """본문 8절의 코드와 같다. 목숨을 시작하고 몇 번째 걸음인지(t)와, 그 화면이 앞에서 나온 적 있는지를 모은다."""
    env = AtariEnv("MsPacman", seed=0)
    rng = np.random.default_rng(0)
    seen = set()
    ts, again_list, distinct_curve = [], [], []
    games, t = 0, 0
    obs = env.reset()
    while games < n_games:
        obs, reward, done, info = env.step(rng.integers(env.num_actions))
        t += 1
        key = hash(obs.tobytes())
        again = key in seen
        seen.add(key)
        ts.append(t)
        again_list.append(again)
        distinct_curve.append(len(seen))
        if done:
            games += info["game_over"]
            obs = env.reset()
            t = 0
    return np.array(ts), np.array(again_list), np.array(distinct_curve)


def first_divergence(make_state, steps=150):
    """make_state()로 같은 출발을 두 번 만들고, 왼쪽(3)만 누른 쪽과 오른쪽(2)만 누른 쪽의 관측이
    처음 달라지는 걸음을 돌려준다. 그 전까지는 조이스틱이 먹히지 않은 것이다."""
    runs = []
    for a in (3, 2):
        env = make_state()
        seq = []
        for _ in range(steps):
            obs, r, done, info = env.step(a)
            seq.append(obs)
            if done:
                break
        runs.append(seq)
    for i, (x, y) in enumerate(zip(*runs)):
        if not np.array_equal(x, y):
            return i + 1
    return None


def input_delay():
    """5절: 게임을 시작한 뒤, 그리고 목숨을 잃고 다시 시작한 뒤 몇 걸음 동안 조이스틱이 먹히지 않는가."""
    def fresh_game():
        env = AtariEnv("MsPacman", seed=0, noop_max=0)
        env.reset()
        return env
    start = first_divergence(fresh_game)

    # 무작위로 두다가 목숨을 잃을 때마다 그 자리(에뮬레이터 상태)를 저장해 두고 되돌려 본다
    env = AtariEnv("MsPacman", seed=0)
    rng = np.random.default_rng(0)
    env.reset()
    after = []
    while True:
        obs, r, done, info = env.step(int(rng.integers(env.num_actions)))
        if not done:
            continue
        if info["game_over"]:
            break
        env.reset()
        saved = (env.ale.cloneState(), env.frames.copy(), env.n_frames, env.lives)

        def restore():
            env.ale.restoreState(saved[0])
            env.frames[:] = saved[1]
            env.n_frames, env.lives = saved[2], saved[3]
            return env
        after.append(first_divergence(restore))
        restore()
    print(f"[5절] 조이스틱이 먹히기 시작하는 걸음: 게임 시작(시작 NOOP 0) {start}걸음째, "
          f"목숨을 잃은 뒤 {after}걸음째")


def check_episodic_control(repo="/home/user/minbang/episodic-control"):
    """6절: episodic-control 저장소(https://github.com/MinBang/episodic-control)의 AtariEnv와 rlstudy의
    AtariEnv가 같은 일을 하는지 확인한다. 시작 NOOP 수(무작위)와 화면 자르기를 0으로 맞추고, 같은 무작위
    행동 열로 3게임을 두며 관측·게임 보상·에피소드 끝 신호를 걸음마다 비교한다. 저장소가 없으면 건너뛴다."""
    src = Path(repo) / "src"
    if not src.exists():
        print("[6절] episodic-control 저장소가 없어 비교를 건너뜀:", repo)
        return
    sys.path.insert(0, str(src))
    from envs.atari import AtariEnv as ECAtariEnv
    from envs.config import AtariConfig
    ec = ECAtariEnv("MsPacman", AtariConfig(noop_max=0, crop_top=0, crop_bottom=0), seed=0)
    rs = AtariEnv("MsPacman", seed=0, noop_max=0)
    rng = np.random.default_rng(7)
    o1, _ = ec.reset()
    o2 = rs.reset()
    diffs, steps, games = int(not np.array_equal(o1, o2)), 0, 0
    while games < 3:
        a = int(rng.integers(rs.num_actions))
        e, r = ec.step(a), rs.step(a)
        steps += 1
        diffs += int(not np.array_equal(e[0], r[0]) or e[4]["raw_reward"] != r[1] or e[2] != r[2])
        if r[2]:
            games += r[3]["game_over"]
            o1, _ = ec.reset()
            o2 = rs.reset()
            diffs += int(not np.array_equal(o1, o2))
    print(f"[6절] episodic-control 저장소의 AtariEnv와 비교: 3게임 {steps}걸음, 다른 곳 {diffs}군데, 행동 이름 같음 "
          f"{ec.action_meanings == rs.actions}")


# --------------------------------------------------------------------------- 그림 1
def fig01_arcade_player(screen):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax.set_xlim(0, 11)
    ax2.set_xlim(-0.2, 10.4)
    ax2.set_ylim(1.5, 8.5)
    ax.set_ylim(0, 10)
    for a in (ax, ax2):
        a.axis("off")
        a.set_aspect("equal")

    # 오락실 게임기
    top = 4.25 + 2.9 * 210 / 160
    ax.add_patch(FancyBboxPatch((4.4, 0.3), 4.0, 9.0, boxstyle="round,pad=0.05,rounding_size=0.25",
                                fc=GRAY_L, ec=GRAY, lw=2))
    ax.text(6.4, 8.85, "Ms. Pac-Man", ha="center", va="center", fontsize=13, color=GRAY, fontweight="bold")
    ax.imshow(screen, extent=(4.95, 7.85, 4.25, top), zorder=3, interpolation="nearest")
    ax.add_patch(Rectangle((4.4, 2.6), 4.0, 1.0, fc="white", ec=GRAY, lw=1.5))
    ax.plot([5.6, 5.6], [3.1, 3.75], color=GRAY, lw=4, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((5.6, 3.85), 0.2, fc=ORANGE, ec=GRAY, zorder=5))
    ax.text(7.3, 3.1, "조이스틱\n9방향", ha="center", va="center", fontsize=10, color=GRAY)

    # 게임하는 사람
    ax.add_patch(Circle((1.0, 6.5), 0.6, fc=PURPLE_L, ec=PURPLE, lw=2))
    ax.add_patch(Circle((1.25, 6.6), 0.07, fc=PURPLE, ec=PURPLE))
    ax.add_patch(FancyBboxPatch((0.3, 2.4), 1.4, 3.3, boxstyle="round,pad=0.05,rounding_size=0.4",
                                fc=PURPLE_L, ec=PURPLE, lw=2))
    ax.plot([1.6, 3.6, 5.45], [4.0, 3.2, 3.8], color=PURPLE, lw=3, solid_capstyle="round")
    ax.text(1.0, 1.6, "게임하는 사람", ha="center", fontsize=11, color=PURPLE)

    # 화살표: ① 관측, ② 행동, ③ 보상
    ax.annotate("", xy=(1.7, 6.6), xytext=(4.9, 6.6), arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.8))
    ax.text(3.0, 6.85, "① 화면을 본다", ha="center", fontsize=10)
    ax.annotate("", xy=(1.85, 4.75), xytext=(4.9, 4.55),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.8))
    ax.text(3.0, 5.0, "③ 점수를 본다", ha="center", fontsize=10, color=TEAL)
    ax.text(3.1, 2.85, "② 조이스틱을\n움직인다", ha="center", va="top", fontsize=10, color=PURPLE)

    # 읽지 않는 설명서
    ax.add_patch(Rectangle((9.1, 6.3), 1.15, 1.5, fc="white", ec=GRAY, lw=1.2))
    for yy in (7.4, 7.1, 6.8, 6.5):
        ax.plot([9.25, 10.1], [yy, yy], color="#bbbbbb", lw=1)
    ax.plot([9.05, 10.3], [6.25, 7.85], color=ORANGE, lw=2.5)
    ax.plot([9.05, 10.3], [7.85, 6.25], color=ORANGE, lw=2.5)
    ax.text(9.68, 5.95, "규칙 설명서는\n읽지 않는다", ha="center", va="top", fontsize=9.5, color=ORANGE)
    ax.set_title("오락실: 몇 판 해 보면 익힌다", fontsize=13)

    # 오른쪽: 같은 고리를 코드로
    ax2.add_patch(FancyBboxPatch((0.1, 3.3), 2.4, 3.0, boxstyle="round,pad=0.1", fc=PURPLE_L, ec=PURPLE, lw=2))
    ax2.text(1.3, 4.8, "에이전트\n(프로그램)", ha="center", va="center", fontsize=12)
    ax2.add_patch(FancyBboxPatch((7.5, 3.3), 2.65, 3.0, boxstyle="round,pad=0.1", fc=GRAY_L, ec=GRAY, lw=2))
    ax2.text(8.83, 4.8, "환경\nALE 에뮬레이터\n+ 게임 ROM", ha="center", va="center", fontsize=11)
    arrows = [(5.75, GRAY, "←", "① 관측: 화면\n(210×160, 줄여서 84×84)"),
              (4.75, TEAL, "←", "③ 보상: 점수가 오른 만큼"),
              (3.75, PURPLE, "→", "② 행동: 9가지 가운데 하나")]
    for y, color, d, text in arrows:
        x0, x1 = (7.4, 2.6) if d == "←" else (2.6, 7.4)
        ax2.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18, color=color, lw=1.8))
        ax2.text(5.0, y + 0.12, text, ha="center", va="bottom", fontsize=9.5, color="black" if color == GRAY else color)
    ax2.set_title("강화학습: 같은 고리를 코드로", fontsize=13)
    save(fig, "fig01_arcade_player.png")


# --------------------------------------------------------------------------- 그림 2
def fig02_first_screen(rgb, gray):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"wspace": 0.75})
    ax.imshow(rgb, interpolation="nearest")
    ax2.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title('컬러: obs_type="rgb"\n210×160×3 = 숫자 100,800개', fontsize=11.5)
    ax2.set_title('흑백: obs_type="grayscale"\n210×160 = 숫자 33,600개', fontsize=11.5)
    for a in (ax, ax2):
        a.set_xticks([0, 80, 159])
        a.set_yticks([0, 105, 209])
        a.tick_params(labelsize=8)

    pac = centroid(rgb, MS_PACMAN_COLOR)
    name, ghost = min(ghosts_in(rgb).items(), key=lambda kv: kv[1][1])     # 가장 왼쪽 유령
    score = centroid(rgb, (195, 144, 61))
    ys, xs = np.nonzero((rgb == np.array((187, 187, 53))).all(-1))
    life = (ys[xs < xs.min() + 10].mean(), xs[xs < xs.min() + 10].mean())
    # (글, 가리킬 곳 (행, 열), 글을 놓을 곳 (행, 열))
    labels = [("유령\n(닿으면 목숨을 잃는다)", ghost, (62, -80)),
              ("Ms. Pac-Man\n(내가 움직이는 주인공)", pac, (118, -80)),
              ("먹이 (하나에 10점)", (163.5, 9.5), (160, -80)),
              ("남은 목숨", life, (192, -80)),
              ("파워 알 (50점)\n먹으면 잠시 동안\n유령을 잡을 수 있다", (17, 149.5), (30, 232)),
              ("점수", score, (196, 232))]
    for text, (y, x), (ty, tx) in labels:
        ax.annotate(text, xy=(x, y), xytext=(tx, ty), fontsize=9.5, ha="center", va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.3, shrinkA=2, shrinkB=3),
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=ORANGE, lw=1))
    save(fig, "fig02_first_screen.png")


# --------------------------------------------------------------------------- 그림 3
def fig03_frame_skip_timeline():
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.set_xlim(-2.8, 12.3)
    ax.set_ylim(-0.1, 6.8)
    ax.axis("off")
    names = ["왼쪽", "위", "오른쪽"]
    rows = {"frame": 6.45, "choice": 5.65, "exec0": 4.6, "exec25": 3.5, "reward": 1.75, "obs": 0.55}
    ax.text(-2.7, rows["frame"], "프레임 번호 (1프레임 = 1/60초)", va="center", fontsize=10, color=GRAY)
    ax.text(-2.7, rows["choice"], "에이전트가 고른 행동", va="center", fontsize=10.5)
    ax.text(-2.7, rows["exec0"], "실제로 들어간 행동\n(끈적한 행동 0, 이 강의)", va="center", fontsize=10)
    ax.text(-2.7, rows["exec25"], "실제로 들어간 행동\n(v5 기본, 끈적한 행동 0.25)", va="center", fontsize=10)
    ax.text(-2.7, rows["reward"], "프레임마다 보상", va="center", fontsize=10.5)
    ax.text(-2.7, rows["obs"], "에이전트가 받는 것", va="center", fontsize=10.5)
    frame_rewards = [0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 10, 10]
    exec25 = ["왼쪽"] * 4 + ["왼쪽", "위", "위", "위"] + ["오른쪽"] * 4
    for f in range(12):
        step = f // 4
        ax.text(f + 0.5, rows["frame"], f"{f + 1}", ha="center", va="center", fontsize=9.5, color=GRAY)
        for key, label in (("exec0", names[step]), ("exec25", exec25[f])):
            late = key == "exec25" and label != names[step]
            ax.add_patch(Rectangle((f + 0.05, rows[key] - 0.4), 0.9, 0.8,
                                   fc=ORANGE_L if late else PURPLE_L, ec=ORANGE if late else PURPLE, lw=1.2))
            ax.text(f + 0.5, rows[key], label, ha="center", va="center", fontsize=9)
        r = frame_rewards[f]
        ax.add_patch(Rectangle((f + 0.05, rows["reward"] - 0.35), 0.9, 0.7,
                               fc=TEAL_L if r else "white", ec=TEAL if r else "#cccccc", lw=1))
        ax.text(f + 0.5, rows["reward"], f"+{r}" if r else "0", ha="center", va="center", fontsize=9)
    for step in range(3):
        x0 = step * 4
        ax.add_patch(Circle((x0 + 0.5, rows["choice"]), 0.25, fc=PURPLE, ec=PURPLE))
        ax.text(x0 + 0.95, rows["choice"], f"{step + 1}번째 걸음: {names[step]}", va="center", fontsize=10)
        ax.plot([x0, x0], [0.0, 6.15], color=GRAY, lw=1, ls=(0, (3, 3)))
        total = sum(frame_rewards[x0:x0 + 4])
        ax.add_patch(FancyBboxPatch((x0 + 0.15, rows["obs"] - 0.42), 3.7, 0.84, boxstyle="round,pad=0.02",
                                    fc=GRAY_L, ec=GRAY, lw=1))
        ax.text(x0 + 2.0, rows["obs"], f"보상 {total} (4프레임의 합)\n관측 = max(프레임 {x0 + 3}, {x0 + 4}) → 84×84",
                ha="center", va="center", fontsize=9)
    ax.plot([12, 12], [0.0, 6.15], color=GRAY, lw=1, ls=(0, (3, 3)))
    ax.annotate("새 행동이 늦게 들어갔다: 프레임마다 25% 확률로 직전 행동이 한 프레임 더 이어진다",
                xy=(4.5, rows["exec25"] - 0.42), xytext=(4.35, 2.6), fontsize=9.5, color=ORANGE,
                ha="left", va="center", arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.2),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=ORANGE, lw=1))
    ax.set_title("한 걸음 = 4프레임: 같은 행동을 4번 넣고, 보상은 더하고, 마지막 두 프레임으로 관측을 만든다\n"
                 "초당 60프레임 → 초당 15걸음", fontsize=11.5)
    save(fig, "fig03_frame_skip_timeline.png")


# --------------------------------------------------------------------------- 그림 4
def fig04_flicker(rgb, gray, k):
    prev, last = gray[k - 1], gray[k]
    pooled = np.maximum(prev, last)
    g_prev, g_last = ghosts_in(rgb[k - 1]), ghosts_in(rgb[k])
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 6.2))
    panels = [(prev, g_prev, f"프레임 t$-$1: 유령 {len(g_prev)}마리"),
              (last, g_last, f"프레임 t: 다른 유령 {len(g_last)}마리"),
              (pooled, {**g_prev, **g_last}, f"두 프레임의 최댓값: 유령 {len({**g_prev, **g_last})}마리")]
    every = {**g_prev, **g_last}
    for ax, (img, shown, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        for name, (y, x) in every.items():
            visible = name in shown
            ax.add_patch(Circle((x, y), 9, fill=False, lw=2, ec=PURPLE if visible else ORANGE,
                                ls="-" if visible else (0, (2, 2))))
            ax.text(x, y + 16 if y < 150 else y - 14, name if visible else f"{name}: 없음",
                    ha="center", va="center", fontsize=8.5, color=PURPLE if visible else ORANGE,
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    save(fig, "fig04_flicker.png")


# --------------------------------------------------------------------------- 그림 5
def fig05_preprocessing_pipeline(rgb, gray, k):
    pooled = np.maximum(gray[k - 1], gray[k])
    small = np.asarray(Image.fromarray(pooled).resize((84, 84), Image.BILINEAR))
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.4), gridspec_kw={"width_ratios": [160, 160, 160, 210],
                                                                    "wspace": 0.35})
    axes[0].imshow(rgb[k], interpolation="nearest")
    axes[1].imshow(gray[k], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[2].imshow(pooled, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[3].imshow(small, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    titles = ["원본 컬러\n210×160×3 = 100,800개", "① 흑백\n210×160 = 33,600개",
              "② 마지막 두 프레임의 최댓값\n210×160 = 33,600개", "③ 84×84로 줄이기\n84×84 = 7,056개"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=11.5)
        ax.set_xticks([])
        ax.set_yticks([])
    for i in range(3):
        a, b = axes[i], axes[i + 1]
        p0 = a.get_position()
        p1 = b.get_position()
        fig.patches.append(FancyArrowPatch((p0.x1 + 0.004, 0.5), (p1.x0 - 0.004, 0.5), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=18, color=PURPLE, lw=2))
    save(fig, "fig05_preprocessing_pipeline.png")


# --------------------------------------------------------------------------- 그림 6
def fig06_random_scores(scores, lengths):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax.hist(scores, bins=np.arange(50, 1001, 50), color=PURPLE, ec="white")
    ax.axvline(scores.mean(), color=GRAY, ls="--", lw=1.5)
    ax.text(scores.mean() + 15, ax.get_ylim()[1] * 0.92, f"평균 {scores.mean():.1f}점", fontsize=10.5)
    ax.set_xlabel("한 판(목숨 셋)의 점수")
    ax.set_ylabel("판 수")
    ax.set_title(f"무작위 에이전트 {len(scores)}판의 점수", fontsize=12)
    ax2.hist(lengths, bins=np.arange(350, 826, 25), color=PURPLE, ec="white")
    ax2.axvline(lengths.mean(), color=GRAY, ls="--", lw=1.5)
    ax2.annotate(f"평균 {lengths.mean():.1f}걸음\n(약 {4 * lengths.mean() / 60:.0f}초)",
                 xy=(lengths.mean(), ax2.get_ylim()[1] * 0.8), xytext=(lengths.mean() + 110, ax2.get_ylim()[1] * 0.8),
                 fontsize=10.5, va="center", arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
    ax2.set_xlabel("한 판의 걸음 수 (1걸음 = 4프레임 = 1/15초)")
    ax2.set_ylabel("판 수")
    ax2.set_title("한 판의 길이", fontsize=12)
    save(fig, "fig06_random_scores.png")


# --------------------------------------------------------------------------- 그림 7
def fig07_state_count(ts, again, n_distinct):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    digits = [2, len(str(n_distinct)), math.floor(7056 * math.log10(256)) + 1]
    labels = ["초원길·빙판길의\n상태 16가지", f"무작위 100판에서 본\n서로 다른 화면 {n_distinct:,}가지",
              "84×84 흑백 화면이 될 수 있는\n가짓수 $256^{7056}$"]
    colors = [GRAY, PURPLE, ORANGE]
    ypos = [2, 1, 0]
    ax.barh(ypos, digits, color=colors, height=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1, 3e5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10)
    for lab in ax.get_yticklabels():
        lab.set_linespacing(1.5)                    # 윗줄 글자와 $256^{7056}$의 위첨자가 겹치지 않게
    for y, d in zip(ypos, digits):
        ax.text(d * 1.25, y, f"{d:,}자리 수", va="center", fontsize=10.5)
    ax.set_xlabel("가짓수를 적는 데 필요한 자릿수 (로그 눈금)")
    ax.set_title("상태가 몇 가지인가", fontsize=12)

    bins = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 100), (101, 200), (201, 10**6)]
    names = ["1~10", "11~20", "21~30", "31~40", "41~50", "51~60", "61~100", "101~200", "201~"]
    ratios = [again[(ts >= lo) & (ts <= hi)].mean() for lo, hi in bins]
    xs = np.arange(len(bins))
    ax2.bar(xs, ratios, color=[GRAY if hi <= 60 else PURPLE for lo, hi in bins], width=0.7)
    for x, r in zip(xs, ratios):
        ax2.text(x, r + 0.015, f"{r:.0%}", ha="center", fontsize=9.5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names, fontsize=9.5, rotation=30, ha="right")
    ax2.set_ylim(0, 1.22)
    ax2.set_xlabel("목숨을 시작한 뒤 몇 번째 걸음인가")
    ax2.set_ylabel("앞에서 본 화면과 똑같은 비율")
    ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.axvline(5.5, color=GRAY, ls="--", lw=1)
    ax2.text(2.5, 1.2, "준비 시간이 낀 구간\n(조이스틱이 먹히지 않는 몇 초)", ha="center", va="top", fontsize=9.5, color=GRAY)
    ax2.text(7.0, 1.2, "직접 움직이는 구간", ha="center", va="top", fontsize=9.5, color=PURPLE)
    ax2.set_title("같은 화면이 다시 나왔나 (무작위 100판)", fontsize=12)
    save(fig, "fig07_state_count.png")


# --------------------------------------------------------------------------- 실행
if __name__ == "__main__":
    rgb, gray, steps = record_raw_game(seed=0)
    print(f"기록한 판: {len(steps)}걸음, {len(rgb)}프레임")

    # 그림 2: 150걸음째 화면 / 그림 4·5: 마지막 두 프레임에 서로 다른 유령 둘씩이 보이는 걸음(443걸음째)
    first_screen = steps[150]
    flicker = steps[443]
    assert len(ghosts_in(rgb[flicker])) == 2 and len(ghosts_in(rgb[flicker - 1])) == 2
    fig01_arcade_player(rgb[first_screen])
    fig02_first_screen(rgb[first_screen], gray[first_screen])
    fig03_frame_skip_timeline()
    fig04_flicker(rgb, gray, flicker)
    fig05_preprocessing_pipeline(rgb, gray, flicker)

    vis = ghost_visibility(rgb, steps)
    print(f"[4절] 유령이 보인 걸음 {vis['counted']}/{vis['steps']}: 마지막 한 프레임에 평균 {vis['one_mean']:.2f}마리"
          f"(넷 다 {vis['one_all4']:.0%}), 마지막 두 프레임의 최댓값에 평균 {vis['two_mean']:.2f}마리"
          f"(넷 다 {vis['two_all4']:.0%}), 네 프레임 전부에서 넷 다 {vis['four_all4']:.0%}")

    input_delay()
    check_episodic_control()

    scores, lengths = random_scores(100)
    print(f"[7절] 점수 평균 {scores.mean():.1f}, 중앙값 {np.median(scores):.0f}, 최저 {scores.min():.0f}, "
          f"최고 {scores.max():.0f}, 표준편차 {scores.std():.1f} / 걸음 평균 {lengths.mean():.1f} "
          f"({lengths.min()}~{lengths.max()}) / 첫 30판 평균 {scores[:30].mean():.1f}")
    print(f"      300점 이하인 판 {np.mean(scores <= 300):.0%}, 500점 넘은 판 {np.sum(scores > 500)}판")
    fig06_random_scores(scores, lengths)

    ts, again, distinct = repeated_screens(100)
    early = ts <= 60
    print(f"[8절] 걸음 {len(ts)}, 서로 다른 화면 {distinct[-1]}, 다시 나온 비율 {again.mean():.1%} "
          f"(처음 60걸음 {again[early].mean():.1%}, 그 뒤 {again[~early].mean():.1%}), "
          f"256^7056 = 10^{7056 * math.log10(256):.2f}")
    fig07_state_count(ts, again, int(distinct[-1]))
