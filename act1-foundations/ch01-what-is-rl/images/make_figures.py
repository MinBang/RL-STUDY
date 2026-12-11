"""1.1 README의 그림을 그리고, 본문의 숫자를 계산하는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-foundations/ch01-what-is-rl/images/make_figures.py          # 그림 일곱 장 + 숫자
    python act1-foundations/ch01-what-is-rl/images/make_figures.py numbers  # 숫자만

개념 그림: fig01(보리의 '앉아' 훈련), fig02(에이전트와 환경의 고리), fig03(보상 해킹 보트), fig04(간식 통 세 개)
구조 그림: fig06(ε-탐욕이 통을 고르는 두 갈래 길과 통마다 뽑힐 확률)
수치 그림: fig05(한 번의 실험에서 본 탐욕과 ε-탐욕), fig07(2,000번 되풀이한 평균 곡선)
간식 통 실험은 rlstudy.bandit(run_bandit, average_curve)을 그대로 씁니다. 씨앗을 고정했으므로 다시 실행해도 같은 숫자가 나옵니다.
'직접 계산해 보기'의 기록(누른 통과 받은 간식)도 run_bandit과 같은 난수 순서로 뽑은 실제 기록입니다(steps_table).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import sys
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from rlstudy.bandit import average_curve, run_bandit  # noqa: E402

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
AGENT, AGENT_LIGHT = "#6a4ce2", "#e4ddfb"
REWARD, REWARD_LIGHT = "#00b894", "#d4f3ec"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
FADED = "#b3b3b3"

PROBS = [0.2, 0.5, 0.8]          # 통 A, B, C에서 간식이 나올 확률(보리는 모른다)
JARS = ["A", "B", "C"]
JAR_COLORS = ["#999999", AGENT, REWARD]   # 통 A(중립 회색), 통 B(보라), 통 C(가장 좋은 통, 청록)
STEPS, RUNS = 2000, 2000
EPSILONS = [0.0, 0.01, 0.1]
EPS_COLORS = {0.0: DANGER, 0.01: REWARD, 0.1: AGENT}

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})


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


def dog(ax, x, y, s=1.0, happy=False):
    """강아지 보리의 얼굴. (x, y)는 얼굴 가운데, s는 크기."""
    for side in (-1, 1):   # 늘어진 귀
        ax.add_patch(Ellipse((x + side * 0.42 * s, y + 0.05 * s), 0.32 * s, 0.62 * s, angle=side * 18,
                             fc=AGENT, ec=AGENT, lw=1.0, zorder=3))
    ax.add_patch(Circle((x, y), 0.45 * s, fc=AGENT_LIGHT, ec=AGENT, lw=1.4, zorder=4))
    for side in (-1, 1):   # 눈
        ax.add_patch(Circle((x + side * 0.16 * s, y + 0.1 * s), 0.05 * s, fc=INK, ec=INK, zorder=5))
    ax.add_patch(Ellipse((x, y - 0.1 * s), 0.16 * s, 0.11 * s, fc=INK, ec=INK, zorder=5))   # 코
    t = np.linspace(np.pi * 1.15, np.pi * 1.85, 20)    # 입
    r = 0.14 * s if happy else 0.1 * s
    ax.plot(x + r * np.cos(t), y - 0.12 * s + r * np.sin(t) + (0.02 * s if happy else 0.05 * s),
            color=INK, lw=1.0, zorder=5)


def bone(ax, x, y, s=1.0, fc=REWARD, ec=REWARD):
    """간식(뼈다귀 모양). (x, y)는 가운데."""
    ax.add_patch(Rectangle((x - 0.25 * s, y - 0.06 * s), 0.5 * s, 0.12 * s, fc=fc, ec=ec, lw=1.0, zorder=4))
    for dx in (-0.25, 0.25):
        for dy in (-0.07, 0.07):
            ax.add_patch(Circle((x + dx * s, y + dy * s), 0.08 * s, fc=fc, ec=ec, lw=1.0, zorder=4))


def jar(ax, x, y, w=1.3, h=1.6, label="", mark="?", fc="white", ec=INK_2, mark_color=INK):
    """간식 통. (x, y)는 통 바닥의 가운데."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=fc, ec=ec, lw=1.6, zorder=3))
    ax.add_patch(FancyBboxPatch((x - w / 2 - 0.08, y + h - 0.02), w + 0.16, 0.26,
                                boxstyle="round,pad=0,rounding_size=0.06", fc=ec, ec=ec, lw=1.0, zorder=4))
    if mark:
        ax.text(x, y + h * 0.48, mark, ha="center", va="center", fontsize=26, color=mark_color,
                weight="bold", zorder=5)
    if label:
        ax.text(x, y + h + 0.48, label, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")


# ---------------------------------------------------------------- 개념 그림
def fig01_dog_training():
    """보리의 '앉아' 훈련: 정답을 알려 주지 않고, 앉았을 때만 간식을 준다."""
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(-0.3, 5.5)
    ax.axis("off")

    tries = [("1번째", "빙글 돌기", False), ("2번째", "짖기", False), ("3번째", "엎드리기", False),
             ("4번째", "앉기", True), ("…", "", None), ("30번째", "바로 앉기", True)]
    xs = [2.75, 4.65, 6.55, 8.45, 9.9, 11.35]
    # 주인의 말(매번 같은 말, 정답은 알려 주지 않는다)
    box(ax, 0.1, 3.4, 1.45, 0.95, "주인:\n'앉아!'", fc=NEUTRAL_FILL, ec=INK_2, fs=11, r=0.1)
    ax.text(0.82, 3.05, "매번 같은 말", ha="center", fontsize=9.5, color=INK_2)
    ax.text(0.82, 2.72, "정답은 안 알려 줌", ha="center", fontsize=9.5, color=INK_2)
    arrow(ax, (1.6, 3.87), (1.85, 3.87), color=INK_2, lw=1.4)
    for (when, act, treat), x in zip(tries, xs):
        if treat is None:
            ax.text(x, 3.6, "…", ha="center", va="center", fontsize=22, color=INK_2)
            continue
        box(ax, x - 0.82, 2.05, 1.64, 3.2, fc="white", ec=FADED, lw=1.0, r=0.08)
        ax.text(x, 4.95, when, ha="center", va="center", fontsize=10.5, color=INK_2)
        dog(ax, x, 4.05, s=0.95, happy=bool(treat))
        ax.text(x, 3.2, act, ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
        if treat:
            bone(ax, x, 2.62, s=0.9)
            ax.text(x, 2.28, "간식 1", ha="center", va="center", fontsize=10, color=INK)
        else:
            ax.text(x, 2.5, "간식 없음 (0)", ha="center", va="center", fontsize=10, color=INK_2)
    arrow(ax, (1.95, 1.75), (12.2, 1.75), color=INK_2, lw=1.2)
    ax.text(7.05, 1.45, "시도가 쌓일수록 간식을 받은 몸짓(앉기)이 더 자주 나온다 — 효과의 법칙", ha="center",
            fontsize=10.5, color=INK)

    # 아래 줄: 강화학습의 말로 옮기기
    terms = [("보리", "에이전트", AGENT_LIGHT, AGENT), ("주인과 방", "환경", NEUTRAL_FILL, INK_2),
             ("'앉아'라는 말", "상태", NEUTRAL_FILL, INK_2), ("보리의 몸짓", "행동", AGENT_LIGHT, AGENT),
             ("간식", "보상", REWARD_LIGHT, REWARD)]
    w, gap = 2.1, 0.3
    x0 = (12.4 - (5 * w + 4 * gap)) / 2
    for i, (a, b, fc, ec) in enumerate(terms):
        x = x0 + i * (w + gap)
        box(ax, x, 0.05, w, 0.85, fc=fc, ec=ec, lw=1.2, r=0.08)
        ax.text(x + w / 2, 0.64, a, ha="center", va="center", fontsize=10.5, color=INK_2)
        ax.text(x + w / 2, 0.3, b, ha="center", va="center", fontsize=12, color=INK, weight="bold")
    save(fig, "fig01_dog_training.png")


def fig02_agent_environment_loop():
    """에이전트와 환경의 고리, 그리고 시간 t를 따라 펼친 모습."""
    fig, ax = plt.subplots(figsize=(14, 4.9))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(-0.2, 5.0)
    ax.axis("off")

    def path(points, color):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=1.8, solid_capstyle="round")
        arrow(ax, points[-2], points[-1], color=color, lw=1.8, ms=14)

    # 왼쪽: 고리
    bx, bw = 2.5, 2.7
    box(ax, bx, 3.35, bw, 1.15, fc=AGENT_LIGHT, ec=AGENT, lw=1.5, r=0.1)
    ax.text(bx + bw / 2, 4.12, "에이전트", ha="center", va="center", fontsize=13, weight="bold", color=INK)
    ax.text(bx + bw / 2, 3.7, r"정책 $\pi$로 행동을 고른다", ha="center", va="center", fontsize=10, color=INK_2)
    box(ax, bx, 0.35, bw, 1.15, fc=NEUTRAL_FILL, ec=INK_2, lw=1.5, r=0.1)
    ax.text(bx + bw / 2, 1.12, "환경", ha="center", va="center", fontsize=13, weight="bold", color=INK)
    ax.text(bx + bw / 2, 0.7, "행동을 받아 결과를 돌려준다", ha="center", va="center", fontsize=10, color=INK_2)
    # 행동: 에이전트 오른쪽 → 환경 오른쪽
    path([(bx + bw, 3.92), (6.05, 3.92), (6.05, 0.92), (bx + bw + 0.02, 0.92)], AGENT)
    ax.text(6.18, 2.42, r"행동 $a_t$", ha="left", va="center", fontsize=12, color=INK)
    # 다음 상태(바깥 선)와 보상(안쪽 선): 환경 왼쪽 → 에이전트 왼쪽
    path([(bx, 0.7), (1.45, 0.7), (1.45, 4.12), (bx - 0.02, 4.12)], INK_2)
    path([(bx, 1.15), (1.95, 1.15), (1.95, 3.7), (bx - 0.02, 3.7)], REWARD)
    ax.text(1.35, 2.42, r"다음 상태 $s_{t+1}$", ha="right", va="center", fontsize=11.5, color=INK)
    ax.text(2.07, 2.42, r"보상 $r_t$", ha="left", va="center", fontsize=11.5, color=INK)

    # 오른쪽: 시간으로 펼치기
    x0, step = 7.85, 0.7
    ax.text(x0 - 0.3, 4.65, "시간을 따라 펼치면: 상태 → 행동 → 보상 → 다음 상태 → …", ha="left", fontsize=11.5,
            color=INK)
    items = [(r"$s_0$", "s"), (r"$a_0$", "a"), (r"$r_0$", "r"), (r"$s_1$", "s"), (r"$a_1$", "a"),
             (r"$r_1$", "r"), (r"$s_2$", "s"), (r"$a_2$", "a"), (r"$r_2$", "r")]
    style = {"s": (NEUTRAL_FILL, INK_2), "a": (AGENT_LIGHT, AGENT), "r": (REWARD_LIGHT, REWARD)}
    for i, (txt, kind) in enumerate(items):
        fc, ec = style[kind]
        x = x0 + i * step
        box(ax, x - 0.27, 3.45, 0.54, 0.6, txt, fc=fc, ec=ec, fs=12, r=0.08)
        if i < len(items) - 1:
            arrow(ax, (x + 0.29, 3.75), (x + step - 0.29, 3.75), color=INK_2, lw=1.0, ms=9)
    ax.text(x0 + len(items) * step - 0.3, 3.75, "…", ha="left", va="center", fontsize=14, color=INK_2)
    for k in range(3):
        xc = x0 + (3 * k + 1) * step
        ax.plot([xc - 1.0 * step, xc + 1.0 * step], [3.25, 3.25], color=FADED, lw=1.0)
        ax.text(xc, 3.02, f"t = {k}", ha="center", va="center", fontsize=10, color=INK_2)

    # 보리의 예
    ax.text(x0 - 0.3, 2.45, "보리의 훈련으로 읽으면(t = 0일 때)", ha="left", fontsize=10.5, color=INK_2)
    ex = [("상태", "주인이 '앉아'라고 말했다", NEUTRAL_FILL, INK_2),
          ("행동", "보리가 앉았다", AGENT_LIGHT, AGENT),
          ("보상", "간식 1개 (안 앉았으면 0)", REWARD_LIGHT, REWARD),
          ("다음 상태", "주인이 다시 '앉아'라고 말한다", NEUTRAL_FILL, INK_2)]
    for j, (k, v, fc, ec) in enumerate(ex):
        y = 1.95 - j * 0.55
        box(ax, x0 - 0.3, y - 0.21, 1.35, 0.42, k, fc=fc, ec=ec, fs=10.5, r=0.06)
        ax.text(x0 + 1.25, y, v, ha="left", va="center", fontsize=10.5, color=INK)
    save(fig, "fig02_agent_environment_loop.png")


def fig03_reward_hacking_boat():
    """CoastRunners 보상 해킹 모식도: 경주를 끝내는 대신 과녁 셋을 빙빙 돌며 점수를 모은다."""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.4, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")
    # 경주로: 바깥과 안쪽 둥근 사각형
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 7.6, 4.6, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=NEUTRAL_FILL, ec=INK_2, lw=1.4))
    ax.add_patch(FancyBboxPatch((1.9, 1.9), 4.6, 1.6, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="white", ec=INK_2, lw=1.4))
    # 결승선
    for i in range(6):
        ax.add_patch(Rectangle((4.15, 0.4 + i * 0.25), 0.25, 0.25, fc=INK if i % 2 == 0 else "white",
                               ec=INK, lw=0.6))
    ax.text(4.27, 0.08, "출발·결승선", ha="center", fontsize=10.5, color=INK)
    # 바란 길: 경주로를 한 바퀴(점선 화살표)
    t = np.linspace(0, 2 * np.pi, 400)
    cx, cy, rx, ry = 4.2, 2.7, 2.9, 1.65
    xs = cx + rx * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.55
    ys = cy + ry * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.55
    order = np.argsort((t + np.pi / 2) % (2 * np.pi))
    ax.plot(xs, ys, color=INK_2, lw=1.4, ls=(0, (4, 3)))
    k = 100
    arrow(ax, (xs[k], ys[k]), (xs[k + 6], ys[k + 6]), color=INK_2, lw=1.4, ms=14)
    k = 300
    arrow(ax, (xs[k], ys[k]), (xs[k + 6], ys[k + 6]), color=INK_2, lw=1.4, ms=14)
    del order
    ax.text(4.2, 2.95, "설계자가 바란 길", ha="center", fontsize=11, color=INK, weight="bold")
    ax.text(4.2, 2.5, "경주로를 돌아 결승선을 통과한다", ha="center", fontsize=10, color=INK_2)

    # 옆의 석호와 과녁
    ax.add_patch(Circle((9.75, 2.7), 1.75, fc=NEUTRAL_FILL, ec=INK_2, lw=1.4))
    ax.add_patch(Rectangle((7.9, 2.3), 0.5, 0.8, fc=NEUTRAL_FILL, ec="none"))   # 경주로와 이어진 물길
    ax.plot([7.98, 8.1], [2.3, 2.3], color=INK_2, lw=1.4)
    ax.plot([7.98, 8.1], [3.1, 3.1], color=INK_2, lw=1.4)
    tg = [(9.75 + 0.95 * np.cos(a), 2.7 + 0.95 * np.sin(a)) for a in np.deg2rad([90, 210, 330])]
    for (x, y) in tg:
        ax.add_patch(Circle((x, y), 0.2, fc=REWARD_LIGHT, ec=REWARD, lw=1.4, zorder=4))
        ax.add_patch(Circle((x, y), 0.08, fc=REWARD, ec=REWARD, zorder=5))
    for a0 in (90, 210, 330):   # 과녁에서 과녁으로 도는 고리(시계 반대 방향)
        th = np.deg2rad(np.linspace(a0 + 14, a0 + 120 - 14, 40))
        px, py = 9.75 + 0.95 * np.cos(th), 2.7 + 0.95 * np.sin(th)
        ax.plot(px[:-1], py[:-1], color=DANGER, lw=2.0, zorder=6)
        arrow(ax, (px[-3], py[-3]), (px[-1], py[-1]), color=DANGER, lw=2.0, ms=14, zorder=6)
    ax.add_patch(Ellipse((9.75 + 0.95 * np.cos(np.deg2rad(150)), 2.7 + 0.95 * np.sin(np.deg2rad(150))),
                         0.42, 0.2, angle=240, fc=DANGER, ec=DANGER, zorder=7))
    ax.text(9.75, 2.7, "보트(주황)가\n도는 고리", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.5)
    ax.text(9.75, 5.0, "보트가 실제로 한 일", ha="center", fontsize=11, color=INK, weight="bold")
    ax.text(9.75, 4.6, "과녁 셋을 빙빙 돌며 점수만 모은다", ha="center", fontsize=10, color=INK)
    ax.text(9.75, 0.62, "과녁(점수)이 다시 나타날 때마다 또 맞힌다", ha="center", fontsize=9.5, color=INK_2)
    ax.text(9.75, 0.3, "불이 붙고, 부딪히고, 거꾸로 가도 점수는 더 높다", ha="center", fontsize=9.5, color=INK_2)
    ax.text(6.0, -0.3, "모식도(실제 게임 화면이 아니다). 보상 = 게임 점수였고, 점수는 경주를 끝내는 것보다 과녁에서 더 많이 나왔다.",
            ha="center", fontsize=10, color=INK_2)
    save(fig, "fig03_reward_hacking_boat.png")


def fig04_treat_jars():
    """간식 통 세 개: 통마다 간식이 나올 확률이 다르지만, 보리는 그 확률을 모른다."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")
    dog(ax, 1.2, 1.9, s=1.4)
    ax.text(1.2, 0.75, "보리(에이전트)", ha="center", fontsize=11, color=INK)
    ax.text(1.2, 3.0, "어느 통을\n누를까?", ha="center", va="center", fontsize=11, color=INK, linespacing=1.5)
    for i, (x, name, p) in enumerate(zip([4.3, 6.9, 9.5], JARS, PROBS)):
        jar(ax, x, 0.9, label=f"통 {name}", mark="?", ec=JAR_COLORS[i])
        ax.text(x, 0.45, f"간식이 나올 확률 {p}", ha="center", fontsize=10.5, color=INK_2)
    ax.text(6.9, -0.25, "통을 누르면 간식이 나오거나(보상 1) 안 나온다(보상 0). 아래 확률은 실험을 짠 사람만 알고, 보리는 모른다.",
            ha="center", fontsize=10.5, color=INK)
    arrow(ax, (2.25, 1.9), (3.35, 1.9), color=AGENT, lw=1.6)
    save(fig, "fig04_treat_jars.png")


# ---------------------------------------------------------------- 실험
def trajectory(probs, steps, eps, seed=0, init=0.0):
    """rlstudy.bandit.run_bandit과 똑같이 고르되(같은 난수 순서), 걸음마다의 추정값과 고른 통을 기록한다."""
    rng = np.random.default_rng(seed)
    k = len(probs)
    Q, N = np.full(k, float(init)), np.zeros(k)
    Q_hist, choices, rewards = np.zeros((steps, k)), np.zeros(steps, int), np.zeros(steps)
    for t in range(steps):
        if rng.random() < eps:
            a = int(rng.integers(k))
        else:
            best = np.flatnonzero(Q == Q.max())
            a = int(rng.choice(best))
        r = float(rng.random() < probs[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        Q_hist[t], choices[t], rewards[t] = Q, a, r
    # run_bandit과 같은 결과인지 확인
    Q2, N2, R2 = run_bandit(probs, steps, eps, seed=seed, init=init)
    assert np.allclose(Q, Q2) and np.allclose(N, N2) and np.allclose(rewards, R2)
    return Q_hist, choices, rewards, N


def steps_table(probs, steps, eps, seed=0, init=0.0):
    """'직접 계산해 보기'용 걸음별 기록. run_bandit과 같은 난수 순서로 고르고, 걸음마다
    (걸음, 누르기 전 Q, 동점 후보, 탐험했나, 누른 통, 간식, 누른 뒤 Q)를 돌려준다."""
    rng = np.random.default_rng(seed)
    k = len(probs)
    Q, N = np.full(k, float(init)), np.zeros(k)
    rows = []
    for t in range(steps):
        before = Q.copy()
        best = np.flatnonzero(Q == Q.max())
        explore = rng.random() < eps
        a = int(rng.integers(k)) if explore else int(rng.choice(best))
        r = float(rng.random() < probs[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        rows.append((t + 1, before, [JARS[b] for b in best], bool(explore), JARS[a], int(r), Q.copy()))
    Q2, N2, _ = run_bandit(probs, steps, eps, seed=seed, init=init)
    assert np.allclose(Q, Q2) and np.allclose(N, N2)
    return rows


def fig05_greedy_vs_epsilon(seed=0, steps=300):
    """같은 씨앗으로 한 번씩: 늘 최고만 고르기(ε=0)와 ε=0.1. 통마다의 추정값 Q와 고른 통."""
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(5, 1, height_ratios=[3, 0.85, 0.95, 3, 0.85], hspace=0.12)
    titles = {0.0: "늘 최고만 고르기(ε = 0)", 0.1: "가끔 아무 통이나 고르기(ε = 0.1)"}
    for row, eps in enumerate([0.0, 0.1]):
        Qh, A, R, N = trajectory(PROBS, steps, eps, seed=seed)
        ax = fig.add_subplot(gs[3 * row])
        axc = fig.add_subplot(gs[3 * row + 1], sharex=ax)
        x = np.arange(1, steps + 1)
        never = [j for j in range(3) if N[j] == 0]
        for j in range(3):
            ax.plot(x, Qh[:, j], color=JAR_COLORS[j], lw=2.0, drawstyle="steps-post")
            ax.axhline(PROBS[j], color=JAR_COLORS[j], lw=0.9, ls=(0, (3, 3)))
            if N[j] > 0:
                ax.text(steps + 4, Qh[-1, j], f"통 {JARS[j]}의 Q = {Qh[-1, j]:.2f} (참값 {PROBS[j]})",
                        va="center", fontsize=9.5, color=INK)
        if never:
            names = "·".join(JARS[j] for j in never)
            truth = ", ".join(str(PROBS[j]) for j in never)
            ax.text(steps + 4, 0.0, f"통 {names}: 한 번도 안 열어 Q = 0\n(참값 {truth})", va="center",
                    fontsize=9.5, color=INK, linespacing=1.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, steps)
        ax.set_ylabel("추정값 Q")
        ax.set_title(f"{titles[eps]} — 간식 {int(R.sum())}개 / {steps}번", loc="left")
        ax.tick_params(labelbottom=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for j in range(3):
            m = A == j
            axc.scatter(x[m], np.full(m.sum(), 2 - j), s=7, marker="|", color=JAR_COLORS[j], lw=1.2)
        axc.set_yticks([2, 1, 0], [f"통 {n}" for n in JARS], fontsize=9)
        axc.set_ylim(-0.6, 2.6)
        axc.set_ylabel("고른 통", fontsize=9.5)
        for sp in ("top", "right"):
            axc.spines[sp].set_visible(False)
        if row == 0:
            first = int(np.flatnonzero(R > 0)[0])
            ax.annotate(f"{first + 1}번째에 통 {JARS[A[first]]}에서 첫 간식 → 그 뒤로 통 {JARS[A[first]]}만 고른다",
                        xy=(first + 1.5, Qh[first, A[first]]), xytext=(40, 0.93), fontsize=10, color=INK,
                        va="center", arrowprops=dict(arrowstyle="-|>", color=DANGER, lw=1.3))
        axc.set_xlabel("걸음(통을 고른 횟수)")
    save(fig, "fig05_greedy_vs_epsilon.png")


def fig06_epsilon_tree(eps=0.1, Q=(0.2, 0.47, 0.77)):
    """ε-탐욕이 통을 고르는 두 갈래 길: 먼저 '탐험할까?'를 뽑고, 탐험이면 세 통 가운데 아무거나 뽑는다."""
    greedy = int(np.argmax(Q))
    p = np.full(3, eps / 3)
    p[greedy] += 1 - eps
    fig, ax = plt.subplots(figsize=(15, 5.4))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(-0.75, 5.4)
    ax.axis("off")

    # 1) 지금의 추정값
    box(ax, 0.1, 1.7, 2.9, 2.3, fc="white", ec=INK_2, lw=1.2, r=0.1)
    ax.text(1.55, 3.65, "지금의 추정값", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    for j in range(3):
        y = 3.2 - j * 0.4
        ax.text(0.4, y, f"Q({JARS[j]}) = {Q[j]}", ha="left", va="center", fontsize=10.5,
                color=INK, weight="bold" if j == greedy else "normal")
        ax.add_patch(Rectangle((1.85, y - 0.1), 1.0 * Q[j], 0.2, fc=JAR_COLORS[j], ec="none"))
    ax.text(1.55, 1.98, f"가장 커 보이는 통: {JARS[greedy]}", ha="center", va="center", fontsize=10, color=INK_2)
    arrow(ax, (3.05, 2.85), (3.55, 2.85), color=INK_2, lw=1.4)

    # 2) 첫 번째 뽑기: 탐험할까?
    box(ax, 3.6, 2.3, 1.9, 1.1, fc=NEUTRAL_FILL, ec=INK_2, lw=1.2, r=0.1)
    ax.text(4.55, 3.02, "첫 번째 뽑기", ha="center", va="center", fontsize=10, color=INK_2)
    ax.text(4.55, 2.63, "탐험할까?", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    arrow(ax, (5.5, 3.15), (7.15, 4.3), color=AGENT, lw=1.8, ms=14)
    arrow(ax, (5.5, 2.55), (7.15, 1.4), color=INK_2, lw=1.8, ms=14, ls=(0, (4, 3)))
    ax.text(6.05, 4.05, "아니오", ha="right", va="bottom", fontsize=10.5, color=INK, weight="bold")
    ax.text(6.05, 3.8, f"확률 $1 - \\varepsilon$ = {1 - eps:g}", ha="right", va="bottom", fontsize=10.5, color=INK)
    ax.text(6.05, 1.65, "예", ha="right", va="top", fontsize=10.5, color=INK, weight="bold")
    ax.text(6.05, 1.4, f"확률 $\\varepsilon$ = {eps:g}", ha="right", va="top", fontsize=10.5, color=INK)

    # 3) 갈래 끝: 활용과 탐험
    box(ax, 7.2, 3.8, 2.7, 1.0, fc=AGENT_LIGHT, ec=AGENT, lw=1.4, r=0.1)
    ax.text(8.55, 4.47, "활용", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(8.55, 4.1, f"가장 커 보이는 통 {JARS[greedy]}", ha="center", va="center", fontsize=10, color=INK)
    box(ax, 7.2, 0.9, 2.7, 1.0, fc="white", ec=INK_2, lw=1.4, r=0.1)
    ax.text(8.55, 1.57, "탐험(두 번째 뽑기)", ha="center", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(8.55, 1.2, "세 통 가운데 아무거나(1/3씩)", ha="center", va="center", fontsize=10, color=INK)

    # 4) 잎: 갈래마다 통이 뽑힐 확률
    leaves = [(4.3, greedy, f"{1 - eps:g}", True)]
    for j, y in zip(range(3), (2.0, 1.4, 0.8)):
        leaves.append((y, j, f"{eps:g} × 1/3 ≈ {eps / 3:.3f}", False))
    for y, j, txt, exploit in leaves:
        start = (9.9, 4.3) if exploit else (9.9, 1.4)
        arrow(ax, start, (10.45, y), color=AGENT if exploit else INK_2, lw=1.2, ms=10,
              ls="-" if exploit else (0, (3, 2)))
        box(ax, 10.5, y - 0.24, 2.6, 0.48, fc="white", ec=JAR_COLORS[j], lw=1.4, r=0.06)
        ax.text(10.65, y, f"통 {JARS[j]}", ha="left", va="center", fontsize=10.5, color=INK, weight="bold")
        ax.text(12.98, y, txt, ha="right", va="center", fontsize=10, color=INK)

    # 5) 합치기: 통마다 뽑힐 확률
    ax.text(13.55, 4.95, "합치면: 통마다 뽑힐 확률", ha="left", va="center", fontsize=11, color=INK, weight="bold")
    for j in range(3):
        y = 4.1 - j * 1.1
        h = 0.3
        ax.add_patch(Rectangle((13.55, y - h / 2), 1.7 * p[j], h, fc=JAR_COLORS[j], ec="none"))
        ax.add_patch(Rectangle((13.55, y - h / 2), 1.7, h, fc="none", ec=FADED, lw=0.8))
        label = (f"통 {JARS[j]}: {1 - eps:g} + {eps / 3:.3f} = {p[j]:.3f}" if j == greedy
                 else f"통 {JARS[j]}: {p[j]:.3f}")
        ax.text(13.55, y + 0.38, label, ha="left", va="center", fontsize=10, color=INK,
                weight="bold" if j == greedy else "normal")
    ax.text(7.7, -0.5, f"ε = {eps:g}, 통 세 개. 탐험 갈래에서도 가장 커 보이는 통이 1/3의 확률로 다시 뽑힌다. "
            f"세 통의 확률을 더하면 {p.sum():g}이다.", ha="center", va="center", fontsize=10.5, color=INK_2)
    save(fig, "fig06_epsilon_tree.png")


def curves():
    """ε마다 2,000번 되풀이한 평균 곡선(rlstudy.bandit.average_curve). 시간이 좀 걸리므로 한 번만 계산한다."""
    if not hasattr(curves, "cache"):
        curves.cache = {eps: average_curve(PROBS, STEPS, eps, runs=RUNS, seed=0) for eps in EPSILONS}
    return curves.cache


def fig07_epsilon_curves():
    """2,000번 되풀이한 평균: 걸음마다 받은 평균 보상, 가장 좋은 통(C)을 고른 비율."""
    cs = curves()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(1, STEPS + 1)
    names = {0.0: "ε = 0 (늘 최고만)", 0.01: "ε = 0.01", 0.1: "ε = 0.1"}
    for k, ax in enumerate(axes):
        for eps in EPSILONS:
            y = cs[eps][k]
            if k == 0:   # 보상은 0 또는 1이라 걸음마다 흔들린다: 20걸음 이동 평균으로 그린다
                y = np.convolve(y, np.ones(20) / 20, mode="valid")
                xx = np.arange(20, STEPS + 1)
            else:
                y = y * 100
                xx = x
            ax.plot(xx, y, color=EPS_COLORS[eps], lw=1.6)
        ax.set_xlim(0, STEPS)
        ax.set_xlabel("걸음")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax = axes[0]
    ax.axhline(0.8, color=INK_2, lw=0.9, ls=(0, (3, 3)))
    ax.text(STEPS, 0.812, "늘 통 C를 고를 때 0.8", ha="right", va="bottom", fontsize=9.5, color=INK_2)
    ax.axhline(0.5, color=INK_2, lw=0.9, ls=(0, (3, 3)))
    ax.text(STEPS, 0.512, "아무 통이나 고를 때 0.5", ha="right", va="bottom", fontsize=9.5, color=INK_2)
    ax.set_ylim(0.45, 0.86)
    ax.set_ylabel("걸음마다 받은 평균 보상")
    ax.set_title("평균 보상(20걸음 이동 평균)", loc="left")
    ax = axes[1]
    ax.axhline(100, color=INK_2, lw=0.9, ls=(0, (3, 3)))
    ax.set_ylim(25, 104)
    ax.set_ylabel("통 C를 고른 비율(%)")
    ax.set_title("가장 좋은 통(C)을 고른 비율", loc="left")
    # 곡선 이름표: 곡선과 겹치지 않는 빈자리에 직접 붙인다
    spots = [(axes[0], {0.0: (1000, 0.592), 0.01: (650, 0.722), 0.1: (330, 0.79)}),
             (axes[1], {0.0: (1500, 47.0), 0.01: (900, 84.0), 0.1: (420, 97.0)})]
    for ax_, where in spots:
        for eps in EPSILONS:
            xx, yy = where[eps]
            ax_.text(xx, yy, names[eps], ha="left", va="center", fontsize=10.5, color=INK,
                     bbox=dict(fc="white", ec=EPS_COLORS[eps], lw=1.2, boxstyle="round,pad=0.25"))
    fig.text(0.5, -0.04, "통 세 개(간식 확률 0.2, 0.5, 0.8), 2,000걸음씩 2,000번 되풀이한 평균. "
             "rlstudy.bandit.average_curve(seed=0)", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig07_epsilon_curves.png")


# ---------------------------------------------------------------- 본문의 숫자
def numbers():
    probs = np.array(PROBS)
    print("== 간식 통 세 개:", PROBS)
    print(f"늘 통 C: 걸음마다 {probs.max():.2f}, 아무 통이나: {probs.mean():.2f}")
    first = probs / probs.sum()
    print("ε=0, Q=0에서 출발할 때 '처음 간식을 준 통'의 확률(이론):", np.round(first, 3),
          f"→ 기대 보상 {np.dot(first, probs):.3f}")
    for eps in (0.01, 0.1):
        print(f"ε={eps} 한계: 통 C 비율 {(1 - eps) + eps / 3:.4f}, 보상 {(1 - eps) * 0.8 + eps * probs.mean():.4f}")
    cs = curves()
    for eps in EPSILONS:
        R, B = cs[eps]
        print(f"-- ε={eps}")
        for t in (1, 10, 50, 100, 200, 500, 1000, 2000):
            print(f"   걸음 {t:4d}: 평균 보상 {R[t - 1]:.3f}, 통 C 비율 {B[t - 1]:.3f}")
        for a, b in ((0, 100), (900, 1000), (1900, 2000)):
            print(f"   걸음 {a + 1}~{b} 평균: 보상 {R[a:b].mean():.3f}, 통 C 비율 {B[a:b].mean():.3f}")
        print(f"   2,000걸음 동안 받은 간식(평균): {R.sum():.1f}개, 1,000걸음까지: {R[:1000].sum():.1f}개")
    d = np.convolve(cs[0.01][1] - cs[0.1][1], np.ones(50) / 50, mode="valid")   # d[i]: 걸음 i+1 ~ i+50의 평균 차이
    i = int(np.flatnonzero(d <= 0)[-1]) + 1
    print(f"통 C 비율이 ε=0.01 > ε=0.1로 뒤집히는 곳(50걸음 이동 평균): 걸음 {i + 1}~{i + 50} 구간부터")
    # 낙관적 초깃값(스스로 확인하기)
    for init in (0.0, 1.0):
        res = [run_bandit(PROBS, 1000, 0.0, seed=s, init=init) for s in range(2000)]
        best = np.mean([np.argmax(N) == 2 for _, N, _ in res])
        rew = np.mean([R.mean() for _, _, R in res])
        print(f"ε=0, 처음 Q={init}: 1,000걸음 동안 통 C를 가장 많이 고른 실험 {best:.3f}, 평균 보상 {rew:.3f}")
    # 한 번의 실험(그림 5)
    for eps in (0.0, 0.1):
        Qh, A, R, N = trajectory(PROBS, 300, eps, seed=0)
        print(f"그림 5, ε={eps}, seed=0, 300걸음: 고른 횟수 {N.astype(int)}, 마지막 Q {np.round(Qh[-1], 2)}, 간식 {int(R.sum())}개")
    # 직접 계산해 보기 1·2: ε = 0.1, seed=0의 처음 열 걸음(그림 5 아래 칸과 같은 실험)
    rows = steps_table(PROBS, 300, 0.1, seed=0)
    print("직접 계산해 보기 1·2: ε=0.1, seed=0의 처음 열 걸음")
    for t, before, best, explore, a, r, after in rows[:10]:
        print(f"   걸음 {t:2d}: 누르기 전 Q {np.round(before, 3)}, 가장 커 보이는 통 {best}, "
              f"{'탐험' if explore else '탐욕'}, 통 {a}, 간식 {r} → Q {np.round(after, 3)}")
    rest = rows[10:]
    print(f"   걸음 11~300에서 가장 커 보이는 통이 늘 C 하나인가: {all(row[2] == ['C'] for row in rest)}")
    print(f"   걸음 11~300({len(rest)}걸음)에서 누른 횟수:",
          {j: sum(row[4] == j for row in rest) for j in JARS},
          f"(기대: C {len(rest) * (0.9 + 0.1 / 3):.1f}, A·B 각 {len(rest) * 0.1 / 3:.1f})")
    print(f"   300걸음 동안 탐험한 걸음: {sum(row[3] for row in rows)}번(기대 30번)")
    Q, N, _ = run_bandit([0.0, 1.0, 0.0], 30000, 0.1, seed=0)   # 통 B만 가장 커 보이게 고정해 비율 확인
    print(f"   통 B가 늘 가장 커 보일 때(ε=0.1, 30,000걸음) 통마다 고른 비율: {np.round(N / N.sum(), 4)} "
          f"(이론 {0.1 / 3:.4f}, {0.9 + 0.1 / 3:.4f}, {0.1 / 3:.4f})")
    # 직접 계산해 보기 3: 낙관적 초깃값(처음 Q = 1, ε = 0), seed=0
    rows = steps_table(PROBS, 300, 0.0, seed=0, init=1.0)
    print("직접 계산해 보기 3: ε=0, 처음 Q=1, seed=0의 처음 다섯 걸음")
    for t, before, best, explore, a, r, after in rows[:5]:
        print(f"   걸음 {t}: 누르기 전 Q {np.round(before, 3)}, 후보 {best}, 통 {a}, 간식 {r} → Q {np.round(after, 3)}")
    for init in (0.0, 1.0):
        Q, N, R = run_bandit(PROBS, 300, 0.0, seed=0, init=init)
        print(f"   처음 Q={init}, seed=0, 300걸음: 고른 횟수 {N.astype(int)}, 간식 {int(R.sum())}개, 마지막 Q {np.round(Q, 2)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["numbers"]:
        numbers()
    else:
        fig01_dog_training()
        fig02_agent_environment_loop()
        fig03_reward_hacking_boat()
        fig04_treat_jars()
        fig05_greedy_vs_epsilon()
        fig06_epsilon_tree()
        fig07_epsilon_curves()
        numbers()
