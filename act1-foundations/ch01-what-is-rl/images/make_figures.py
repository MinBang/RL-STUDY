"""1.1 README의 그림을 그리고, 본문의 숫자를 계산하는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-foundations/ch01-what-is-rl/images/make_figures.py          # 그림 네 장 + 숫자
    python act1-foundations/ch01-what-is-rl/images/make_figures.py numbers  # 숫자만

비유 그림: fig01(보리의 '앉아' 훈련)
구조 그림: fig02(지도학습·비지도학습·강화학습을 같은 예로 나란히), fig03(강화학습만의 세 가지 특징),
          fig04(에이전트와 환경이 주고받는 것, 수식 없이)
본문의 숫자는 하나뿐입니다: 1.2의 초원길을 아무렇게나 걸을 때 목표에 닿는 비율(rlstudy.meadow, seed=1).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import sys
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
AGENT, AGENT_LIGHT = "#6a4ce2", "#e4ddfb"
REWARD, REWARD_LIGHT = "#00b894", "#d4f3ec"
DANGER, DANGER_LIGHT = "#f47230", "#fde3d6"
FADED = "#b3b3b3"
PHOTO = "#8c8c8c"        # 사진 속 그림(에이전트가 아니므로 회색)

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


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, ls="-",
        **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, **kw)


def dog(ax, x, y, s=1.0, happy=False, ear=AGENT, face=AGENT_LIGHT):
    """강아지 보리의 얼굴. (x, y)는 얼굴 가운데, s는 크기."""
    for side in (-1, 1):   # 늘어진 귀
        ax.add_patch(Ellipse((x + side * 0.42 * s, y + 0.05 * s), 0.32 * s, 0.62 * s, angle=side * 18,
                             fc=ear, ec=ear, lw=1.0, zorder=3))
    ax.add_patch(Circle((x, y), 0.45 * s, fc=face, ec=ear, lw=1.4, zorder=4))
    for side in (-1, 1):   # 눈
        ax.add_patch(Circle((x + side * 0.16 * s, y + 0.1 * s), 0.05 * s, fc=INK, ec=INK, zorder=5))
    ax.add_patch(Ellipse((x, y - 0.1 * s), 0.16 * s, 0.11 * s, fc=INK, ec=INK, zorder=5))   # 코
    t = np.linspace(np.pi * 1.15, np.pi * 1.85, 20)    # 입
    r = 0.14 * s if happy else 0.1 * s
    ax.plot(x + r * np.cos(t), y - 0.12 * s + r * np.sin(t) + (0.02 * s if happy else 0.05 * s),
            color=INK, lw=1.0, zorder=5)


def cat(ax, x, y, s=1.0, color=PHOTO):
    """사진 속 고양이 얼굴(뾰족한 귀). (x, y)는 얼굴 가운데."""
    for side in (-1, 1):
        ax.add_patch(Polygon([(x + side * 0.12 * s, y + 0.3 * s), (x + side * 0.42 * s, y + 0.2 * s),
                              (x + side * 0.36 * s, y + 0.58 * s)], closed=True, fc=color, ec=color, zorder=3))
    ax.add_patch(Circle((x, y), 0.4 * s, fc="white", ec=color, lw=1.4, zorder=4))
    for side in (-1, 1):
        ax.add_patch(Ellipse((x + side * 0.15 * s, y + 0.07 * s), 0.07 * s, 0.13 * s, fc=INK, ec=INK, zorder=5))
        for dy in (-0.04, 0.04):   # 수염
            ax.plot([x + side * 0.12 * s, x + side * 0.42 * s], [y - 0.1 * s, y - 0.1 * s + dy * s * 2],
                    color=color, lw=0.8, zorder=5)
    ax.add_patch(Polygon([(x - 0.05 * s, y - 0.04 * s), (x + 0.05 * s, y - 0.04 * s), (x, y - 0.1 * s)],
                         closed=True, fc=INK, ec=INK, zorder=5))


def bone(ax, x, y, s=1.0, fc=REWARD, ec=REWARD):
    """간식(뼈다귀 모양). (x, y)는 가운데."""
    ax.add_patch(Rectangle((x - 0.25 * s, y - 0.06 * s), 0.5 * s, 0.12 * s, fc=fc, ec=ec, lw=1.0, zorder=4))
    for dx in (-0.25, 0.25):
        for dy in (-0.07, 0.07):
            ax.add_patch(Circle((x + dx * s, y + dy * s), 0.08 * s, fc=fc, ec=ec, lw=1.0, zorder=4))


def tag(ax, x, y, text, ec=INK_2, fc="white", fs=10, w=None, weight="bold", color=INK):
    """이름표(가운데 (x, y))."""
    w = w if w is not None else 0.32 + 0.2 * len(text)
    box(ax, x - w / 2, y - 0.18, w, 0.36, text, fc=fc, ec=ec, fs=fs, weight=weight, color=color, r=0.08)


def cloud(rng, n, radius, min_gap=0.14):
    """반지름 radius 안에 서로 min_gap 이상 떨어진 점 n개(묶음 그림용)."""
    pts = []
    while len(pts) < n:
        p = rng.uniform(-radius, radius, size=2)
        if np.hypot(*p) <= radius and all(np.hypot(*(p - q)) >= min_gap for q in pts):
            pts.append(p)
    return np.array(pts)


# ---------------------------------------------------------------- 비유 그림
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


# ---------------------------------------------------------------- 구조 그림
def fig02_three_kinds_of_learning():
    """지도학습·비지도학습·강화학습을 같은 예(기계의 예, 보리라면)로 나란히 놓고, 받는 피드백을 비교한다."""
    fig, ax = plt.subplots(figsize=(15.5, 9.2))
    ax.set_xlim(0, 16.2)
    ax.set_ylim(-0.55, 9.1)
    ax.set_aspect("equal")
    ax.axis("off")

    W, GAP, X0 = 4.65, 0.25, 1.55
    cols = [X0 + i * (W + GAP) for i in range(3)]
    heads = [("지도학습", "정답이 붙은 문제집", NEUTRAL_FILL, INK_2),
             ("비지도학습", "정답 없는 자료 더미", NEUTRAL_FILL, INK_2),
             ("강화학습", "점수만 알려 주는 시험", AGENT_LIGHT, AGENT)]
    rows = [("기계의 예", 5.35, 7.75), ("보리라면", 2.45, 5.15), ("받는 것", 1.0, 2.25)]

    # 열 머리
    for x, (name, sub, fc, ec) in zip(cols, heads):
        box(ax, x, 7.95, W, 1.0, fc=fc, ec=ec, lw=1.5, r=0.1)
        ax.text(x + W / 2, 8.6, name, ha="center", va="center", fontsize=14, weight="bold", color=INK)
        ax.text(x + W / 2, 8.22, sub, ha="center", va="center", fontsize=10.5, color=INK_2)
    # 행 이름과 칸 테두리
    for name, y0, y1 in rows:
        ax.text(X0 - 0.2, (y0 + y1) / 2, name, ha="right", va="center", fontsize=11.5, color=INK_2, weight="bold")
        for x in cols:
            box(ax, x, y0, W, y1 - y0, fc="white", ec=FADED, lw=0.9, r=0.08)

    # ---- 1행: 기계의 예
    x = cols[0]   # 지도학습: 이름표가 붙은 사진
    for k, (kind, name) in enumerate([("cat", "고양이"), ("dog", "강아지"), ("cat", "고양이")]):
        cx = x + 0.95 + k * 1.38
        box(ax, cx - 0.6, 6.42, 1.2, 1.12, fc=NEUTRAL_FILL, ec=INK_2, lw=1.0, r=0.06)
        if kind == "cat":
            cat(ax, cx, 6.9, s=0.82)
        else:
            dog(ax, cx, 6.92, s=0.8, ear=PHOTO, face="white")
        tag(ax, cx, 6.08, name, ec=INK, w=1.05)
    ax.text(x + W / 2, 5.6, "사진마다 정답(이름표)이 붙어 있다", ha="center", va="center", fontsize=10.5, color=INK)

    x = cols[1]   # 비지도학습: 손님 묶기
    rng = np.random.default_rng(3)
    centers = [(x + 1.05, 6.85), (x + 2.35, 6.45), (x + 3.6, 6.95)]
    for (cx, cy) in centers:
        pts = cloud(rng, 7, 0.3)
        ax.scatter(cx + pts[:, 0], cy + pts[:, 1], s=26, color=INK_2, zorder=4)
        ax.add_patch(Ellipse((cx, cy), 1.05, 0.95, fc="none", ec=AGENT, lw=1.5, ls=(0, (4, 3)), zorder=3))
    ax.text(x + W / 2, 7.55, "점 하나 = 손님 한 명(구매 기록)", ha="center", va="center", fontsize=9.5, color=INK_2)
    ax.text(x + W / 2, 5.6, "이름표 없이, 비슷한 손님끼리 묶는다", ha="center", va="center", fontsize=10.5, color=INK)

    x = cols[2]   # 강화학습: 게임하는 프로그램
    box(ax, x + 0.3, 6.35, 1.55, 0.95, "게임하는\n프로그램", fc=AGENT_LIGHT, ec=AGENT, fs=10, lw=1.3, r=0.08,
        linespacing=1.4)
    box(ax, x + 2.85, 6.35, 1.5, 0.95, "게임 화면", fc=NEUTRAL_FILL, ec=INK_2, fs=10, lw=1.3, r=0.08)
    arrow(ax, (x + 1.9, 7.08), (x + 2.8, 7.08), color=AGENT, lw=1.6)
    ax.text(x + 2.35, 7.25, "버튼 누르기", ha="center", va="bottom", fontsize=9.5, color=INK)
    arrow(ax, (x + 2.8, 6.55), (x + 1.9, 6.55), color=REWARD, lw=1.6)
    ax.text(x + 2.35, 6.38, "점수 +10", ha="center", va="top", fontsize=9.5, color=INK, weight="bold")
    ax.text(x + W / 2, 5.6, "해 보고, 오른 점수만 받는다", ha="center", va="center", fontsize=10.5, color=INK)

    # ---- 2행: 보리라면
    x = cols[0]   # 지도학습: 주인이 정답 자세를 보여 준다
    dog(ax, x + 1.15, 3.95, s=1.0, happy=False)
    ax.text(x + 1.15, 3.18, "보리", ha="center", va="center", fontsize=10, color=INK_2)
    box(ax, x + 2.1, 3.65, 2.35, 0.95, "주인: \"이렇게\n앉는 거야\"", fc=NEUTRAL_FILL, ec=INK_2, fs=10, r=0.1,
        linespacing=1.4)
    ax.add_patch(Polygon([(x + 2.12, 3.95), (x + 1.72, 3.95), (x + 2.12, 4.2)], closed=True, fc=NEUTRAL_FILL,
                         ec=INK_2, lw=1.0, zorder=2))
    tag(ax, x + 3.27, 3.2, "정답: 앉기", ec=INK, w=1.6)
    ax.text(x + W / 2, 2.7, "주인이 몸을 잡아 바른 자세를 보여 준다", ha="center", va="center", fontsize=10.5,
            color=INK)

    x = cols[1]   # 비지도학습: 발소리가 저절로 두 무리로 나뉜다
    ax.text(x + W / 2, 4.85, "현관 밖 발소리(소리 하나 = 표시 하나)", ha="center", va="center", fontsize=9.5,
            color=INK_2)
    for (cx, cy, label) in [(x + 1.3, 3.85, "무리 1"), (x + 3.35, 3.85, "무리 2")]:
        pts = cloud(rng, 6, 0.36, min_gap=0.2)
        for px, py in zip(cx + pts[:, 0], cy + pts[:, 1]):
            ax.add_patch(Ellipse((px, py), 0.13, 0.24, fc=INK_2, ec=INK_2, zorder=4))
        ax.add_patch(Ellipse((cx, cy), 1.35, 1.05, fc="none", ec=AGENT, lw=1.5, ls=(0, (4, 3)), zorder=3))
        ax.text(cx, 3.08, label, ha="center", va="center", fontsize=10, color=INK, weight="bold")
    ax.text(x + W / 2, 2.7, "누구 발소리인지 몰라도 두 무리로 나뉜다", ha="center", va="center", fontsize=10.5,
            color=INK)

    x = cols[2]   # 강화학습: 앉아 훈련
    tries = [("짖기", False), ("돌기", False), ("앉기", True)]
    for k, (act, good) in enumerate(tries):
        cx = x + 0.85 + k * 1.48
        dog(ax, cx, 4.2, s=0.72, happy=good)
        ax.text(cx, 3.6, act, ha="center", va="center", fontsize=10.5, color=INK, weight="bold")
        if good:
            bone(ax, cx, 3.25, s=0.65)
            ax.text(cx + 0.38, 3.25, "1", ha="left", va="center", fontsize=10, color=INK, weight="bold")
        else:
            ax.text(cx, 3.25, "간식 0", ha="center", va="center", fontsize=9.5, color=INK_2)
    ax.text(x + W / 2, 2.7, "이것저것 해 보고, 앉았을 때만 간식", ha="center", va="center", fontsize=10.5,
            color=INK)

    # ---- 3행: 받는 것
    gets = [("정답", "\"이 사진은 고양이다\"", "white", INK),
            ("없음", "구조를 스스로 찾는다", "white", INK_2),
            ("점수(보상)", "\"방금 것은 1점\"", REWARD_LIGHT, REWARD)]
    for x, (big, small, fc, ec) in zip(cols, gets):
        box(ax, x + 0.35, 1.22, W - 0.7, 0.82, fc=fc, ec=ec, lw=1.4, r=0.08)
        ax.text(x + W / 2, 1.8, big, ha="center", va="center", fontsize=12, color=INK, weight="bold")
        ax.text(x + W / 2, 1.43, small, ha="center", va="center", fontsize=10, color=INK)

    ax.text(X0 + 1.5 * W + GAP, 0.55, "지도학습과 비지도학습은 미리 모아 둔 자료로 배우고, 강화학습은 행동하면서 자료를 스스로 모은다.",
            ha="center", va="center", fontsize=10.5, color=INK)
    ax.text(X0 + 1.5 * W + GAP, 0.05, "정답은 '무엇이 맞는가'를 알려 주고, 보상은 '방금 것이 얼마나 좋았는가'만 알려 준다.",
            ha="center", va="center", fontsize=10.5, color=INK_2)
    save(fig, "fig02_three_kinds_of_learning.png")


def fig03_what_makes_rl_different():
    """강화학습만의 세 가지 특징: 정답 대신 보상, 내 행동이 내 데이터를 정한다, 보상이 늦게 온다."""
    fig, ax = plt.subplots(figsize=(16, 5.9))
    ax.set_xlim(0, 16.6)
    ax.set_ylim(-0.75, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")
    W, GAP = 5.3, 0.3
    xs = [0.05 + i * (W + GAP) for i in range(3)]
    titles = ["① 정답 대신 보상", "② 내 행동이 내 데이터를 정한다", "③ 보상이 늦게 온다"]
    for x, t in zip(xs, titles):
        box(ax, x, -0.1, W, 5.6, fc="white", ec=FADED, lw=1.0, r=0.1)
        ax.text(x + W / 2, 5.1, t, ha="center", va="center", fontsize=13, weight="bold", color=INK)

    # ① 정답 대신 보상: 같은 '짖기'에 지도학습이라면 정답을, 강화학습에서는 점수만 받는다
    x = xs[0]
    for k, (head, reply, fc, ec, note) in enumerate([
            ("지도학습이라면", "\"틀렸어. 정답은 '앉기'야\"", NEUTRAL_FILL, INK_2, "무엇이 맞는지 알려 준다"),
            ("강화학습에서는", "간식 0", "white", INK_2, "'짖기는 아니다'만 알 뿐,\n무엇이 맞는지는 모른다")]):
        y = 3.75 - k * 2.05
        ax.text(x + 0.3, y + 0.75, head, ha="left", va="center", fontsize=10.5, color=INK_2, weight="bold")
        dog(ax, x + 0.85, y, s=0.75)
        ax.text(x + 0.85, y - 0.6, "짖기", ha="center", va="center", fontsize=10, color=INK, weight="bold")
        arrow(ax, (x + 1.45, y), (x + 1.9, y), color=INK_2, lw=1.3)
        box(ax, x + 1.95, y - 0.3, 3.1, 0.6, reply, fc=fc, ec=ec, fs=10.5, r=0.08,
            weight="bold" if k == 1 else "normal")
        ax.text(x + 3.5, y - 0.65, note, ha="center", va="top", fontsize=9.5, color=INK_2, linespacing=1.4)

    # ② 내 행동이 내 데이터를 정한다: 보리의 경험 기록에 '앉기' 줄이 없다
    x = xs[1]
    ax.text(x + W / 2, 4.5, "보리의 경험 기록(해 본 것만 적힌다)", ha="center", va="center", fontsize=10.5,
            color=INK_2)
    log = [("돌기", "0"), ("짖기", "0"), ("엎드리기", "0"), ("짖기", "0"), ("돌기", "0")]
    for k, (act, r) in enumerate(log):
        y = 4.0 - k * 0.44
        box(ax, x + 1.0, y - 0.19, 3.3, 0.38, fc=NEUTRAL_FILL if k % 2 == 0 else "white", ec=FADED, lw=0.8, r=0.03)
        ax.text(x + 1.2, y, f"{k + 1}번째: {act}", ha="left", va="center", fontsize=10, color=INK)
        ax.text(x + 4.1, y, f"간식 {r}", ha="right", va="center", fontsize=10, color=INK_2)
    y = 4.0 - 5 * 0.44
    box(ax, x + 1.0, y - 0.19, 3.3, 0.38, fc="white", ec=DANGER, lw=1.2, r=0.03, ls=(0, (3, 2)))
    ax.text(x + 1.2, y, "앉기", ha="left", va="center", fontsize=10, color=FADED, weight="bold")
    ax.text(x + 4.1, y, "?", ha="right", va="center", fontsize=11, color=DANGER, weight="bold")
    ax.text(x + W / 2, 0.72, "한 번도 앉아 보지 않으면 '앉으면 간식'이라는\n기록은 영영 생기지 않는다. "
            "그래서 가끔은\n안 해 본 행동도 해 봐야 한다(탐험, 1.2).", ha="center", va="center", fontsize=10,
            color=INK, linespacing=1.5)

    # ③ 보상이 늦게 온다: 여러 걸음 뒤에 보상이 한 번
    x = xs[2]
    moves = ["↓", "↓", "→", "↓", "→", "→"]
    cw, cg = 0.58, 0.1
    sx = x + 0.95
    for k, m in enumerate(moves):
        cx = sx + k * (cw + cg) + cw / 2
        last = k == len(moves) - 1
        box(ax, cx - cw / 2, 2.8, cw, cw, m, fc=AGENT_LIGHT, ec=AGENT, fs=16, lw=1.2, r=0.06, weight="bold")
        ax.text(cx, 3.62, f"{k + 1}", ha="center", va="center", fontsize=9.5, color=INK_2)
        if last:
            bone(ax, cx, 2.3, s=0.6)
            ax.text(cx, 1.95, "1", ha="center", va="center", fontsize=11, color=INK, weight="bold")
        else:
            ax.text(cx, 2.3, "0", ha="center", va="center", fontsize=11, color=INK_2)
    ax.text(sx - 0.08, 3.62, "걸음", ha="right", va="center", fontsize=9.5, color=INK_2)
    ax.text(sx - 0.08, 2.3, "보상", ha="right", va="center", fontsize=9.5, color=INK_2)
    # 물음: 어느 걸음 덕분일까?
    left, right = sx, sx + 5 * (cw + cg) + cw
    ax.plot([left, left, right, right], [3.9, 4.05, 4.05, 3.9], color=DANGER, lw=1.3)
    ax.text((left + right) / 2, 4.38, "이 1은 어느 걸음 덕분일까?", ha="center", va="center", fontsize=10.5,
            color=INK, weight="bold")
    ax.text(x + W / 2, 0.72, "목표에 닿은 마지막 걸음에만 보상이 온다.\n앞의 다섯 걸음이 잘한 것인지는 "
            "아무도\n알려 주지 않는다(1.2의 초원길).", ha="center", va="center", fontsize=10, color=INK,
            linespacing=1.5)
    ax.text(16.6 / 2, -0.5, "지도학습에는 ①~③이 없다. 문제마다 정답이 미리 붙어 있기 때문이다.",
            ha="center", va="center", fontsize=10.5, color=INK_2)
    save(fig, "fig03_what_makes_rl_different.png")


def fig04_agent_environment_loop():
    """에이전트와 환경이 주고받는 것(수식 없이). 왼쪽은 고리, 오른쪽 위는 시간을 따라 펼친 모습, 오른쪽 아래는 두 예."""
    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(-0.3, 5.5)
    ax.axis("off")

    def path(points, color):
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=1.8, solid_capstyle="round")
        arrow(ax, points[-2], points[-1], color=color, lw=1.8, ms=14)

    # 왼쪽: 고리
    bx, bw = 2.35, 2.9
    box(ax, bx, 3.75, bw, 1.15, fc=AGENT_LIGHT, ec=AGENT, lw=1.5, r=0.1)
    ax.text(bx + bw / 2, 4.52, "에이전트(보리)", ha="center", va="center", fontsize=13, weight="bold", color=INK)
    ax.text(bx + bw / 2, 4.1, "상태를 보고 행동을 고른다", ha="center", va="center", fontsize=10, color=INK_2)
    box(ax, bx, 0.45, bw, 1.15, fc=NEUTRAL_FILL, ec=INK_2, lw=1.5, r=0.1)
    ax.text(bx + bw / 2, 1.22, "환경(주인과 방)", ha="center", va="center", fontsize=13, weight="bold", color=INK)
    ax.text(bx + bw / 2, 0.8, "보상과 다음 상태를 돌려준다", ha="center", va="center", fontsize=10, color=INK_2)
    # 행동: 에이전트 오른쪽 → 환경 오른쪽
    path([(bx + bw, 4.32), (6.0, 4.32), (6.0, 1.02), (bx + bw + 0.02, 1.02)], AGENT)
    ax.text(6.13, 2.85, "행동", ha="left", va="center", fontsize=12, color=INK, weight="bold")
    ax.text(6.13, 2.5, "앉기, 짖기, …", ha="left", va="center", fontsize=10, color=INK_2)
    # 다음 상태(바깥 선)와 보상(안쪽 선): 환경 왼쪽 → 에이전트 왼쪽
    path([(bx, 0.8), (1.35, 0.8), (1.35, 4.52), (bx - 0.02, 4.52)], INK_2)
    path([(bx, 1.25), (1.9, 1.25), (1.9, 4.1), (bx - 0.02, 4.1)], REWARD)
    ax.text(1.22, 2.85, "다음 상태", ha="right", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(1.22, 2.5, "다시 '앉아!'", ha="right", va="center", fontsize=10, color=INK_2)
    ax.text(2.03, 2.85, "보상", ha="left", va="center", fontsize=11.5, color=INK, weight="bold")
    ax.text(2.03, 2.5, "간식 1 또는 0", ha="left", va="center", fontsize=10, color=INK_2)

    # 오른쪽 위: 시간을 따라 펼치기
    x0, step = 7.75, 0.82
    ax.text(x0 - 0.3, 5.15, "시간을 따라 펼치면", ha="left", va="center", fontsize=11.5, color=INK, weight="bold")
    kinds = ["상태", "행동", "보상"] * 3
    style = {"상태": (NEUTRAL_FILL, INK_2), "행동": (AGENT_LIGHT, AGENT), "보상": (REWARD_LIGHT, REWARD)}
    for i, kind in enumerate(kinds):
        fc, ec = style[kind]
        x = x0 + i * step
        box(ax, x - 0.33, 4.15, 0.66, 0.52, kind, fc=fc, ec=ec, fs=10, r=0.08)
        if i < len(kinds) - 1:
            arrow(ax, (x + 0.34, 4.41), (x + step - 0.34, 4.41), color=INK_2, lw=1.0, ms=8)
    ax.text(x0 + len(kinds) * step - 0.38, 4.41, "…", ha="left", va="center", fontsize=14, color=INK_2)
    for k in range(3):
        xc = x0 + (3 * k + 1) * step
        ax.plot([xc - 1.08 * step, xc + 1.08 * step], [3.98, 3.98], color=FADED, lw=1.0)
        ax.text(xc, 3.78, f"걸음 {k + 1}", ha="center", va="center", fontsize=10, color=INK_2)
    left, right = x0 - 0.33, x0 + len(kinds) * step - 0.1
    ax.plot([left, left, right, right], [3.55, 3.42, 3.42, 3.55], color=INK_2, lw=1.0)
    ax.text((left + right) / 2, 3.2, "한 판(에피소드): 처음부터 끝까지 이어진 걸음의 묶음", ha="center",
            va="center", fontsize=10, color=INK)

    # 오른쪽 아래: 두 예
    rows = [("상태", "주인이 '앉아'라고 말했다", "지금의 게임 화면"),
            ("행동", "앉기, 짖기, 돌기, …", "누를 버튼(왼쪽, 오른쪽, 점프)"),
            ("보상", "간식 1(안 앉았으면 0)", "그 사이 오른 점수"),
            ("한 판", "오늘 저녁 훈련 전체", "게임 시작부터 끝까지")]
    c1, c2 = x0 + 0.95, x0 + 4.25
    ax.text(c1, 2.62, "보리의 훈련", ha="left", va="center", fontsize=10.5, color=INK_2, weight="bold")
    ax.text(c2, 2.62, "게임", ha="left", va="center", fontsize=10.5, color=INK_2, weight="bold")
    for j, (k, a, b) in enumerate(rows):
        y = 2.15 - j * 0.53
        fc, ec = style.get(k, ("white", INK_2))
        box(ax, x0 - 0.3, y - 0.21, 1.05, 0.42, k, fc=fc, ec=ec, fs=10.5, r=0.06)
        ax.text(c1, y, a, ha="left", va="center", fontsize=10.5, color=INK)
        ax.text(c2, y, b, ha="left", va="center", fontsize=10.5, color=INK)
    save(fig, "fig04_agent_environment_loop.png")


# ---------------------------------------------------------------- 본문의 숫자
def fig05_reward_hacking_boat():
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
    save(fig, "fig05_reward_hacking_boat.png")


def numbers():
    """3절의 숫자: 1.2의 초원길을 아무렇게나 걸을 때 목표(주인)에 닿는 비율."""
    from rlstudy.meadow import Meadow, random_choice, walk
    env, rng = Meadow(seed=1), np.random.default_rng(1)
    n = 100_000
    goals = sum(walk(env, random_choice, rng)[1] == "goal" for _ in range(n))
    print(f"초원길을 아무렇게나 걷기: {n:,}판 가운데 {goals:,}판 성공 = {goals / n:.3%}  (100판에 한두 판)")


if __name__ == "__main__":
    if sys.argv[1:] == ["numbers"]:
        numbers()
    else:
        fig01_dog_training()
        fig02_three_kinds_of_learning()
        fig03_what_makes_rl_different()
        fig04_agent_environment_loop()
        fig05_reward_hacking_boat()
        numbers()
