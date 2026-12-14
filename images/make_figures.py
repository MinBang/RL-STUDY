"""저장소 첫 화면(README.md)의 그림과, 장마다 '계보 속 위치'에 싣는 이정표(milestones/)를 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python images/make_figures.py
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
BLUE, BLUE_SOFT = "#257de0", "#dcebfb"
FUT_EC, FUT_TX = "#cfcfcf", "#a3a3a3"
plt.rcParams.update({"font.family": ["NanumGothic", "DejaVu Sans"], "savefig.dpi": 200, "axes.unicode_minus": False})

# 막 번호, 막 이름, [(장 번호, 짧은 이름, 이번에 쓴 장인가)]
COURSE = [
    ("1", "1막\n기초", DATA, DATA_SOFT, [("1.1", "강화학습이란", True), ("1.2", "초원길 이야기", True), ("1.3", "개념 정리", True),
                                        ("1.4", "물어 오기", True), ("1.5", "MC·Q-학습", True),
                                        ("1.6", "미끄러운 길", True), ("1.7", "아타리", True)]),
    ("2", "2막\n에피소드 기억", GOOD, GOOD_SOFT, [("2.1", "MFEC", True), ("2.2", "NEC", False)]),
    ("3", "3막\n가치 근사", BLUE, BLUE_SOFT, [("3.1", "DQN", False), ("3.2", "Double DQN", False)]),
    ("4", "4막\n정책 경사", ACCENT, ACCENT_SOFT, [("4.1", "A2C", False), ("4.2", "A3C", False)]),
]
ORDER = [n for *_, chs in COURSE for n, _, _ in chs]
NAMES = {n: t for *_, chs in COURSE for n, t, _ in chs}
READY = {n: r for *_, chs in COURSE for n, _, r in chs}


def box(ax, x, y, w, h, text, fc, ec, fs=11, color=INK, weight="normal", lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, linespacing=1.15)


def arrow(ax, a, b, color=INK_2, lw=1.0, ms=7):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0))


def milestone(current):
    """강의 전체 지도 위에 이 장의 자리를 표시한다. 지나온 장은 막의 색으로 칠하고, 앞으로 갈 장은 흐리게,
    아직 쓰지 않은 장(준비 중)은 점선으로 그린다."""
    k = ORDER.index(current)
    W, H, STEP, X0 = 1.15, 0.62, 1.27, 1.75
    fig, ax = plt.subplots(figsize=(10.9, 5.6))
    ax.set_xlim(0, 10.9)
    ax.set_ylim(-0.75, 5.0)
    ax.axis("off")
    for r, (_, label, ec, fc, chs) in enumerate(COURSE):
        y = 4.0 - r * 1.32
        first = chs[0][0]
        ax.text(0.05, y + H / 2, label, fontsize=12, weight="bold", va="center", linespacing=1.2,
                color=ec if ORDER.index(first) <= k else FUT_TX)
        prev = None
        for j, (n, t, ready) in enumerate(chs):
            x = X0 + j * STEP
            i = ORDER.index(n)
            lab = f"{n}\n{t}"
            if prev is not None:
                arrow(ax, (prev + 0.01, y + H / 2), (x - 0.01, y + H / 2), color=INK_2 if i <= k else FUT_EC)
            if not ready:
                box(ax, x, y, W, H, lab + "\n(준비 중)", "white", FUT_EC, fs=9.5, color=FUT_TX, ls=(0, (3, 2)))
            elif i < k:
                box(ax, x, y, W, H, lab, fc, ec, fs=10.5)
            elif i == k:
                box(ax, x, y, W, H, lab, ec, ec, fs=10.5, color="white", weight="bold", lw=2.0)
                ax.annotate("지금 여기", (x + W / 2, y + H + 0.03), xytext=(x + W / 2, y + H + 0.3), ha="center",
                            va="bottom", fontsize=12, weight="bold", color=ec,
                            arrowprops=dict(arrowstyle="-|>", color=ec, lw=1.5, mutation_scale=11, shrinkA=0, shrinkB=0))
            else:
                box(ax, x, y, W, H, lab, "white", FUT_EC, fs=10.5, color=FUT_TX)
            prev = x + W
    # 1막에서 각 계보로
    for r in (1, 2, 3):
        y = 4.0 - r * 1.32
        ax.plot([X0 - 0.28, X0 - 0.28], [4.0, y + H / 2], color="#d6d6d6", lw=1.0, zorder=0)
        arrow(ax, (X0 - 0.28, y + H / 2), (X0 - 0.01, y + H / 2), color="#d6d6d6")
    ready_total = sum(READY.values())
    pos = [n for n in ORDER if READY[n]].index(current) + 1
    cur_ec = next(ec for _, _, ec, _, chs in COURSE if any(n == current for n, _, _ in chs))   # 지금 장이 속한 막의 색
    for x, fc, ec, t, ls in [(X0, DATA_SOFT, DATA, "지나온 장", "-"), (X0 + 1.45, cur_ec, cur_ec, "지금 이 장", "-"),
                             (X0 + 2.95, "white", FUT_EC, "앞으로 갈 장", "-"), (X0 + 4.6, "white", FUT_EC, "준비 중", (0, (3, 2)))]:
        ax.add_patch(FancyBboxPatch((x, -0.62), 0.28, 0.2, boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=1.0, ls=ls))
        ax.text(x + 0.36, -0.52, t, fontsize=10.5, va="center", color=INK_2)
    ax.text(10.85, -0.15, f"지금까지 쓴 {ready_total}장 가운데 {pos}번째 장", fontsize=11.5, va="center", ha="right", color=INK,
            weight="bold")
    act, num = current.split(".")
    out = OUT / "milestones"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"m{act}-{int(num):02d}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_milestones():
    for n in ORDER:
        if READY[n]:
            milestone(n)
    print("saved milestones")


def fig01_course_map():
    """첫 화면의 강의 지도: 1막(기초) 일곱 장에서 세 계보로 갈라진다. 이번에 쓴 장은 막의 색, 준비 중인 장은 점선."""
    W, H, STEP, X0 = 1.15, 0.62, 1.27, 1.75
    fig, ax = plt.subplots(figsize=(10.9, 5.3))
    ax.set_xlim(0, 10.9)
    ax.set_ylim(-0.75, 4.85)
    ax.axis("off")
    for r, (_, label, ec, fc, chs) in enumerate(COURSE):
        y = 4.0 - r * 1.32
        ax.text(0.05, y + H / 2, label, fontsize=12, weight="bold", va="center", linespacing=1.2, color=ec)
        prev = None
        for j, (n, t, ready) in enumerate(chs):
            x = X0 + j * STEP
            if prev is not None:
                arrow(ax, (prev + 0.01, y + H / 2), (x - 0.01, y + H / 2), color=INK_2 if ready else FUT_EC)
            if ready:
                box(ax, x, y, W, H, f"{n}\n{t}", fc, ec, fs=10.5)
            else:
                box(ax, x, y, W, H, f"{n}\n{t}\n(준비 중)", "white", FUT_EC, fs=9.5, color=FUT_TX, ls=(0, (3, 2)))
            prev = x + W
    for r in (1, 2, 3):
        y = 4.0 - r * 1.32
        ax.plot([X0 - 0.28, X0 - 0.28], [4.0, y + H / 2], color="#bdbdbd", lw=1.0, zorder=0)
        arrow(ax, (X0 - 0.28, y + H / 2), (X0 - 0.01, y + H / 2), color="#bdbdbd")
    ax.text(X0 + 2.6, 2.68 + H / 2, "한 번 잘된 일을 기억해 빨리 배운다", fontsize=10.5, va="center", color=GOOD)
    ax.text(X0 + 2.6, 1.36 + H / 2, "신경망으로 가치를 일반화한다", fontsize=10.5, va="center", color=FUT_TX)
    ax.text(X0 + 2.6, 0.04 + H / 2, "정책을 직접 고친다", fontsize=10.5, va="center", color=FUT_TX)
    ax.text(X0, -0.55, "1막은 모든 계보가 함께 쓰는 바탕이고, 2~4막은 계보마다 하나씩입니다. 점선은 아직 쓰지 않은 장입니다.",
            fontsize=10, color=INK_2, va="center")
    fig.savefig(OUT / "fig01_course_map.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved fig01_course_map.png")


if __name__ == "__main__":
    fig01_course_map()
    fig_milestones()
