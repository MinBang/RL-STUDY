"""1.4 README(장난감을 물고 오면)의 그림과 숫자를 만드는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -r requirements.txt
    python act1-foundations/ch04-toy-fetch/images/make_figures.py            # 그림 6장
    python act1-foundations/ch04-toy-fetch/images/make_figures.py numbers    # 본문의 숫자

무대는 1.2의 봄날의 초원길에 주인이 장난감을 하나 던져 둔 rlstudy.fetch.FetchMeadow입니다.
상태는 (칸, 장난감을 물었나)이고 번호로는 칸 + 16 × 물었나입니다. 지도를 알 때의 계산은 rlstudy.frozenlake의
value_iteration과 q_from_v를 그대로 씁니다. 손계산은 γ = 0.9이고, 할인율에 따른 변화는 γ = 0.5, 0.8, 0.9로 봅니다.
그림 도구(초원길, 보리, 주인, 판 그리기)는 1.3의 images/make_figures.py에서 빌려 씁니다.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("fig13", ROOT / "act1-foundations/ch03-rl-concepts/images/make_figures.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
F.OUT = OUT                                   # 그림은 이 장의 images/에 저장한다
plt = F.plt
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from rlstudy.fetch import CELLS, FetchMeadow, cell_of, follow, state  # noqa: E402
from rlstudy.frozenlake import DOWN, LEFT, RIGHT, UP, q_from_v, value_iteration  # noqa: E402
from rlstudy.meadow import ARROWS, discounted_returns  # noqa: E402

ENV = FetchMeadow()
TOY_C, TOY_EC = "#f6c343", "#b8860b"          # 장난감(노란 공): 강의 색표에 없는 새 물건이라 노랑을 따로 쓴다
NONTERM = [c for c in range(16) if CELLS[c] in "SF"]
LAYER0 = [c for c in NONTERM if c != 3]       # 장난감을 물지 않은 층에서 행동을 고르는 칸(3번 칸에 들어가면 곧 문다)
PLAN_A = [LEFT, RIGHT, UP, RIGHT, DOWN, DOWN, UP, DOWN, LEFT, DOWN, RIGHT, RIGHT]   # 1.2의 30번째 판
PLAN_B = [LEFT, RIGHT, UP, RIGHT, RIGHT, LEFT, DOWN, DOWN, DOWN, RIGHT]          # 같은 네 걸음 뒤 장난감을 물고 온 판
D_OWNER = {0: 6, 1: 5, 2: 4, 4: 5, 6: 3, 8: 4, 9: 3, 10: 2, 13: 2, 14: 1}         # 주인까지 가장 짧은 걸음 수
D_TOY = {0: 3, 1: 2, 2: 1, 4: 4, 6: 2, 8: 5, 9: 4, 10: 3, 13: 5, 14: 4}           # 장난감(3번 칸)까지 가장 짧은 걸음 수


def toy(ax, x, y, s=1.0, z=7):
    """장난감: 노란 공에 흰 줄무늬."""
    ax.add_patch(Circle((x, y), 0.16 * s, fc=TOY_C, ec=TOY_EC, lw=1.4, zorder=z))
    ax.plot([x - 0.15 * s, x + 0.15 * s], [y + 0.02 * s, y + 0.06 * s], color="white", lw=2.2 * s, zorder=z + 0.1)


def cells_of(traj):
    return [(s % 16, a, r, s2 % 16) for s, a, r, s2 in traj]


def solve(gamma):
    V, Q, sweeps = value_iteration(ENV, gamma)
    return V, Q, sweeps


def fetch_or_direct(V, gamma, c):
    """장난감을 물지 않은 칸 c에서 최적 행동이 장난감을 가지러 가는 길인가(가장 짧은 걸음 수로 따진 두 값을 견준다)."""
    fetch = gamma ** (D_TOY[c] - 1) * (1 + gamma * V[state(3, True)])
    direct = gamma ** (D_OWNER[c] - 1)
    return fetch, direct


def fig01_fetch_meadow():
    fig = plt.figure(figsize=(12.5, 5.2))
    ax = fig.add_axes([0.0, 0.0, 0.42, 1.0])
    F.hide_axes(ax, (-0.2, 4.2), (-0.3, 4.3))
    F.draw_meadow(ax, fs_label=10, goal_label=False)
    F.bori(ax, F.center(0), r=0.2)
    F.owner(ax, 3.62, 0.45, s=0.72)
    toy(ax, *F.center(3), s=1.15)
    ax.text(3.5, 3.12, "장난감", ha="center", fontsize=9.5, color=F.INK, zorder=8)
    a2 = fig.add_axes([0.44, 0.0, 0.56, 1.0])
    a2.set_xlim(0, 10)
    a2.set_ylim(0, 10)
    a2.axis("off")
    rows = [("장난감 없이 3번 칸에 들어가면 장난감을 문다", "+1", TOY_C, TOY_EC),
            ("장난감을 물고 주인(15번 칸)에게 닿는다", "+2", F.REWARD_SOFT, F.REWARD),
            ("장난감 없이 주인에게 닿는다(1.2의 간식과 같다)", "+1", F.REWARD_SOFT, F.REWARD),
            ("구덩이(5·7·11·12번 칸)에 빠진다, 그 밖의 걸음", "0", F.NEUTRAL_FILL, F.NEUTRAL)]
    a2.text(0.1, 9.35, "보상", fontsize=13, weight="bold", color=F.INK, va="center")
    for i, (txt, val, fc, ec) in enumerate(rows):
        y = 8.2 - i * 1.25
        F.box(a2, 0.1, y - 0.45, 1.2, 0.9, val, fc=fc, ec=ec, fs=14, weight="bold", lw=1.4)
        a2.text(1.6, y, txt, fontsize=11.5, color=F.INK, va="center")
    a2.text(0.1, 2.75, "규칙은 1.2와 같다: 출발 0번 칸, 네 방향, 울타리 쪽이면 제자리, 미끄러지지 않음(결정론적).\n"
                       "주인에게 닿거나 구덩이에 빠지면 판이 끝나고, 100걸음이 되면 잘린다. 장난감은 하나뿐이다.",
            fontsize=10.5, color=F.INK_2, va="center", linespacing=1.6)
    F.box(a2, 0.1, 0.55, 9.6, 1.1, "생각할 질문: 곧장 주인에게 갈까(+1), 장난감을 물고 갈까(+1, 그다음 +2)?",
          fc=F.AGENT_SOFT, ec=F.AGENT, fs=12, weight="bold", lw=1.4)
    F.save(fig, "fig01_fetch_meadow.png")


def fig02_two_layers():
    fig, ax = plt.subplots(figsize=(13.0, 6.4))
    F.hide_axes(ax, (-0.3, 10.6), (-2.1, 5.3))
    for k, (x0, title) in enumerate([(0.0, "물었나 = 0: 장난감 없음"), (6.2, "물었나 = 1: 장난감을 물었음")]):
        F.draw_meadow(ax, x0=x0, fs_label=9.5, goal_label=False, numbers=True)
        ax.text(x0 + 2.0, -0.35, title, ha="center", fontsize=13, weight="bold", color=F.AGENT if k else F.INK)
        gx, gy = F.center(15, x0)
        ax.text(gx, gy, "+2" if k else "+1", ha="center", va="center", fontsize=15, weight="bold", color="white",
                zorder=6)
        tx, ty = F.center(3, x0)
        if k == 0:
            ax.add_patch(Rectangle((x0 + 3, 3), 1, 1, fc="#f2f2f2", ec="white", hatch="///", lw=0, zorder=2.4))
            ax.text(tx, ty - 0.22, "들어가면\n곧 문다", ha="center", va="center", fontsize=8.5, color=F.INK_2,
                    zorder=6, linespacing=1.2)
        else:
            ax.text(tx, ty - 0.27, "보통 풀밭", ha="center", va="center", fontsize=8.5, color=F.INK_2, zorder=6)
    toy(ax, F.center(3)[0] + 0.18, F.center(3)[1] + 0.25, s=0.7)
    sx, sy = F.center(2)
    ex, ey = F.center(3, 6.2)
    F.arrow(ax, (sx + 0.2, sy + 0.25), (ex - 0.25, ey + 0.32), color=TOY_EC, lw=2.2, ms=16,
            connectionstyle="arc3,rad=-0.25", zorder=8)
    ax.text(5.1, 5.05, "2번 칸에서 →: 보상 +1, 장난감을 문 층으로 옮겨 간다", ha="center", fontsize=11.5, color=TOY_EC,
            weight="bold")
    ax.text(5.1, -1.15, "상태 = (칸, 장난감을 물었나), 번호로는 칸 + 16 × 물었나 → 16 × 2 = 32개", ha="center", fontsize=12,
            color=F.INK)
    ax.text(5.1, -1.75, "행동을 고르는 상태는 왼쪽 층 10칸 + 오른쪽 층 11칸 = 21개(왼쪽 층의 3번 칸에는 머물 수 없다)",
            ha="center", fontsize=10.5, color=F.INK_2)
    F.save(fig, "fig02_two_layers.png")


def fig03_two_episodes():
    A, B = follow(ENV, PLAN_A), follow(ENV, PLAN_B)
    gA, gB = discounted_returns(A, 0.9), discounted_returns(B, 0.9)
    fig = plt.figure(figsize=(14.5, 5.4))
    for k, (traj, title) in enumerate([(A, "(가) 판 A: 헤매다 장난감 없이 주인에게(12걸음)"),
                                       (B, "(나) 판 B: 헤매다 장난감을 물고 주인에게(10걸음)")]):
        ax = fig.add_axes([0.0 + k * 0.29, 0.02, 0.28, 0.86])
        F.hide_axes(ax, (-0.1, 4.1), (-0.1, 4.1))
        F.draw_meadow(ax, fs_label=9, goal_label=False, labels=True, tufts=False)
        if k == 1:
            toy(ax, F.center(3)[0] + 0.22, F.center(3)[1] + 0.25, s=0.6)
        else:
            toy(ax, F.center(3)[0], F.center(3)[1], s=0.8)
        F.draw_episode(ax, cells_of(traj), fs=7.5, lw=1.8, ms=11)
        ax.set_title(title, fontsize=11.5, loc="left")
    ax = fig.add_axes([0.62, 0.14, 0.37, 0.7])
    t = np.arange(12)
    ax.bar(t[:12] - 0.2, gA, width=0.38, color="#bdbdbd", label="판 A")
    ax.bar(np.arange(10) + 0.2, gB, width=0.38, color=F.AGENT, label="판 B")
    ax.set_xticks(range(12))
    ax.set_xlabel("걸음 t")
    ax.set_ylabel(r"리턴 $G_t$ ($\gamma = 0.9$)")
    ax.text(-0.75, gA[0] + 0.08, f"{gA[0]:.4f}", fontsize=9, color=F.INK_2)
    ax.text(0.0, gB[0] + 0.05, f"{gB[0]:.4f}", fontsize=9.5, color=F.AGENT, weight="bold")
    ax.annotate("t = 4: 장난감(+1)", xy=(4.2, gB[4]), xytext=(5.6, 2.25), fontsize=9.5, color=TOY_EC,
                arrowprops=dict(arrowstyle="-|>", color=TOY_EC, lw=1.1))
    ax.annotate("t = 9: 주인(+2)", xy=(9.2, gB[9]), xytext=(9.4, 2.3), fontsize=9.5, color=F.REWARD,
                arrowprops=dict(arrowstyle="-|>", color=F.REWARD, lw=1.1))
    ax.set_ylim(0, 2.6)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(다) 걸음마다의 리턴: 끝에서부터 거꾸로 정산", fontsize=11.5, loc="left")
    F.tidy(ax)
    F.save(fig, "fig03_two_episodes.png")


def fig04_cell14_choice():
    fig = plt.figure(figsize=(13.5, 5.2))
    ax = fig.add_axes([0.0, 0.02, 0.36, 0.88])
    F.hide_axes(ax, (-0.1, 4.1), (-0.1, 4.1))
    F.draw_meadow(ax, fs_label=9, goal_label=False, tufts=False)
    toy(ax, *F.center(3), s=0.8)
    F.bori(ax, (F.center(14)[0] - 0.22, F.center(14)[1] + 0.22), r=0.14)
    loop = follow(ENV, [UP, UP, UP, RIGHT, LEFT, DOWN, DOWN, DOWN, RIGHT], start_cell=14)
    F.draw_episode(ax, cells_of(loop), fs=7.5, lw=1.8, ms=11)
    ax.set_title("(가) 장난감 없이 14번 칸에 섰다: 바로 들어갈까, 가지러 갈까", fontsize=11.5, loc="left")
    ax2 = fig.add_axes([0.43, 0.14, 0.55, 0.72])
    g = np.linspace(0.5, 1.0, 201)
    ax2.plot(g, np.ones_like(g), color=F.REWARD, lw=2.4, label="바로 주인에게: $G = 1$ (1걸음, +1)")
    ax2.plot(g, g ** 3 + 2 * g ** 8, color=F.AGENT, lw=2.4,
             label=r"장난감을 가지러: $G = \gamma^{3} \cdot 1 + \gamma^{8} \cdot 2$ (9걸음)")
    gs = 0.8265
    ax2.axvline(gs, color=F.INK_3, ls="--", lw=1.2)
    ax2.text(gs + 0.005, 2.55, r"$\gamma \approx 0.83$에서 같아진다", fontsize=10.5, color=F.INK_2)
    for gg in (0.8, 0.9):
        v = gg ** 3 + 2 * gg ** 8
        ax2.plot([gg], [v], "o", color=F.AGENT, ms=7)
        ax2.text(gg + 0.008, v - 0.17, rf"$\gamma = {gg}$: {v:.4f}", fontsize=10, color=F.AGENT)
    ax2.set_xlabel(r"할인율 $\gamma$")
    ax2.set_ylabel("14번 칸에서의 리턴")
    ax2.set_ylim(0, 3.1)
    ax2.legend(frameon=False, loc="upper left", fontsize=10.5)
    ax2.set_title("(나) 할인율에 따라 답이 바뀐다", fontsize=11.5, loc="left")
    F.tidy(ax2)
    F.save(fig, "fig04_cell14_choice.png")


def draw_layer_values(ax, V, Q, layer, x0=0.0, vmax=2.2, title=""):
    vals = np.array([V[state(c, layer)] for c in range(16)])
    F.draw_meadow(ax, x0=x0, values=vals, vmax=vmax, labels=True, fs_label=9, goal_label=False, numbers=True)
    for c in NONTERM:
        cx, cy = F.center(c, x0)
        if layer == 0 and c == 3:
            ax.add_patch(Rectangle((x0 + 3, 3), 1, 1, fc="#f2f2f2", ec="white", hatch="///", lw=0, zorder=2.4))
            ax.text(cx, cy, "—", ha="center", va="center", fontsize=12, color=F.INK_2, zorder=6)
            continue
        s = state(c, layer)
        v = V[s]
        dark = v / vmax > 0.55
        ax.text(cx, cy - 0.2, f"{v:.4f}", ha="center", va="center", fontsize=9, color="white" if dark else F.INK,
                zorder=6)
        best = np.flatnonzero(np.isclose(Q[s], Q[s].max()))
        for a in best:
            dx, dy = F.VEC[a]
            F.arrow(ax, (cx + 0.02 * dx, cy + 0.12 + 0.02 * dy), (cx + 0.24 * dx, cy + 0.12 + 0.24 * dy),
                    color="white" if dark else F.AGENT, lw=2.0, ms=10, zorder=6)
    gx, gy = F.center(15, x0)
    ax.text(gx, gy, "+2" if layer else "+1", ha="center", va="center", fontsize=13, weight="bold", color="white",
            zorder=6)
    ax.set_title(title, fontsize=12, loc="left") if title else None


def fig05_values():
    V, Q, _ = solve(0.9)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 6.2))
    for ax, layer, title in ((a1, 0, "(가) 장난감 없음: V*(칸, 0)"), (a2, 1, "(나) 장난감을 물었음: V*(칸, 1)")):
        F.hide_axes(ax, (-0.1, 4.1), (-0.6, 4.1))
        draw_layer_values(ax, V, Q, layer)
        ax.set_title(title, fontsize=12.5, loc="left")
    toy(a1, F.center(3)[0] + 0.25, F.center(3)[1] + 0.25, s=0.55)
    a1.text(2.0, -0.4, "2번 칸에서 → (장난감으로): 1 + 0.9 × 1.3122 = 2.1810", ha="center", fontsize=10.5, color=F.AGENT)
    a2.text(2.0, -0.4, "1.3의 최적 가치 × 2: 2 × 0.9^(주인까지 걸음 수 − 1)", ha="center", fontsize=10.5, color=F.AGENT)
    fig.suptitle(r"최적 가치와 최적 행동($\gamma = 0.9$, 화살표가 둘이면 동점)", fontsize=13, x=0.02, ha="left", y=1.0)
    F.save(fig, "fig05_values.png")


def fig06_policy_by_gamma():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.6))
    for ax, gamma in zip(axes, (0.5, 0.8, 0.9)):
        V, Q, _ = solve(gamma)
        F.hide_axes(ax, (-0.1, 4.1), (-0.7, 4.1))
        F.draw_meadow(ax, labels=True, fs_label=9, goal_label=False, tufts=False)
        for c in LAYER0:
            fetch, direct = fetch_or_direct(V, gamma, c)
            go_toy = fetch > direct + 1e-12
            r, col = divmod(c, 4)
            ax.add_patch(Rectangle((col + 0.04, 3 - r + 0.04), 0.92, 0.92, fc=F.AGENT_SOFT if go_toy else F.REWARD_SOFT,
                                   ec=F.AGENT if go_toy else F.REWARD, lw=1.6, zorder=2.6))
            cx, cy = F.center(c)
            s = state(c, 0)
            for a in np.flatnonzero(np.isclose(Q[s], Q[s].max())):
                dx, dy = F.VEC[a]
                F.arrow(ax, (cx + 0.03 * dx, cy + 0.03 * dy), (cx + 0.3 * dx, cy + 0.3 * dy),
                        color=F.AGENT if go_toy else F.REWARD, lw=2.2, ms=11, zorder=6)
        toy(ax, *F.center(3), s=0.8)
        ax.set_title(rf"$\gamma = {gamma}$", fontsize=13, loc="left")
    axes[0].text(2.0, -0.45, "8·9·10·13·14번 칸은 곧장 주인에게", ha="center", fontsize=10.5, color=F.REWARD)
    axes[1].text(2.0, -0.45, r"8·9·10번 칸도 장난감을 가지러($\gamma > 0.72$)", ha="center", fontsize=10.5, color=F.AGENT)
    axes[2].text(2.0, -0.45, r"13·14번 칸까지 장난감을 가지러($\gamma > 0.83$)", ha="center", fontsize=10.5, color=F.AGENT)
    fig.suptitle("장난감 없는 칸의 최적 행동: 보라 = 장난감을 가지러 간다, 청록 = 곧장 주인에게 간다", fontsize=13, x=0.02,
                 ha="left", y=1.02)
    F.save(fig, "fig06_policy_by_gamma.png")


def numbers():
    np.set_printoptions(precision=4, suppress=True)
    A, B = follow(ENV, PLAN_A), follow(ENV, PLAN_B)
    for name, traj in (("판 A(1.2의 30번째 판)", A), ("판 B(장난감을 물고 온 판)", B)):
        print(name, len(traj), "걸음:", " ".join(f"{s % 16}{ARROWS[a]}{r:g}" for s, a, r, _ in traj), "→", traj[-1][3] % 16)
        for g in (0.9, 1.0, 0.5):
            print(f"   G_t (γ = {g}):", np.round(discounted_returns(traj, g), 4))
    for g in (0.5, 0.7, 0.8, 0.85, 0.9, 1.0):
        print(f"γ = {g}: 출발 칸 곧장 γ^5 = {g ** 5:.5f}, 장난감 길 γ^2 + 2γ^7 = {g ** 2 + 2 * g ** 7:.4f};"
              f" 14번 칸 곧장 1, 가지러 γ^3 + 2γ^8 = {g ** 3 + 2 * g ** 8:.4f}")
    lo, hi = 0.5, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if m ** 3 + 2 * m ** 8 < 1 else (lo, m)
    lo2, hi2 = 0.5, 1.0
    for _ in range(60):
        m = (lo2 + hi2) / 2
        lo2, hi2 = (m, hi2) if m + 2 * m ** 6 < 1 else (lo2, m)
    print(f"갈림 γ: d − k = −3(13·14번 칸) {lo:.4f}, d − k = −1(8·9·10번 칸) {lo2:.4f}")
    for gamma in (0.9, 0.8, 0.5):
        V, Q, sw = solve(gamma)
        print(f"[γ = {gamma}] 훑기 {sw}번")
        print("   V*(칸, 0) =", {c: round(V[state(c, 0)], 4) for c in LAYER0})
        print("   V*(칸, 1) =", {c: round(V[state(c, 1)], 4) for c in NONTERM})
        print("   장난감을 가지러 가는 칸:", [c for c in LAYER0 if fetch_or_direct(V, gamma, c)[0] > fetch_or_direct(V, gamma, c)[1]])
        for c, l in ((2, 0), (2, 1), (14, 0), (6, 0), (10, 0), (0, 0)):
            print(f"   Q*(({c}, {l}), ←↓→↑) =", np.round(Q[state(c, l)], 4))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "numbers":
        numbers()
        return
    fig01_fetch_meadow()
    fig02_two_layers()
    fig03_two_episodes()
    fig04_cell14_choice()
    fig05_values()
    fig06_policy_by_gamma()


if __name__ == "__main__":
    main()
