"""Animations shown at the top of the README.

    python simulation/make_animation.py

1. figures/water_filling.gif
   Left: the simplex for three real stocks (MSFT, KO, NVDA, 2015-2019 returns),
   with the level lines of the objective. Projected gradient takes a step that
   leaves the triangle, then the projection pulls it back. Frank-Wolfe, which
   never leaves the triangle, zigzags next to it.
   Right: how that projection is computed. The coordinates of the step are
   columns, the water level kappa goes down until exactly one unit of water
   sits above it, and the water above each column is the new portfolio.

2. figures/frontier.gif
   26 stocks: the target return r0 increases, the optimal portfolio slides
   along the efficient frontier and its weights change.

Everything is computed with the package code (waterfill.projection,
waterfill.solvers, waterfill.portfolio); nothing is drawn by hand.
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from waterfill import Portfolio, frank_wolfe, projected_gradient  # noqa: E402
from waterfill.data import load_prices  # noqa: E402
from waterfill.projection import g, project_newton  # noqa: E402

FIG = ROOT / "figures"
BLUE, ORANGE, WATER, GREY = "#1f77b4", "#ff7f0e", "#6baed6", "0.35"
V = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])  # triangle vertices
DPI = 90

plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def to2d(x):
    """Point of the plane sum x = 1 (any sign) -> 2D coordinates in the picture.

    A vector that is not on the plane is first moved along (1, ..., 1), which
    does not change its projection onto the simplex.
    """
    x = np.asarray(x, dtype=float)
    x = x - (x.sum(axis=-1, keepdims=True) - 1.0) / 3.0
    return x @ V


def from2d(P):
    """Inverse of to2d on the plane."""
    A = np.vstack([V.T, np.ones(3)])
    sol = np.linalg.solve(A, np.vstack([P.T, np.ones(P.shape[0])]))
    return sol.T


def frame(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    return im.copy()


def save_gif(frames, durations, path):
    pal = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
           for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True, disposal=2)
    print("wrote", path.relative_to(ROOT).as_posix(), f"({path.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


# ---------------------------------------------------------------------------
# 1. water filling
# ---------------------------------------------------------------------------

def demo_problem():
    names = ("MSFT", "KO", "NVDA")
    prices = load_prices("2015-01-01", "2019-12-31", names)
    base = Portfolio.from_prices(prices, r0=0.0, kind="returns")
    return Portfolio(base.Q, base.r, r0=0.47, eta=0.1, names=names)


def water_filling_gif(detailed=7, total=70):
    prob = demo_problem()
    xs = prob.solve_exact()
    x0 = np.array([0.1, 0.8, 0.1])          # start: mostly Coca-Cola, the "safe" stock
    tau = 1.8 / prob.curvature_on()[-1]    # below 2 / (largest curvature on the plane)
    pg = projected_gradient(prob, x0, n_iter=total, step=tau)
    fw = frank_wolfe(prob, x0, n_iter=total)
    fstar = prob.f(xs)

    # background: level lines of f on the plane
    gx, gy = np.meshgrid(np.linspace(-0.35, 1.35, 260), np.linspace(-0.45, 1.15, 240))
    B = from2d(np.c_[gx.ravel(), gy.ravel()])
    F = np.array([prob.f(b) for b in B]).reshape(gx.shape)
    levels = fstar + np.geomspace(1e-3, F.max() - fstar, 22)

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.12)
    frames, durations = [], []

    def draw_left(k, step_to=None, snap=False, show_fw=True):
        axL.clear()
        axL.contour(gx, gy, F, levels=levels, colors="0.75", linewidths=0.6)
        axL.add_patch(Polygon(V, closed=True, facecolor="#f4f1ea", edgecolor="0.25", lw=1.4, zorder=1))
        for vtx, name, off in zip(V, prob.names, [(-0.08, -0.07), (-0.04, -0.07), (0.05, -0.01)]):
            axL.text(vtx[0] + off[0], vtx[1] + off[1], f"100% {name}", fontsize=9.5, color=GREY)
        P = to2d(np.array(pg.xs[: k + 1]))
        axL.plot(P[:, 0], P[:, 1], "-", color=BLUE, lw=1.4, zorder=4)
        axL.plot(P[:, 0], P[:, 1], "o", color=BLUE, ms=3.5, zorder=4, label="projected gradient")
        if show_fw:
            Q = to2d(np.array(fw.xs[: k + 1]))
            axL.plot(Q[:, 0], Q[:, 1], "-", color=ORANGE, lw=1.6, alpha=0.95, zorder=5)
            axL.plot(Q[:, 0], Q[:, 1], "o", color=ORANGE, ms=3, zorder=5, label="Frank-Wolfe (no projection)")
        s = to2d(xs)
        axL.plot(*s, marker="*", color="#d62728", ms=14, zorder=5, label="optimum")
        if step_to is not None:
            a, b = to2d(pg.xs[k]), to2d(step_to)
            axL.annotate("", xy=b, xytext=a, zorder=6,
                         arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
            axL.plot(*b, "o", mfc="white", mec=BLUE, ms=6, zorder=6)
            if snap:
                c = to2d(pg.xs[k + 1])
                axL.plot([b[0], c[0]], [b[1], c[1]], ":", color=BLUE, lw=1.4, zorder=6)
        axL.set_xlim(-0.35, 1.35)
        axL.set_ylim(-0.45, 1.15)
        axL.set_aspect("equal")
        axL.axis("off")
        axL.legend(loc="upper left", fontsize=9, frameon=False, borderaxespad=0.2)
        axL.set_title(f"iteration {k}    f(x) - f* = {prob.f(pg.xs[k]) - fstar:.1e}  (projected gradient)",
                      fontsize=10.5)

    def draw_right(y, kappa, names, final=False):
        axR.clear()
        idx = np.arange(len(y))
        top = max(y.max(), 1.0) + 0.15
        low = min(y.min(), kappa, 0.0) - 0.25
        axR.bar(idx, y - low, bottom=low, color="#e6e6e6", edgecolor="0.4", width=0.6)
        water = np.maximum(y - kappa, 0.0)
        axR.bar(idx, water, bottom=kappa, color=WATER, edgecolor=BLUE, width=0.6)
        axR.axhline(kappa, color=BLUE, lw=1.8)
        axR.text(len(y) - 0.45, kappa, r" $\kappa$", va="center", color=BLUE, fontsize=12)
        for i in idx:
            axR.text(i, low - 0.04, names[i], ha="center", va="top", fontsize=10)
            if water[i] > 0:
                axR.text(i, kappa + water[i] / 2, f"{water[i]:.2f}", ha="center", va="center",
                         fontsize=9.5, color="#08306b")
        tot = water.sum()
        axR.set_title(("new portfolio: " if final else "") +
                      f"water above the line = {tot:.2f}" + ("" if final else "  (want 1)"),
                      fontsize=10.5, color="#08306b" if abs(tot - 1) < 1e-9 else "0.2")
        axR.set_ylim(low - 0.2, top)
        axR.set_xlim(-0.6, len(y) - 0.2)
        axR.set_xticks([])
        axR.set_ylabel(r"coordinates of $y = x - \tau\,\nabla f(x)$")

    fig.suptitle("Projected gradient on the simplex: step out, then let the water find its level",
                 fontsize=12.5)

    for k in range(total):
        y = pg.extra["y"][k]
        res = project_newton(y)
        if k < detailed:
            nsub = 9 if k < 3 else 5
            draw_left(k, step_to=y)
            draw_right(y, y.max(), prob.names)
            frames.append(frame(fig))
            durations.append(700 if k == 0 else 350)
            for kap in np.linspace(y.max(), res.kappa, nsub)[1:]:
                draw_right(y, kap, prob.names, final=False)
                frames.append(frame(fig))
                durations.append(110)
            draw_left(k, step_to=y, snap=True)
            draw_right(y, res.kappa, prob.names, final=True)
            frames.append(frame(fig))
            durations.append(900 if k < 3 else 500)
        elif k % 3 == 0:
            draw_left(k + 1)
            draw_right(y, res.kappa, prob.names, final=True)
            frames.append(frame(fig))
            durations.append(120)
    draw_left(total)
    frames.append(frame(fig))
    durations.append(2500)
    plt.close(fig)
    save_gif(frames, durations, FIG / "water_filling.gif")
    frames[len(frames) // 6].save(FIG / "water_filling_still.png")
    assert abs(g(pg.extra["y"][0], project_newton(pg.extra["y"][0]).kappa)) < 1e-12


# ---------------------------------------------------------------------------
# 2. frontier
# ---------------------------------------------------------------------------

def frontier_gif(n_points=40):
    prices = load_prices("2015-01-01", "2019-12-31")
    names = list(prices.columns)
    base = Portfolio.from_prices(prices, r0=0.0, kind="returns")
    r0s = np.linspace(base.r.min(), base.r.max(), n_points)
    X, x = [], None
    for r0 in r0s:
        x = Portfolio(base.Q, base.r, r0, 1e-4).solve_exact(x_init=x)
        X.append(x)
    X = np.array(X)
    rets = X @ base.r
    vols = np.sqrt(np.einsum("ki,ij,kj->k", X, base.Q, X))
    av, ar = np.sqrt(np.diag(base.Q)), base.r
    cmap = plt.get_cmap("tab20")
    colors = {n: cmap(i % 20) for i, n in enumerate(names)}

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.13, wspace=0.28)
    frames, durations = [], []
    for k in range(n_points):
        axL.clear()
        axL.scatter(av, ar, color="0.6", s=10)
        for n, v, r in zip(names, av, ar):
            axL.annotate(n, (v, r), fontsize=6.5, color="0.5", xytext=(2, 2), textcoords="offset points")
        axL.plot(vols, rets, color="0.85", lw=3)
        axL.plot(vols[: k + 1], rets[: k + 1], color=BLUE, lw=3)
        axL.plot(vols[k], rets[k], "o", color="#d62728", ms=9)
        axL.axhline(r0s[k], color="#d62728", lw=0.8, ls=":")
        axL.set_xlabel("annualized volatility")
        axL.set_ylabel("annualized mean return")
        axL.set_title(f"target r0 = {r0s[k]:.0%}   ->   return {rets[k]:.0%}, volatility {vols[k]:.0%}",
                      fontsize=10.5)
        axL.grid(alpha=0.25)
        axR.clear()
        order = np.argsort(-X[k])[:8]
        w = X[k][order]
        axR.barh(np.arange(len(order))[::-1], w, color=[colors[names[i]] for i in order])
        for j, i in enumerate(order):
            if w[j] > 0.004:
                axR.text(w[j] + 0.01, len(order) - 1 - j, f"{names[i]}  {w[j]:.0%}", va="center", fontsize=9.5)
        axR.set_xlim(0, 1.15)
        axR.set_yticks([])
        axR.set_xlabel("weight")
        axR.set_title(f"largest holdings ({int((X[k] > 1e-6).sum())} stocks in the portfolio)", fontsize=10.5)
        fig.suptitle("Sliding along the long-only efficient frontier, 26 US stocks, 2015-2019", fontsize=12.5)
        frames.append(frame(fig))
        durations.append(1200 if k in (0, n_points - 1) else 220)
    plt.close(fig)
    save_gif(frames, durations, FIG / "frontier.gif")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    water_filling_gif()
    frontier_gif()
