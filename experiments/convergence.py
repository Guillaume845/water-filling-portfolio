"""Six ways to minimize the portfolio objective on the simplex, and the step size.

    python experiments/convergence.py

Writes figures/convergence.png and figures/step_size.png.
"""
import numpy as np

from common import COLORS, plt, save
from waterfill import (Portfolio, away_frank_wolfe, fista, frank_wolfe, mirror_descent,
                       projected_gradient)
from waterfill.data import load_prices
from waterfill.portfolio import original_problem

SOLVERS = {
    "projected gradient": lambda p, K: projected_gradient(p, n_iter=K),
    "FISTA": lambda p, K: fista(p, n_iter=K),
    "FISTA (strongly convex)": lambda p, K: fista(p, n_iter=K, strongly_convex=True),
    "Frank-Wolfe": lambda p, K: frank_wolfe(p, n_iter=K),
    "away-step Frank-Wolfe": lambda p, K: away_frank_wolfe(p, n_iter=K),
    "mirror descent": lambda p, K: mirror_descent(p, n_iter=K),
}


def market_problem():
    """26 stocks, 2015-2019 daily returns, target = 75th percentile of the asset returns."""
    prices = load_prices("2015-01-01", "2019-12-31")
    base = Portfolio.from_prices(prices, r0=0.0, kind="returns")
    r0 = float(np.quantile(base.r, 0.75))
    return Portfolio.from_prices(prices, r0=r0, eta=1e-3, kind="returns")


def panel(ax, prob, K, title):
    xs = prob.solve_exact()
    fs = prob.f(xs)
    floor = 1e-15 * max(1, abs(fs))
    print(f"\n{title}: n={prob.n}, L={prob.L:.4g}, mu={prob.mu:.4g}, L/mu={prob.L / prob.mu:.4g}, "
          f"support of x* = {int((xs > 0).sum())} assets")
    for name, run in SOLVERS.items():
        tr = run(prob, K)
        gap = np.maximum(np.array(tr.fvals) - fs, floor)
        ax.semilogy(gap, color=COLORS[name], lw=1.6, label=name)
        hit = np.flatnonzero(gap <= 1e-8 * max(1, abs(fs)))
        print(f"  {name:26s} relative gap 1e-8 at k = {int(hit[0]) if hit.size else '-':>5}"
              f"   gap after {K}: {gap[-1]:.1e}")
    ax.set_ylim(floor * 0.5, None)
    ax.set_xlabel("iteration k")
    ax.set_ylabel(r"$f(x_k) - f^*$")
    ax.set_title(title)


def critical_step(prob, lo=1.0, hi=4.0, K=3000):
    """Largest c such that projected gradient with step c/L still converges (bisection)."""
    fs = prob.f(prob.solve_exact())

    def ok(c):
        return projected_gradient(prob, n_iter=K, step=c / prob.L).fvals[-1] - fs < 1e-9

    for _ in range(25):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def step_size(prob, K=150):
    xs = prob.solve_exact()
    fs = prob.f(xs)
    L = prob.L
    lam_plane = prob.curvature_on()
    lam_face = prob.curvature_on(xs > 0)
    c_star = critical_step(prob)
    print(f"\nstep limits, 4 assets: 2/L = {2 / L:.3e}, 2/lambda_max(plane) = {2 / lam_plane[-1]:.3e}, "
          f"observed = {c_star / L:.3e}, 2/lambda_max(face) = {2 / lam_face[-1]:.3e}")
    print(f"eigenvalues: mu = {prob.mu:.4g}, L = {L:.4g}; on the plane {np.round(lam_plane, 2)}; "
          f"on the face of x* {np.round(lam_face, 2)}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    ax = axes[0]
    for c, col in [(1.0, "#1f77b4"), (1.9, "#08306b"), (2.5, "#ff7f0e"), (2.7, "#d62728")]:
        tr = projected_gradient(prob, n_iter=K, step=c / L)
        ax.semilogy(np.maximum(np.array(tr.fvals) - fs, 1e-16), color=col, lw=1.6,
                    label=rf"$\tau = {c}/L$")
    tr = projected_gradient(prob, n_iter=K, step=1e-3)
    ax.semilogy(np.maximum(np.array(tr.fvals) - fs, 1e-16), color="0.5", ls="--", lw=1.2,
                label=r"$\tau = 10^{-3}$, picked by hand in the course")
    ax.set_xlabel("iteration k")
    ax.set_ylabel(r"$f(x_k) - f^*$")
    ax.set_title(f"Steps above 2/L still work, up to about {c_star:.2f}/L")
    ax.legend(fontsize=8.5, loc="lower left")

    ax = axes[1]
    tr = projected_gradient(prob, n_iter=K)
    d = np.array([np.linalg.norm(x - xs) for x in tr.xs])
    k = np.arange(K + 1)
    q_txt, q_plane, q_face = 1 - prob.mu / L, 1 - lam_plane[0] / L, 1 - lam_face[0] / L
    ax.semilogy(k, np.maximum(d, 1e-17), color="#1f77b4", lw=2.2,
                label=r"$\|x_k - x^*\|$ with $\tau = 1/L$")
    ax.semilogy(k, d[0] * q_txt ** k, ":", color="0.3",
                label=rf"textbook bound $(1-\mu/L)^k$, rate {q_txt:.4f}")
    ax.semilogy(k, d[0] * q_plane ** k, "--", color="0.3",
                label=rf"bound on the plane $x_1 + \dots + x_n = 1$, rate {q_plane:.4f}")
    k0 = 100
    ax.semilogy(k[72:], d[k0] * q_face ** (k[72:] - k0), color="#d62728", lw=1, alpha=0.9,
                label=rf"curvature on the face of $x^*$, rate {q_face:.4f}")
    ax.set_ylim(1e-17, 3)
    ax.set_xlabel("iteration k")
    ax.set_title("The rate is set by the curvature on the active face")
    ax.legend(fontsize=8.5, loc="lower left")
    save(fig, "step_size.png")
    obs = (d[120] / d[100]) ** (1 / 20)
    print(f"observed local rate {obs:.8f}, predicted {q_face:.8f}")


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panel(axes[0], original_problem(), 300, "Original problem, 4 assets")
    panel(axes[1], market_problem(), 3000, "26 US stocks, 2015-2019 returns")
    axes[0].legend(fontsize=8)
    save(fig, "convergence.png")
    step_size(original_problem())
