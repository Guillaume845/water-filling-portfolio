"""Quadratic penalty: how close does x_eps get to x*, and at what price?

    python experiments/penalty.py

Writes figures/penalty.png.
"""
import numpy as np

from common import plt, save
from waterfill import penalty_armijo
from waterfill.portfolio import original_problem
from waterfill.solvers import Penalized

EPS = np.logspace(-1, -6, 11)


def solve_penalized(prob, eps):
    """Exact minimizer of f_eps by Newton's method (f_eps is piecewise quadratic).

    On each region with a fixed set of negative coordinates f_eps is quadratic,
    so a Newton step lands on the region minimizer; we iterate until the set
    of negative coordinates stops changing. Used as ground truth for Armijo.
    """
    pen = Penalized(prob, eps)
    x = prob.solve_exact()
    for _ in range(50):
        neg = x < 0
        Hess = prob.H + (2 / eps) * (np.ones((prob.n, prob.n)) + np.diag(neg.astype(float)))
        x_new = x - np.linalg.solve(Hess, pen.grad(x))
        if np.array_equal(x_new < 0, neg) and np.allclose(x_new, x, atol=1e-15, rtol=0):
            return x_new
        x = x_new
    return x


if __name__ == "__main__":
    prob = original_problem()
    xs = prob.solve_exact()
    rows = []
    for eps in EPS:
        x_eps = solve_penalized(prob, eps)
        tr = penalty_armijo(prob, eps, tol=1e-5, max_iter=20000)
        viol = abs(x_eps.sum() - 1) + np.maximum(-x_eps, 0).sum()
        cond = np.linalg.cond(prob.H + (2 / eps) * np.ones((prob.n, prob.n)))
        rows.append((eps, np.linalg.norm(x_eps - xs), viol, len(tr.fvals) - 1,
                     tr.extra["converged"], np.linalg.norm(tr.x - x_eps), cond))
    rows = np.array(rows, dtype=float)
    print("eps | ||x_eps - x*|| | violation | Armijo its (|grad|<=1e-5) | converged | ||x_armijo - x_eps|| | cond")
    for r in rows:
        print(f"{r[0]:.1e} | {r[1]:.2e} | {r[2]:.2e} | {int(r[3])} | {bool(r[4])} | {r[5]:.1e} | {r[6]:.2e}")
    slope = np.polyfit(np.log10(rows[:, 0]), np.log10(rows[:, 1]), 1)[0]
    print(f"slope of log ||x_eps - x*|| vs log eps: {slope:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    ax.loglog(rows[:, 0], rows[:, 1], "o-", color="#1f77b4", label=r"$\|x_\varepsilon - x^*\|$")
    ax.loglog(rows[:, 0], rows[:, 2], "s-", color="#ff7f0e", ms=4, label="constraint violation")
    ax.loglog(rows[:, 0], rows[0, 1] * rows[:, 0] / rows[0, 0], ":", color="0.4", label=r"slope 1")
    ax.invert_xaxis()
    ax.set_xlabel(r"penalty parameter $\varepsilon$")
    ax.set_title(r"The penalized solution approaches $x^*$ like $O(\varepsilon)$")
    ax.legend()
    ax = axes[1]
    ok = rows[:, 4] == 1
    ax.loglog(rows[ok, 0], rows[ok, 3], "o-", color="#d62728", label="Armijo iterations")
    if (~ok).any():
        ax.loglog(rows[~ok, 0], rows[~ok, 3], "x", color="#d62728", ms=8, label="hit the 20 000 cap")
    ax2 = ax.twinx()
    ax2.loglog(rows[:, 0], rows[:, 6], "--", color="0.45", label="condition number")
    ax2.set_ylabel(r"cond($\nabla^2 f_\varepsilon$)", color="0.4")
    ax2.grid(False)
    ax.invert_xaxis()
    ax.set_xlabel(r"penalty parameter $\varepsilon$")
    ax.set_ylabel("gradient steps to reach |grad| <= 1e-5")
    ax.set_title("...but the problem gets stiffer")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    save(fig, "penalty.png")
