"""Builds notebooks/walkthrough.ipynb from the cells below, then executes it.

    python notebooks/build_walkthrough.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md(r"""# Water filling on the simplex: a walkthrough

This notebook goes through the repository in order: the projection formula, why the secant method breaks, the
portfolio problem, the solvers, and the units mistake. It only calls the package in `src/waterfill`, so every number
here can be traced back to the code. Proofs are in `report/notes.pdf`."""),
code("""import numpy as np
import matplotlib.pyplot as plt
from waterfill import METHODS, check_projection, Portfolio, projected_gradient, frank_wolfe, away_frank_wolfe, fista
from waterfill.projection import g, project_secant, project_newton, project_sort
from waterfill.portfolio import original_problem
from waterfill.data import load_prices
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)"""),
md(r"""## 1. The water level

The projection of $y$ onto $\Delta$ is $p_i = \max(y_i - \kappa, 0)$, where $\kappa$ solves
$g(\kappa) = \sum_i \max(y_i-\kappa, 0) - 1 = 0$. The small example of the course: $y = (0.1, 1.5, 2.1)$ gives
$\kappa = 1.3$ (the two largest coordinates are active and $(1.5 + 2.1 - 1)/2 = 1.3$)."""),
code("""y = np.array([0.1, 1.5, 2.1])
for name, method in METHODS.items():
    res = method(y)
    print(f"{name:10s} kappa = {res.kappa:.10f}  p = {res.x}  iterations = {res.iterations}")"""),
md(r"""A projection is certified by $n$ inequalities only: $p\in\Delta$ and $\langle p - y, e_i - p\rangle \ge 0$ for
every vertex $e_i$ (Proposition 3 of the notes)."""),
code("""y = rng.standard_normal(6)
p = project_newton(y).x
print("p =", p, " sum =", p.sum())
print("<p - y, e_i - p> =", (p - y) - (p - y) @ p)
print("certified:", check_projection(y, p))"""),
md(r"""## 2. The secant method can fail without saying so

With many close values, the slope of $g$ goes from $-n$ to $-1$ across the starting bracket, and the secant
iterates crawl along the flat side."""),
code("""y = rng.standard_normal(10_000) * 0.01
for name in ["secant", "illinois", "newton", "sort"]:
    res = METHODS[name](y)
    err = np.abs(res.x - project_sort(y).x).max()
    print(f"{name:9s} sum(x) = {res.x.sum():.6f}   error = {err:.1e}   iterations = {res.iterations:3d}   converged flag = {res.converged}")"""),
code("""ks = np.linspace(y.max() - 1, y.max() + 0.02, 2000)
hist = project_secant(y, record=True).history
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(ks, [g(y, k) for k in ks], "k", lw=1)
ax.plot(hist, [g(y, k) for k in hist], "o", ms=3, color="#d62728", label="secant iterates")
ax.set_yscale("symlog", linthresh=1); ax.set_xlabel("kappa"); ax.set_ylabel("g(kappa)"); ax.legend();"""),
md(r"""## 3. The original portfolio problem

Four stocks (NFLX, MSFT, BA, AIR), year 2019, $\eta = 10^{-2}$, $r_0 = 0.7 \max_i r_i$, exactly as in the course project.
`solve_exact` solves the KKT system on the right support, so we have a reference to compare with."""),
code("""prob = original_problem()
xs = prob.solve_exact()
print("x* =", xs, " f* =", prob.f(xs))
print("mu =", prob.mu, " L =", prob.L)
print("H on the plane sum x = 1:", prob.curvature_on())
print("H on the face of x*     :", prob.curvature_on(xs > 0))"""),
code("""tr = projected_gradient(prob, x0=np.zeros(4), n_iter=99, step=1e-3)   # the course setting
print("after 99 iterations:", tr.x, "  distance to x*:", np.linalg.norm(tr.x - xs))"""),
md(r"""Any step below $2/\lambda_+$ works, where $\lambda_+$ is the largest eigenvalue of $H$ on the plane
$\sum_i x_i = 1$ (Theorem 5 of the notes), not only steps below $2/L$."""),
code("""fstar = prob.f(xs)
for c in [1.0, 1.9, 2.5, 2.7]:
    tr = projected_gradient(prob, n_iter=500, step=c / prob.L)
    print(f"step = {c}/L: f - f* after 500 iterations = {tr.fvals[-1] - fstar:.2e}")"""),
md(r"""## 4. Five solvers"""),
code("""runs = {
    "projected gradient": projected_gradient(prob, n_iter=200),
    "FISTA": fista(prob, n_iter=200),
    "Frank-Wolfe": frank_wolfe(prob, n_iter=200),
    "away-step Frank-Wolfe": away_frank_wolfe(prob, n_iter=200),
}
fig, ax = plt.subplots(figsize=(7, 3.8))
for name, tr in runs.items():
    ax.semilogy(np.maximum(np.array(tr.fvals) - fstar, 1e-16), label=name)
ax.set_xlabel("iteration"); ax.set_ylabel("f - f*"); ax.legend();"""),
md(r"""Plain Frank-Wolfe zigzags because MSFT has weight zero at the optimum: it can only shrink that weight by mixing
in other vertices. The away steps fix it."""),
md(r"""## 5. Prices or returns?

In the course data $Q$ is the covariance of *prices*. The optimizer then hardly reacts to the target return."""),
code("""prices = load_prices("2019-01-01", "2019-12-31", ["NFLX", "MSFT", "BA", "AIR"])
ret = Portfolio.from_prices(prices, r0=0.0, kind="returns")
print("price std ($):          ", np.sqrt(np.diag(prob.Q)))
print("return volatility (/yr):", np.sqrt(np.diag(ret.Q)))
for r0 in [0.1, 0.3, 0.5]:
    xp = original_problem(r0=r0).solve_exact()
    xr = Portfolio(ret.Q, ret.r, r0, 1e-2).solve_exact()
    print(f"r0 = {r0}: prices -> x = {xp}, return {prob.r @ xp:.3f} | returns -> x = {xr}, return {ret.r @ xr:.3f}")"""),
md(r"""The rest (26 stocks, efficient frontier, 2020) is in `experiments/frontier.py`."""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
nbf.write(nb, HERE / "walkthrough.ipynb")
print("wrote", HERE / "walkthrough.ipynb")
