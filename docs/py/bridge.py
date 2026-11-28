"""Glue between the web page and the waterfill package (runs in Pyodide).

Every number shown on the page comes from these functions, which only call
the package code copied in docs/py/waterfill/.
"""
import json
import time

import numpy as np

from waterfill import (METHODS, Portfolio, away_frank_wolfe, fista, frank_wolfe,
                       mirror_descent, projected_gradient)

with open("demo_problem.json") as fh:
    DATA = json.load(fh)
Q, R = np.array(DATA["Q"]), np.array(DATA["r"])


def project_point(y, method):
    y = np.array(y, dtype=float)
    res = METHODS[method](y)
    return json.dumps({"x": res.x.tolist(), "kappa": res.kappa, "iterations": res.iterations,
                       "converged": bool(res.converged)})


def stress(method, n, spread, seed):
    y = np.random.default_rng(int(seed)).standard_normal(int(n)) * float(spread)
    t0 = time.perf_counter()
    res = METHODS[method](y)
    ms = (time.perf_counter() - t0) * 1e3
    exact = METHODS["sort"](y).x
    return json.dumps({"sum": float(res.x.sum()), "err": float(np.abs(res.x - exact).max()),
                       "iterations": res.iterations, "converged": bool(res.converged), "ms": ms,
                       "active": int((exact > 0).sum())})


SOLVERS = {
    "pg": lambda p, x0, K, tau: projected_gradient(p, x0, K, step=tau),
    "fista": lambda p, x0, K, tau: fista(p, x0, K, step=tau),
    "fw": lambda p, x0, K, tau: frank_wolfe(p, x0, K),
    "afw": lambda p, x0, K, tau: away_frank_wolfe(p, x0, K),
    "md": lambda p, x0, K, tau: mirror_descent(p, x0, K),
}


def descent(r0, eta, step_factor, x0, n_iter, which, grid):
    """Trajectories of the chosen solvers, plus f on a grid of the plane."""
    prob = Portfolio(Q, R, float(r0), float(eta))
    # a short FISTA run is enough to guess the support; solve_exact then fixes it exactly
    xs = prob.solve_exact(x_init=fista(prob, n_iter=300).x)
    fstar = prob.f(xs)
    lam = prob.curvature_on()
    tau = float(step_factor) / lam[-1]
    x0 = np.array(x0, dtype=float)
    out = {"xstar": xs.tolist(), "fstar": fstar, "tau": tau, "tau_limit": 2 / lam[-1], "runs": {}}
    for key in which:
        tr = SOLVERS[key](prob, x0, int(n_iter), tau)
        gaps = np.array(tr.fvals) - fstar
        hit = np.flatnonzero(gaps <= 1e-6 * max(1.0, abs(fstar)))
        out["runs"][key] = {"xs": np.array(tr.xs).round(6).tolist(),
                            "final_gap": float(gaps[-1]) if np.isfinite(gaps[-1]) else None,
                            "hit": int(hit[0]) if hit.size else None}
    G = np.array(grid, dtype=float)
    vals = 0.5 * np.einsum("ki,ij,kj->k", G, Q, G) + 0.5 / prob.eta * (G @ R - prob.r0) ** 2
    out["grid"] = np.log10(np.maximum(vals - fstar, 1e-6)).round(3).tolist()
    return json.dumps(out)
