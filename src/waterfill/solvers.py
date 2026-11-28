"""First-order methods for  min f(x)  over the probability simplex.

All solvers take a problem object exposing ``f``, ``grad``, ``n``, ``L``
(and ``H`` for the exact Frank-Wolfe line search, ``L_inf`` for mirror
descent), a starting point and a number of iterations. They return a
``SolverTrace`` that keeps every iterate, which the experiments and the
animation use directly.

    projected_gradient   x+ = P(x - tau grad f(x))
    fista                the same step taken from an extrapolated point
    frank_wolfe          move towards the best vertex, never project
    away_frank_wolfe     the same, plus steps away from the worst vertex in use
    mirror_descent       multiplicative (entropic) update, never project
    penalty_armijo       drop the constraint, penalize it, gradient + Armijo
"""
from dataclasses import dataclass, field

import numpy as np

from .projection import METHODS


@dataclass
class SolverTrace:
    x: np.ndarray                                  # final iterate
    xs: list = field(default_factory=list)         # x_0, x_1, ..., x_K
    fvals: list = field(default_factory=list)      # f(x_k)
    extra: dict = field(default_factory=dict)      # solver specific (steps, gaps...)

    def asarray(self):
        return np.array(self.xs)


def _start(x0, n):
    return np.full(n, 1.0 / n) if x0 is None else np.asarray(x0, dtype=float).copy()


def projected_gradient(prob, x0=None, n_iter=100, step=None, projection="newton"):
    """Projected gradient with a fixed step (default 1/L).

    For a mu-strongly convex quadratic with step 1/L,
        ||x_k - x*|| <= (1 - mu/L)^k ||x_0 - x*||
    (proof in report/notes.pdf). Any step in (0, 2/L) converges.
    ``extra["y"]`` keeps the unprojected points x_k - tau grad f(x_k).
    """
    proj = METHODS[projection]
    tau = 1.0 / prob.L if step is None else step
    x = _start(x0, prob.n)
    tr = SolverTrace(x, [x.copy()], [prob.f(x)], {"y": [], "step": tau})
    for _ in range(n_iter):
        y = x - tau * prob.grad(x)
        x = proj(y).x
        tr.extra["y"].append(y)
        tr.xs.append(x.copy())
        tr.fvals.append(prob.f(x))
    tr.x = x
    return tr


def fista(prob, x0=None, n_iter=100, step=None, strongly_convex=False, projection="newton"):
    """Accelerated projected gradient (Beck and Teboulle 2009).

    With ``strongly_convex=True`` the momentum is the constant
    (sqrt(L) - sqrt(mu)) / (sqrt(L) + sqrt(mu)), which gives the faster
    linear rate (1 - sqrt(mu/L))^k.
    """
    proj = METHODS[projection]
    tau = 1.0 / prob.L if step is None else step
    x = _start(x0, prob.n)
    z, t = x.copy(), 1.0
    q = np.sqrt(prob.mu / prob.L)
    beta_sc = (1 - q) / (1 + q)
    tr = SolverTrace(x, [x.copy()], [prob.f(x)])
    for _ in range(n_iter):
        x_new = proj(z - tau * prob.grad(z)).x
        if strongly_convex:
            beta = beta_sc
        else:
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            beta, t = (t - 1) / t_new, t_new
        z = x_new + beta * (x_new - x)
        x = x_new
        tr.xs.append(x.copy())
        tr.fvals.append(prob.f(x))
    tr.x = x
    return tr


def frank_wolfe(prob, x0=None, n_iter=100, step="linesearch"):
    """Frank-Wolfe (conditional gradient).

    On the simplex the linear subproblem min_s <grad f(x), s> is solved by a
    vertex e_j with j = argmin_j grad_j, so there is no projection at all.
    The Frank-Wolfe gap <grad f(x), x - s> is an upper bound on f(x) - f*,
    which gives a free stopping certificate (``extra["gap"]``).
    step="linesearch" uses the exact step for a quadratic, otherwise 2/(k+2).
    """
    x = _start(x0, prob.n)
    tr = SolverTrace(x, [x.copy()], [prob.f(x)], {"gap": [], "vertex": []})
    for k in range(n_iter):
        gr = prob.grad(x)
        j = int(np.argmin(gr))
        d = -x.copy()
        d[j] += 1.0                         # d = e_j - x
        gap = -gr @ d
        if step == "linesearch":
            curv = d @ prob.H @ d
            gamma = 1.0 if curv <= 0 else float(np.clip(gap / curv, 0.0, 1.0))
        else:
            gamma = 2.0 / (k + 2.0)
        x = x + gamma * d
        tr.extra["gap"].append(gap)
        tr.extra["vertex"].append(j)
        tr.xs.append(x.copy())
        tr.fvals.append(prob.f(x))
    tr.x = x
    return tr


def away_frank_wolfe(prob, x0=None, n_iter=100):
    """Frank-Wolfe with away steps (Wolfe 1970; Lacoste-Julien and Jaggi 2015).

    Plain Frank-Wolfe can only shrink a coordinate by mixing in other vertices,
    so when the optimum sits on a face of the simplex it zigzags and converges
    like O(1/k). The away step moves *away* from the worst vertex currently in
    use, x + gamma (x - e_a), which can set a coordinate exactly to zero
    ("drop step"). For a strongly convex objective the rate becomes linear.
    """
    x = _start(x0, prob.n)
    tr = SolverTrace(x, [x.copy()], [prob.f(x)], {"gap": [], "kind": []})
    for _ in range(n_iter):
        gr = prob.grad(x)
        s = int(np.argmin(gr))
        support = np.flatnonzero(x > 0)
        a = int(support[np.argmax(gr[support])])
        d_fw = -x.copy()
        d_fw[s] += 1.0
        d_aw = x.copy()
        d_aw[a] -= 1.0
        gap_fw, gap_aw = -gr @ d_fw, -gr @ d_aw
        tr.extra["gap"].append(gap_fw)
        if gap_fw >= gap_aw:
            d, gmax, kind = d_fw, 1.0, "fw"
        else:
            d, gmax, kind = d_aw, x[a] / (1.0 - x[a]) if x[a] < 1 else np.inf, "away"
        curv = d @ prob.H @ d
        gamma = gmax if curv <= 0 else float(np.clip((-gr @ d) / curv, 0.0, gmax))
        x = x + gamma * d
        if kind == "away" and gamma == gmax:
            x[a] = 0.0                       # drop step: leave the face exactly
            kind = "drop"
        x = np.maximum(x, 0.0)
        x /= x.sum()
        tr.extra["kind"].append(kind)
        tr.xs.append(x.copy())
        tr.fvals.append(prob.f(x))
    tr.x = x
    return tr


def mirror_descent(prob, x0=None, n_iter=100, step=None):
    """Mirror descent with the entropy (exponentiated gradient).

        x+_i proportional to x_i exp(-t grad_i f(x))

    The iterates stay strictly inside the simplex, so the method can never
    land exactly on a face: coordinates that should be zero only decay
    geometrically. Default step 1/L_inf, where L_inf is the smoothness
    constant of f for the l1 norm (largest |H_ij|).
    """
    t = 1.0 / prob.L_inf if step is None else step
    x = _start(x0, prob.n)
    tr = SolverTrace(x, [x.copy()], [prob.f(x)], {"step": t})
    logx = np.log(np.maximum(x, 1e-300))
    for _ in range(n_iter):
        logx = logx - t * prob.grad(x)
        logx -= logx.max()
        w = np.exp(logx)
        x = w / w.sum()
        logx = np.log(np.maximum(x, 1e-300))
        tr.xs.append(x.copy())
        tr.fvals.append(prob.f(x))
    tr.x = x
    return tr


# ---------------------------------------------------------------------------
# Penalty method
# ---------------------------------------------------------------------------

class Penalized:
    """f_eps(x) = f(x) + (1/eps) (sum_i max(-x_i, 0)^2 + (sum_i x_i - 1)^2).

    The simplex is {c_i(x) <= 0, i = 1..n+2} with c_i = -x_i, c_{n+1} = sum x - 1,
    c_{n+2} = 1 - sum x; the two last ones combine into (sum x - 1)^2.
    """

    def __init__(self, prob, eps):
        self.prob, self.eps, self.n = prob, eps, prob.n

    def f(self, x):
        neg = np.maximum(-x, 0.0)
        return self.prob.f(x) + (neg @ neg + (x.sum() - 1.0) ** 2) / self.eps

    def grad(self, x):
        neg = np.maximum(-x, 0.0)
        return self.prob.grad(x) + (2.0 / self.eps) * (-neg + (x.sum() - 1.0))


def penalty_armijo(prob, eps, x0=None, tol=1e-6, max_iter=200000):
    """Unconstrained gradient descent with Armijo backtracking on f_eps.

    Same scheme as in the original project: start each line search at t = 1,
    halve until f(x + t d) <= f(x) + 0.3 t <grad, d>, stop when |grad| <= tol.
    """
    pen = Penalized(prob, eps)
    x = np.zeros(prob.n) if x0 is None else np.asarray(x0, dtype=float).copy()
    tr = SolverTrace(x, [x.copy()], [pen.f(x)], {"gradnorm": [], "converged": False})
    for _ in range(max_iter):
        d = -pen.grad(x)
        gn = float(np.linalg.norm(d))
        tr.extra["gradnorm"].append(gn)
        if gn <= tol:
            tr.extra["converged"] = True
            break
        fx, t, m = pen.f(x), 1.0, -(d @ d)
        while pen.f(x + t * d) > fx + 0.3 * t * m:
            t *= 0.5
        x = x + t * d
        tr.xs.append(x.copy())
        tr.fvals.append(pen.f(x))
    tr.x = x
    return tr
