"""Euclidean projection onto the probability simplex.

The simplex is  Delta = {x in R^n : x_i >= 0, sum_i x_i = 1}.

Every algorithm here relies on the same fact (proved in report/notes.pdf):
the projection of y is

    p_i = max(y_i - kappa, 0),

where the "water level" kappa is the unique root of the piecewise linear,
non-increasing function

    g(kappa) = sum_i max(y_i - kappa, 0) - 1.

Picture the y_i as columns of different heights and lower a horizontal line
until exactly one unit of "water" sits above it: that line is kappa.

The algorithms differ only in how they find kappa. Each one returns a
``ProjectionResult`` with the point, the level, the number of iterations and a
``converged`` flag, so that experiments can see failures instead of hiding them.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ProjectionResult:
    x: np.ndarray
    kappa: float
    iterations: int
    converged: bool
    history: list = field(default_factory=list)  # kappa_k, only if requested


def g(y, kappa):
    """Water excess above level kappa: sum_i max(y_i - kappa, 0) - 1."""
    return float(np.maximum(y - kappa, 0.0).sum() - 1.0)


def _finish(y, kappa, iterations, converged, history):
    return ProjectionResult(np.maximum(y - kappa, 0.0), float(kappa), iterations, converged, history)


# --------------------------------------------------------------------------
# Root finding on g
# --------------------------------------------------------------------------

def project_secant(y, tol=1e-10, max_iter=100, record=False):
    """Secant method started at kappa_0 = max(y), kappa_1 = max(y) - 1.

    This is the method of the original course project. g(kappa_0) = -1 and
    g(kappa_1) >= 0, so the root is bracketed, but the secant iteration does not
    keep the bracket. When many coordinates are close to each other the slope of
    g changes by orders of magnitude across [kappa_1, kappa_0] and the iteration
    crawls along the flat side: it can hit ``max_iter`` far from the root.
    """
    y = np.asarray(y, dtype=float)
    k0, k1 = y.max(), y.max() - 1.0
    g0, g1 = g(y, k0), g(y, k1)
    hist = [k0, k1] if record else []
    for it in range(1, max_iter + 1):
        if abs(g1) <= tol:
            return _finish(y, k1, it - 1, True, hist)
        if g1 == g0:
            return _finish(y, k1, it - 1, False, hist)
        k0, k1 = k1, k1 - g1 * (k1 - k0) / (g1 - g0)
        g0, g1 = g1, g(y, k1)
        if record:
            hist.append(k1)
    return _finish(y, k1, max_iter, abs(g1) <= tol, hist)


def project_bisection(y, tol=1e-10, max_iter=200, record=False):
    """Bisection on the bracket [max(y) - 1, max(y)]. Slow but never fails."""
    y = np.asarray(y, dtype=float)
    lo, hi = y.max() - 1.0, y.max()  # g(lo) >= 0 > g(hi)
    hist = []
    mid = 0.5 * (lo + hi)
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        gm = g(y, mid)
        if record:
            hist.append(mid)
        if abs(gm) <= tol:
            return _finish(y, mid, it, True, hist)
        if gm > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 4 * np.finfo(float).eps * max(1.0, abs(mid)):
            break  # bracket collapsed to machine precision
    return _finish(y, mid, it, abs(g(y, mid)) <= tol, hist)


def project_illinois(y, tol=1e-10, max_iter=200, record=False):
    """Regula falsi with the Illinois modification.

    Like the secant method it uses chords, but it always keeps a bracket
    [lo, hi] with g(lo) >= 0 > g(hi). When the same end point is kept twice in
    a row its g value is halved, which prevents the one-sided stagnation that
    breaks the plain secant method.
    """
    y = np.asarray(y, dtype=float)
    lo, hi = y.max() - 1.0, y.max()
    glo, ghi = g(y, lo), g(y, hi)
    side = 0
    hist = []
    k = lo
    for it in range(1, max_iter + 1):
        k = hi - ghi * (hi - lo) / (ghi - glo)
        gk = g(y, k)
        if record:
            hist.append(k)
        if abs(gk) <= tol:
            return _finish(y, k, it, True, hist)
        if gk > 0:
            lo, glo = k, gk
            if side == -1:
                ghi *= 0.5
            side = -1
        else:
            hi, ghi = k, gk
            if side == +1:
                glo *= 0.5
            side = +1
        if hi - lo <= 4 * np.finfo(float).eps * max(1.0, abs(k)):
            break
    return _finish(y, k, it, abs(g(y, k)) <= tol, hist)


def project_newton(y, max_iter=None, record=False):
    """Newton's method with a one-sided slope (in the spirit of Michelot, 1986).

    g is not differentiable, so the usual Newton theory does not apply. But g
    is convex and piecewise linear: started on the left of the root, a Newton
    step with the slope of g just to the right of kappa, -|{i : y_i > kappa}|
    (a subgradient), never overshoots, and the
    iteration stops as soon as the active set no longer changes. The update is
    simply kappa <- (sum of active y_i - 1) / (number of active y_i).
    It terminates exactly after at most n steps, usually far fewer.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    max_iter = n + 1 if max_iter is None else max_iter
    k = y.max() - 1.0
    hist = [k] if record else []
    n_active = -1
    for it in range(1, max_iter + 1):
        active = y > k
        m = int(active.sum())
        k_new = (y[active].sum() - 1.0) / m
        if record:
            hist.append(k_new)
        if m == n_active or k_new <= k:
            return _finish(y, k_new, it, True, hist)
        k, n_active = k_new, m
    return _finish(y, k, max_iter, False, hist)


# --------------------------------------------------------------------------
# Direct methods
# --------------------------------------------------------------------------

def project_sort(y):
    """Sorting method (Held, Wolfe and Crowder 1974; Duchi et al. 2008).

    Sort y in decreasing order u_1 >= ... >= u_n. The number of active
    coordinates is the largest rho with u_rho > (u_1 + ... + u_rho - 1) / rho,
    and kappa is that average. O(n log n), exact.
    """
    y = np.asarray(y, dtype=float)
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, y.size + 1)
    rho = np.nonzero(u - css / idx > 0)[0][-1]
    return _finish(y, css[rho] / (rho + 1), 1, True, [])


def project_pivot(y, rng=None):
    """Randomized pivot method, expected O(n) (Duchi et al. 2008, Kiwiel 2008).

    Like quickselect: pick a random candidate level among the remaining values,
    check on which side of the root it lies using partial sums, and discard
    half of the candidates. Vectorized with numpy masks.
    """
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    cand = y
    s_above, n_above = 0.0, 0  # sum and count of values known to be active
    it = 0
    while cand.size > 0:
        it += 1
        pivot = cand[rng.integers(cand.size)]
        big = cand[cand >= pivot]
        s, m = s_above + big.sum(), n_above + big.size
        # level obtained if exactly the values >= pivot were active
        if s - m * pivot < 1.0:
            # pivot is above the root: all of `big` is active
            s_above, n_above = s, m
            cand = cand[cand < pivot]
        else:
            cand = big[big > pivot]
    kappa = (s_above - 1.0) / n_above
    return _finish(y, kappa, it, True, [])


METHODS = {
    "secant": project_secant,
    "bisection": project_bisection,
    "illinois": project_illinois,
    "newton": project_newton,
    "sort": project_sort,
    "pivot": project_pivot,
}


def project(y, method="newton"):
    """Projection of y onto the simplex (the point only)."""
    return METHODS[method](y).x


def check_projection(y, p, tol=1e-8):
    """Variational characterization: p in Delta and <p - y, e_i - p> >= 0 for all i.

    The n inequalities with the vertices e_i are enough (see the notes): any
    x in Delta is a convex combination of the e_i.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    in_simplex = p.min() >= -tol and abs(p.sum() - 1.0) <= tol
    d = p - y
    ineq = d - d @ p  # <p - y, e_i - p> for every i
    return bool(in_simplex and ineq.min() >= -tol * max(1.0, np.abs(y).max()))
