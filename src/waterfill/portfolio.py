"""Long-only portfolio problem on the simplex.

    minimize  f(x) = 1/2 <x, Q x> + 1/(2 eta) (<r, x> - r0)^2   over x in Delta

x_i is the fraction of the budget put in asset i, Q is a covariance matrix
(the risk), r the vector of expected returns and r0 a target return. The second
term is a soft constraint: small eta means "really hit the target".

f is a quadratic with constant Hessian H = Q + r r^T / eta, so everything the
solvers need (gradient, smoothness L, strong convexity mu) is explicit.
"""
from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252


@dataclass
class Portfolio:
    Q: np.ndarray
    r: np.ndarray
    r0: float
    eta: float = 1e-2
    names: tuple = ()

    def __post_init__(self):
        self.Q = np.asarray(self.Q, dtype=float)
        self.r = np.asarray(self.r, dtype=float)
        self.n = self.r.size
        self.H = self.Q + np.outer(self.r, self.r) / self.eta
        self.c = -(self.r0 / self.eta) * self.r
        ev = np.linalg.eigvalsh(self.H)
        self.L, self.mu = float(ev[-1]), float(ev[0])
        # smoothness constant for the l1 norm, used by mirror descent
        self.L_inf = float(np.abs(self.H).max())

    # objective -----------------------------------------------------------
    def f(self, x):
        x = np.asarray(x, dtype=float)
        return 0.5 * x @ self.Q @ x + 0.5 / self.eta * (self.r @ x - self.r0) ** 2

    def grad(self, x):
        x = np.asarray(x, dtype=float)
        return self.Q @ x + (self.r @ x - self.r0) / self.eta * self.r

    def risk(self, x):
        """Variance <x, Qx> (annualized if Q is)."""
        return float(x @ self.Q @ x)

    def ret(self, x):
        return float(self.r @ x)

    def curvature_on(self, mask=None):
        """Eigenvalues of H restricted to {d : sum d = 0, d_i = 0 outside mask}.

        Adding a multiple of (1, ..., 1) to a point does not change its
        projection onto the simplex, so projected gradient only "sees" H on the
        directions that keep sum x = 1 (mask = all assets), and near x* only on
        the face of x* (mask = support of x*). These eigenvalues, not mu and L,
        decide the step limit and the local rate (see report/notes.pdf).
        """
        idx = np.arange(self.n) if mask is None else np.flatnonzero(mask)
        m = idx.size
        if m < 2:
            return np.array([])
        B = np.eye(m)[:, :m - 1] - np.eye(m)[:, 1:m]   # basis of {sum d = 0}
        U, _ = np.linalg.qr(B)
        return np.linalg.eigvalsh(U.T @ self.H[np.ix_(idx, idx)] @ U)

    # exact solution --------------------------------------------------------
    def solve_exact(self, x_init=None, tol=1e-10):
        """Exact minimizer, by solving the KKT system on the right support.

        A strongly convex QP on the simplex has a unique solution x*. If S is its
        support, x*_S solves  H_SS x_S + c_S = lambda 1,  1^T x_S = 1, and every
        i outside S satisfies (H x* + c)_i >= lambda. We guess S from a
        long FISTA run, solve the linear system, then check every KKT condition.
        If a check fails we grow or shrink S and try again.
        """
        from .solvers import fista  # local import to avoid a cycle

        if x_init is None:
            x_init = fista(self, np.full(self.n, 1.0 / self.n), n_iter=20000).x
        S = x_init > 1e-9
        for _ in range(4 * self.n):
            idx = np.flatnonzero(S)
            m = idx.size
            K = np.zeros((m + 1, m + 1))
            K[:m, :m] = self.H[np.ix_(idx, idx)]
            K[:m, m] = -1.0
            K[m, :m] = 1.0
            rhs = np.concatenate([-self.c[idx], [1.0]])
            sol = np.linalg.solve(K, rhs)
            x = np.zeros(self.n)
            x[idx] = sol[:m]
            lam = sol[m]
            grad = self.H @ x + self.c
            neg = x < -tol
            viol = (~S) & (grad < lam - tol * max(1.0, abs(lam)))
            if not neg.any() and not viol.any():
                return np.maximum(x, 0.0)
            if neg.any():
                S[np.argmin(np.where(S, x, np.inf))] = False
            else:
                S[np.argmin(np.where(viol, grad, np.inf))] = True
        raise RuntimeError("active-set refinement did not settle")

    # constructors ----------------------------------------------------------
    @classmethod
    def from_prices(cls, prices, r0, eta=1e-2, kind="returns"):
        """Build the problem from a price table (rows = days, columns = assets).

        kind="returns": annualized covariance of daily returns and annualized
        mean daily return. This is the sensible choice.
        kind="prices": covariance of the raw prices (dollars squared) and the
        return over the whole period, as in the original course project.
        Kept to show what goes wrong.
        """
        P = np.asarray(prices, dtype=float)
        names = tuple(getattr(prices, "columns", ()))
        if kind == "returns":
            R = P[1:] / P[:-1] - 1.0
            Q = np.cov(R, rowvar=False) * TRADING_DAYS
            r = R.mean(axis=0) * TRADING_DAYS
        elif kind == "prices":
            Q = np.cov(P, rowvar=False)
            r = (P[-1] - P[0]) / P[0]
        else:
            raise ValueError(kind)
        return cls(Q, r, r0, eta, names)


# The data of the original course project (4 assets, year 2019): covariance of
# the closing prices of NFLX, MSFT, BA and AIR (AAR Corp.), and their 2019 returns.
ORIGINAL_NAMES = ("NFLX", "MSFT", "BA", "AIR")
ORIGINAL_Q = np.array([
    [1199.6242199, -225.74269344, 270.42617708, -112.31853678],
    [-225.74269344, 224.42514399, -157.75776414, 46.31290714],
    [270.42617708, -157.75776414, 600.37115079, -28.1665365],
    [-112.31853678, 46.31290714, -28.1665365, 21.77422792],
])
ORIGINAL_R = np.array([0.20888442, 0.55953316, 0.00602209, 0.2042723])


def original_problem(r0=None, eta=1e-2):
    """The 4-asset problem exactly as in the course project (r0 = 0.7 max r)."""
    r0 = 0.7 * ORIGINAL_R.max() if r0 is None else r0
    return Portfolio(ORIGINAL_Q, ORIGINAL_R, r0, eta, ORIGINAL_NAMES)
