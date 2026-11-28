import numpy as np
import pytest

from waterfill import Portfolio, away_frank_wolfe, fista, frank_wolfe, mirror_descent, penalty_armijo, projected_gradient
from waterfill.portfolio import original_problem


def numeric_grad(f, x, h=1e-6):
    e = np.eye(x.size)
    return np.array([(f(x + h * e[i]) - f(x - h * e[i])) / (2 * h) for i in range(x.size)])


def random_problem(n=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return Portfolio(A @ A.T / n + 0.1 * np.eye(n), rng.uniform(0, 0.3, n), 0.2, 1e-2)


@pytest.mark.parametrize("prob", [original_problem(), random_problem()])
def test_gradient(prob):
    x = np.random.default_rng(1).random(prob.n)
    assert np.allclose(prob.grad(x), numeric_grad(prob.f, x), rtol=1e-6, atol=1e-5)


def kkt_residual(prob, x):
    gr = prob.grad(x)
    lam = gr[x > 1e-9].mean()
    return max(np.abs(gr[x > 1e-9] - lam).max(), max(0.0, lam - gr.min()))


@pytest.mark.parametrize("prob", [original_problem(), random_problem(), random_problem(30, 2)])
def test_exact_solution_satisfies_kkt(prob):
    x = prob.solve_exact()
    assert x.min() >= 0 and abs(x.sum() - 1) < 1e-12
    assert kkt_residual(prob, x) < 1e-8 * max(1, prob.L)


def test_original_optimum():
    # values found in the original project (projected gradient, tau = 1e-3, 99 iterations)
    x = original_problem().solve_exact()
    assert x == pytest.approx([0.0895, 0.0, 0.0110, 0.8995], abs=1e-4)
    assert original_problem().f(x) == pytest.approx(6.384286, abs=1e-6)


def test_against_cvxpy():
    cp = pytest.importorskip("cvxpy")
    prob = random_problem(12, 3)
    x = cp.Variable(prob.n)
    obj = 0.5 * cp.quad_form(x, prob.Q) + 0.5 / prob.eta * cp.square(prob.r @ x - prob.r0)
    cp.Problem(cp.Minimize(obj), [x >= 0, cp.sum(x) == 1]).solve()
    assert np.abs(prob.solve_exact() - x.value).max() < 1e-5


@pytest.mark.parametrize("solver,kw,tol", [
    (projected_gradient, {}, 1e-9),
    (fista, {}, 1e-9),
    (fista, {"strongly_convex": True}, 1e-9),
    (frank_wolfe, {}, 2e-3),
    (away_frank_wolfe, {}, 1e-9),
    (mirror_descent, {}, 1e-4),
])
def test_solvers_reach_the_optimum(solver, kw, tol):
    prob = original_problem()
    fstar = prob.f(prob.solve_exact())
    tr = solver(prob, n_iter=3000, **kw)
    assert abs(tr.x.sum() - 1) < 1e-9 and tr.x.min() >= -1e-12
    assert tr.fvals[-1] - fstar < tol * max(1.0, fstar)


def test_projected_gradient_is_monotone_and_meets_the_rate():
    prob = original_problem()
    xs = prob.solve_exact()
    tr = projected_gradient(prob, n_iter=300)
    assert np.all(np.diff(tr.fvals) <= 1e-12)
    rate = 1 - prob.mu / prob.L
    d0 = np.linalg.norm(tr.xs[0] - xs)
    for k, x in enumerate(tr.xs):
        assert np.linalg.norm(x - xs) <= rate ** k * d0 + 1e-12


def test_frank_wolfe_gap_bounds_the_error():
    prob = original_problem()
    fstar = prob.f(prob.solve_exact())
    tr = frank_wolfe(prob, n_iter=200)
    for fk, gap in zip(tr.fvals[:-1], tr.extra["gap"]):
        assert fk - fstar <= gap + 1e-10


def test_penalty_approaches_the_simplex():
    prob = original_problem()
    viol = []
    for eps in [1e-1, 1e-2, 1e-3]:
        x = penalty_armijo(prob, eps, tol=1e-5, max_iter=5000).x
        viol.append(abs(x.sum() - 1) + np.maximum(-x, 0).sum())
    assert viol[0] > viol[1] > viol[2]


def test_away_steps_fix_the_zigzag():
    prob = original_problem()
    fstar = prob.f(prob.solve_exact())
    plain = frank_wolfe(prob, n_iter=500).fvals[-1] - fstar
    away = away_frank_wolfe(prob, n_iter=500).fvals[-1] - fstar
    assert away < 1e-9 < plain
