import numpy as np
import pytest

from waterfill.projection import METHODS, check_projection, g, project_secant, project_sort

BRACKETED_OR_EXACT = ["bisection", "illinois", "newton", "sort", "pivot"]


def random_inputs(seed=0):
    rng = np.random.default_rng(seed)
    for n in [1, 2, 3, 10, 100, 1000, 10000]:
        for scale in [1e-3, 1e-2, 1.0, 100.0]:
            yield rng.standard_normal(n) * scale + rng.normal() * 10


@pytest.mark.parametrize("method", BRACKETED_OR_EXACT)
def test_matches_sorting_method(method):
    for y in random_inputs():
        p = METHODS[method](y).x
        q = project_sort(y).x
        assert np.abs(p - q).max() < 1e-8 * max(1, np.abs(y).max())
        assert check_projection(y, p, tol=1e-7)


@pytest.mark.parametrize("method", list(METHODS))
def test_small_example_from_the_course(method):
    # y = (0.1, 1.5, 2.1): the two largest are active, kappa = (1.5 + 2.1 - 1) / 2 = 1.3
    res = METHODS[method](np.array([0.1, 1.5, 2.1]))
    assert res.converged
    assert res.kappa == pytest.approx(1.3, abs=1e-9)
    assert res.x == pytest.approx([0.0, 0.2, 0.8], abs=1e-9)


@pytest.mark.parametrize("method", BRACKETED_OR_EXACT)
def test_edge_cases(method):
    cases = [np.array([5.0]), np.zeros(7), np.ones(4), np.array([1.0, 0, 0]),
             np.array([3.0, 3.0, 3.0, -1.0]), np.array([1e8, -1e8, 0.0]),
             np.full(1000, 0.25)]
    for y in cases:
        p = METHODS[method](y).x
        assert check_projection(y, p, tol=1e-7), (method, y)


def test_points_already_in_the_simplex_are_fixed():
    rng = np.random.default_rng(3)
    x = rng.dirichlet(np.ones(50))
    for m in BRACKETED_OR_EXACT:
        assert np.allclose(METHODS[m](x).x, x, atol=1e-10)


def test_water_level_is_a_root_of_g():
    rng = np.random.default_rng(4)
    y = rng.standard_normal(300)
    res = METHODS["newton"](y)
    assert abs(g(y, res.kappa)) < 1e-12


def test_newton_terminates_in_few_steps():
    rng = np.random.default_rng(5)
    for n in [10, 1000, 100000]:
        res = METHODS["newton"](rng.standard_normal(n))
        assert res.converged and res.iterations <= 30


def test_secant_failure_is_reported():
    # tightly clustered values in high dimension: the plain secant method stalls
    y = np.random.default_rng(0).standard_normal(10000) * 0.01
    res = project_secant(y)
    assert not res.converged
    assert abs(res.x.sum() - 1) > 1e-3


def test_against_cvxpy():
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(6)
    for n in [3, 20, 200]:
        y = rng.standard_normal(n)
        x = cp.Variable(n)
        cp.Problem(cp.Minimize(cp.sum_squares(x - y)), [x >= 0, cp.sum(x) == 1]).solve()
        assert np.abs(METHODS["newton"](y).x - x.value).max() < 1e-5
