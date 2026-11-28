"""The finance part: prices versus returns, the efficient frontier, and 2020.

    python experiments/frontier.py

Writes figures/units_bug.png, figures/frontier.png, figures/out_of_sample_2020.png.
"""
import numpy as np

from common import plt, save
from waterfill import Portfolio
from waterfill.data import load_prices
from waterfill.portfolio import ORIGINAL_NAMES, original_problem

ASSET_COLORS = {"NFLX": "#d62728", "MSFT": "#1f77b4", "BA": "#7f7f7f", "AIR": "#2ca02c"}


def sweep(make, r0s):
    xs, x = [], None
    for r0 in r0s:
        prob = make(r0)
        x = prob.solve_exact(x_init=x)
        xs.append(x)
    return np.array(xs)


def units_bug():
    """Same 4 assets, same year, same eta: covariance of prices vs of returns."""
    prices = load_prices("2019-01-01", "2019-12-31", ORIGINAL_NAMES)
    ret_prob = Portfolio.from_prices(prices, r0=0.0, eta=1e-2, kind="returns")
    orig = original_problem()
    r0s = np.linspace(0.0, 0.6, 61)
    X_price = sweep(lambda r0: original_problem(r0=r0), r0s)
    X_ret = sweep(lambda r0: Portfolio(ret_prob.Q, ret_prob.r, r0, 1e-2, ORIGINAL_NAMES), r0s)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    ax.plot(r0s, X_price @ orig.r, color="#d62728", lw=2, label="covariance of prices (original)")
    ax.plot(r0s, X_ret @ ret_prob.r, color="#1f77b4", lw=2, label="covariance of daily returns")
    ax.plot(r0s, r0s, ":", color="0.5", label=r"$\langle r, x\rangle = r_0$")
    ax.set_xlabel(r"target return $r_0$")
    ax.set_ylabel(r"return of the optimal portfolio")
    ax.set_title("Does the optimizer listen to the target?")
    ax.legend(fontsize=8.5)
    for ax, X, title in [(axes[1], X_price, "Weights, covariance of prices"),
                         (axes[2], X_ret, "Weights, covariance of returns")]:
        ax.stackplot(r0s, X.T, colors=[ASSET_COLORS[n] for n in ORIGINAL_NAMES],
                     labels=ORIGINAL_NAMES, alpha=0.85)
        ax.set_xlim(r0s[0], r0s[-1])
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"target return $r_0$")
        ax.set_title(title)
        ax.grid(False)
    axes[1].set_ylabel("weight")
    axes[2].legend(loc="upper left", fontsize=8.5, ncol=2)
    save(fig, "units_bug.png")

    std_price = np.sqrt(np.diag(orig.Q))
    std_ret = np.sqrt(np.diag(ret_prob.Q))
    print("\nprice-covariance problem, 2019 (4 assets)")
    print("asset | std of price ($) | std of daily returns (annualized) | weight at r0=0.7 max r")
    xo = orig.solve_exact()
    for i, n in enumerate(ORIGINAL_NAMES):
        print(f"{n} | {std_price[i]:.1f} | {std_ret[i]:.3f} | {xo[i]:.3f}")
    print(f"return of the optimal portfolio for r0 in [0, 0.6]: "
          f"{(X_price @ orig.r).min():.4f} to {(X_price @ orig.r).max():.4f} (prices), "
          f"{(X_ret @ ret_prob.r).min():.4f} to {(X_ret @ ret_prob.r).max():.4f} (returns)")


def frontier_and_2020():
    train = load_prices("2015-01-01", "2019-12-31")
    test = load_prices("2020-01-01", "2020-12-31")
    names = list(train.columns)
    base = Portfolio.from_prices(train, r0=0.0, kind="returns")
    eta = 1e-4
    r0s = np.linspace(base.r.min(), base.r.max(), 45)
    X = sweep(lambda r0: Portfolio(base.Q, base.r, r0, eta, tuple(names)), r0s)
    rets = X @ base.r
    vols = np.sqrt(np.einsum("ki,ij,kj->k", X, base.Q, X))

    eq = np.full(len(names), 1 / len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    sc = ax.scatter(vols, rets, c=r0s, cmap="viridis", s=18, zorder=3)
    ax.plot(vols, rets, color="0.6", lw=1, zorder=2)
    av, ar = np.sqrt(np.diag(base.Q)), base.r
    ax.scatter(av, ar, color="0.35", s=12, zorder=3)
    for n, v, r in zip(names, av, ar):
        ax.annotate(n, (v, r), fontsize=7, color="0.3", xytext=(3, 2), textcoords="offset points")
    ax.scatter([np.sqrt(eq @ base.Q @ eq)], [eq @ base.r], marker="*", s=140, color="#ff7f0e",
               zorder=4, label="equal weights")
    ax.set_xlabel("annualized volatility (std of daily returns x sqrt(252))")
    ax.set_ylabel("annualized mean return")
    ax.set_title("Long-only efficient frontier, 26 US stocks, 2015-2019")
    fig.colorbar(sc, ax=ax, label=r"target $r_0$")
    ax.legend(loc="upper left")
    save(fig, "frontier.png")

    # out of sample: buy at the first close of 2020 and hold
    picks = {"minimum variance": int(np.argmin(vols)),
             "middle of the frontier": int(np.argmin(np.abs(rets - np.median(rets)))),
             "highest return": len(r0s) - 1}
    growth = test.values / test.values[0]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    print("\nportfolio | 2015-2019 return / vol | 2020 return | 2020 vol | max drawdown 2020 | holdings")
    cols = {"minimum variance": "#1f77b4", "middle of the frontier": "#2ca02c", "highest return": "#d62728"}
    for label, k in list(picks.items()) + [("equal weights", None)]:
        w = eq if k is None else X[k]
        v = growth @ w
        daily = v[1:] / v[:-1] - 1
        dd = (v / np.maximum.accumulate(v) - 1).min()
        ax.plot(test.index, v, lw=2 if k is not None else 1.5, ls="-" if k is not None else "--",
                color=cols.get(label, "#ff7f0e"), label=label)
        ins = (w @ base.r, np.sqrt(w @ base.Q @ w))
        top = ", ".join(f"{names[i]} {w[i]:.0%}" for i in np.argsort(-w)[:3] if w[i] > 0.005)
        print(f"{label} | {ins[0]:.1%} / {ins[1]:.1%} | {v[-1] - 1:+.1%} | {daily.std() * np.sqrt(252):.1%} | "
              f"{dd:.1%} | {top}")
    ax.axhline(1, color="0.6", lw=0.8)
    ax.set_ylabel("value of 1 $ invested on Jan 2, 2020")
    ax.set_title("Portfolios fitted on 2015-2019, held through 2020")
    ax.legend(fontsize=8.5)
    fig.autofmt_xdate()
    save(fig, "out_of_sample_2020.png")


if __name__ == "__main__":
    units_bug()
    frontier_and_2020()
