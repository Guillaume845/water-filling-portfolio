"""Six ways to project onto the simplex: reliability, iterations, speed.

    python experiments/bench_projection.py

Writes figures/secant_stall.png, figures/projection_failures.png,
figures/projection_speed.png and prints the numbers quoted in the README.
"""
import time

import numpy as np

from common import COLORS, LABELS, plt, save
from waterfill.projection import METHODS, g, project_sort

ROOT_METHODS = ["secant", "bisection", "illinois", "newton"]


def error(method, y):
    return np.abs(METHODS[method](y).x - project_sort(y).x).max()


def failure_table(trials=40, seed=0):
    rng = np.random.default_rng(seed)
    ns = [10, 100, 1000, 10000, 100000]
    spreads = [1e-3, 1e-2, 1e-1, 1.0]
    rates = {m: np.zeros((len(spreads), len(ns))) for m in ROOT_METHODS}
    for j, n in enumerate(ns):
        for i, s in enumerate(spreads):
            for _ in range(trials):
                y = rng.standard_normal(n) * s
                for m in ROOT_METHODS:
                    rates[m][i, j] += error(m, y) > 1e-6
    for m in rates:
        rates[m] /= trials
    return ns, spreads, rates


def plot_failures(ns, spreads, rates, trials):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    m = "secant"
    im = ax.imshow(rates[m] * 100, cmap="Reds", vmin=0, vmax=100, origin="lower", aspect="auto")
    for i in range(len(spreads)):
        for j in range(len(ns)):
            v = rates[m][i, j] * 100
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                    color="white" if v > 55 else "black", fontsize=9.5)
    ax.set_xticks(range(len(ns)), [f"$10^{{{int(np.log10(n))}}}$" for n in ns])
    ax.set_yticks(range(len(spreads)), [f"{s:g}" for s in spreads])
    ax.set_xlabel("dimension n")
    ax.set_ylabel("spread of y (std of entries)")
    ax.grid(False)
    ax.set_title("Secant method: share of wrong projections (error > 1e-6)")
    fig.colorbar(im, ax=ax, label="%", shrink=0.9)
    total = trials * len(ns) * len(spreads)
    fig.text(0.02, -0.06, f"Same {total} draws: bisection, Illinois and one-sided Newton are right every time.",
             fontsize=9, color="0.3")
    save(fig, "projection_failures.png")


def plot_stall(seed=0):
    rng = np.random.default_rng(seed)
    while True:  # first failing draw in the regime of the heat map
        y = rng.standard_normal(10000) * 0.01
        if not METHODS["secant"](y).converged:
            break
    kstar = project_sort(y).kappa
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ks = np.linspace(y.max() - 1, y.max() + 0.02, 4000)
    axes[0].plot(ks, [g(y, k) for k in ks], color="black", lw=1.2)
    axes[0].axhline(0, color="gray", lw=0.6)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].axvline(kstar, color=COLORS["sort"], ls="--", lw=1, label=r"root $\kappa^*$")
    sec = METHODS["secant"](y, record=True).history
    axes[0].plot(sec, [g(y, k) for k in sec], "o", ms=3, color=COLORS["secant"], label="secant iterates")
    axes[0].set_xlabel(r"$\kappa$")
    axes[0].set_ylabel(r"$g(\kappa)$  (symlog)")
    axes[0].set_title(r"$g$ for n = 10 000 entries of spread 0.01")
    axes[0].legend(loc="lower left")
    for m in ROOT_METHODS:
        h = METHODS[m](y, record=True).history
        err = [abs(k - kstar) + 1e-17 for k in h]
        axes[1].semilogy(range(len(err)), err, ".-", ms=3, lw=1, color=COLORS[m], label=LABELS[m])
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel(r"$|\kappa_k - \kappa^*|$")
    axes[1].set_title("distance to the water level")
    axes[1].legend(fontsize=8.5)
    save(fig, "secant_stall.png")
    sres = METHODS["secant"](y)
    print(f"stall example: secant stops after {sres.iterations} its, sum(x) = {sres.x.sum():.4f}, "
          f"|kappa - kappa*| = {abs(sres.kappa - kstar):.2e}")


def timing(seed=1, reps=25):
    rng = np.random.default_rng(seed)
    ns = [10, 100, 1000, 10**4, 10**5, 10**6]
    res = {m: [] for m in METHODS}
    its = {m: [] for m in METHODS}
    for n in ns:
        y = rng.standard_normal(n)
        for m, fn in METHODS.items():
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                out = fn(y)
                ts.append(time.perf_counter() - t0)
            res[m].append(np.min(ts))
            its[m].append(out.iterations)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for m in METHODS:
        ax.loglog(ns, np.array(res[m]) * 1e3, "o-", ms=4, color=COLORS[m], label=LABELS[m])
    ax.set_xlabel("dimension n")
    ax.set_ylabel("best of 25 runs (ms)")
    ax.set_title("Projection time, entries ~ N(0, 1)")
    ax.legend(fontsize=8.5)
    save(fig, "projection_speed.png")
    print("\n| method | " + " | ".join(f"n=1e{int(np.log10(n))}" for n in ns) + " |")
    for m in METHODS:
        print(f"| {LABELS[m]} | " + " | ".join(f"{t*1e3:.3g} ms ({k})" for t, k in zip(res[m], its[m])) + " |")


if __name__ == "__main__":
    ns, spreads, rates = failure_table()
    for m in ROOT_METHODS:
        print(f"{m:10s} overall failure rate {rates[m].mean()*100:.1f}%  worst cell {rates[m].max()*100:.0f}%")
    plot_failures(ns, spreads, rates, 40)
    plot_stall()
    timing()
