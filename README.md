# water-filling-portfolio

Projecting a point onto the probability simplex sounds like a one-line problem. While building a small portfolio optimizer on top of it, I ran into three surprises: a projection routine that quietly returned wrong answers, a step-size rule that was far more conservative than it needed to be, and a units mistake that made the optimizer ignore its own return target.

![Projected gradient on the simplex](figures/water_filling.gif)

*Projected gradient on three real stocks (MSFT, KO, NVDA). Each gradient step leaves the triangle, and the projection brings it back by lowering a "water level" until exactly one unit of water sits above it (right). Frank-Wolfe, in orange, never leaves the triangle and zigzags instead.*

**Try it in the browser:** [interactive page](https://guillaume845.github.io/water-filling-portfolio/). It runs the Python code of this repository through Pyodide. You can project any point, break the secant method live, and change the step size, the target return and the solver.

The proofs behind everything below are in [`report/notes.pdf`](report/notes.pdf) (5 pages).

## Where this comes from

This started as a project for the *Optimisation et Contrôle* course at École polytechnique, taught by Grégoire Allaire, which I did with Loïc Feron in spring 2026. The task was to project onto the simplex with a secant method, then use that projection in a projected gradient method for a long-only portfolio of four stocks. Our notebook ran and gave the right optimum.

A few months later one of our own tables kept bothering me: when we changed the target return, the optimal portfolio barely moved. Trying to understand why sent me back through the whole project. Everything in this repository was rewritten from scratch, and most of it goes beyond what the course asked for.

## The problem

The simplex is the set of long-only portfolios:

$$\Delta = \lbrace x \in \mathbb{R}^n : x_i \ge 0,\ x_1 + \dots + x_n = 1 \rbrace.$$

The portfolio problem trades risk against a target return $r_0$:

$$\min_{x \in \Delta}\ f(x) = \tfrac12 \langle x, Qx\rangle + \tfrac{1}{2\eta}\big(\langle r, x\rangle - r_0\big)^2,$$

where $Q$ is a covariance matrix, $r$ the expected returns and $\eta$ how hard we insist on the target. The workhorse is projected gradient, $x_{k+1} = P_\Delta(x_k - \tau \nabla f(x_k))$, so everything rests on computing $P_\Delta$.

## 1. Projecting onto the simplex

The projection has a closed form up to one number:

$$P_\Delta(y)_i = \max(y_i - \kappa, 0), \qquad \text{where } \kappa \text{ solves } g(\kappa) = \sum_i \max(y_i - \kappa, 0) - 1 = 0.$$

Think of the $y_i$ as columns of different heights. You lower a horizontal line until exactly one unit of water sits above it, and the water above column $i$ is the new weight $x_i$. In the course this formula was admitted; the notes prove it from the KKT conditions. They also prove the check we used to validate it: $p$ is the projection if and only if $p \in \Delta$ and $\langle p - y, e_i - p\rangle \ge 0$ for each of the $n$ vertices $e_i$. This check is what the test suite uses.

### The secant method breaks in high dimension

We found $\kappa$ with the secant method, started at $\max_i y_i$ and $\max_i y_i - 1$. On four assets it converges in a handful of steps. Then I tried $n = 10\,000$ entries with a small spread, and it returned a vector summing to **0.174** instead of 1, without any warning.

![Secant failure rate](figures/projection_failures.png)

The reason is the shape of $g$. When all the $y_i$ are close, the slope of $g$ is about $-n$ at the left end of the starting bracket and $-1$ near the root. The first chord lands on the flat side, where $g \approx -1$. From then on every chord pairs a point on the flat part with a point on the steep part, and the iterates bounce back and forth while barely moving (left plot below). After the 100 allowed iterations, it gives up and returns whatever it has.

![Secant stall](figures/secant_stall.png)

### A Newton method that cannot fail

Our report said Newton's method was off the table because $g$ is not differentiable. That was too quick. $g$ is convex and piecewise linear, so a Newton step that uses the slope just to the right of the current point (minus the number of active coordinates) is a subgradient step. Started on the left of the root, it can never overshoot. It reduces to

$$\kappa \leftarrow \frac{\sum_{i : y_i > \kappa} y_i - 1}{\lvert \lbrace i : y_i > \kappa \rbrace \rvert},$$

and it lands exactly on the root after at most $n$ steps (Proposition 4 in the notes, close to Michelot's 1986 algorithm). In practice it never needed more than 15 steps over 208 random draws with $n$ up to $10^6$.

I compared six root finders. Best-of-25 timings on my laptop, with standard Gaussian inputs ("its" = iterations):

| method | n = 100 | n = 10 000 | n = 1 000 000 | always right? |
|---|---|---|---|---|
| secant (original) | 0.10 ms, 4 its | 0.32 ms, 6 its | 129 ms, 7 its | no |
| bisection | 0.27 ms, 32 its | 1.39 ms, 34 its | 383 ms, 32 its | yes |
| Illinois (bracketed secant) | 0.05 ms, 4 its | 0.48 ms, 5 its | 139 ms, 6 its | yes |
| **one-sided Newton** | 0.04 ms, 3 its | 0.40 ms, 5 its | **31 ms**, 4 its | yes, exact |
| sorting | 0.04 ms | 0.58 ms | 120 ms | yes, exact |
| random pivot | 0.17 ms | 0.94 ms | 56 ms | yes, exact |

![Projection speed](figures/projection_speed.png)

With numpy, the one-sided Newton method is the fastest from $n = 10^5$ on. The sorting method of Held, Wolfe and Crowder (also in Duchi et al., 2008) is the simplest to trust, and the expected-linear-time random pivot method only pays off at very large $n$. Bisection is reliable but slow. The secant method is fast as long as it works.

## 2. Projected gradient, and what actually limits the step

In the course we picked the step $\tau = 10^{-3}$ by trial and error. The textbook rule for a $\mu$-strongly convex, $L$-smooth function says any $\tau < 2/L$ converges, with rate $(1 - \mu/L)^k$ for $\tau = 1/L$. On our four-asset problem, $L = 1377.7$ and $\mu = 8.55$, so the bound is $1.45 \times 10^{-3}$ and the predicted rate is a slow $0.9938$ per step.

Neither number matched what I measured. Steps up to $1.89 \times 10^{-3}$ still converged, and the error shrank by a factor of $0.757$ per step once the iterates got close.

![Step size and rate](figures/step_size.png)

The explanation is that the projection does not see one direction. Adding a constant to every coordinate of $y$ shifts the water level by that constant and leaves $P_\Delta(y)$ unchanged. So only the curvature of $f$ along the plane $x_1 + \dots + x_n = 1$ matters. The notes prove that projected gradient converges for any $\tau < 2/\lambda_+$, where $\lambda_+$ is the largest eigenvalue of the Hessian restricted to that plane. Near the optimum only the face of the simplex containing $x^*$ matters, which explains the local rate:

| Curvature of the Hessian | smallest | largest | step limit $2/\lambda_{\max}$ |
|---|---|---|---|
| whole space | 8.55 | 1377.7 | $1.45 \times 10^{-3}$ (textbook) |
| plane $\sum_i x_i = 1$ | 45.8 | 1107.7 | $1.81 \times 10^{-3}$ (proved) |
| face of $x^*$ | 335.1 | 795.5 | $2.51 \times 10^{-3}$ (local) |

Measured limit from the uniform portfolio: $1.89 \times 10^{-3}$. Measured local rate with $\tau = 1/L$: $0.75678317$, which is $1 - 335.08/1377.68$ to all eight digits.

### Other solvers

I also implemented FISTA, Frank-Wolfe (which never projects: on the simplex its linear subproblem just picks the best vertex), Frank-Wolfe with away steps, and entropic mirror descent.

![Convergence of the solvers](figures/convergence.png)

On the four-asset problem, away-step Frank-Wolfe was the fastest (16 iterations to a relative gap of $10^{-8}$), then the two FISTA variants (35 and 42), then projected gradient (100). Plain Frank-Wolfe zigzags. The optimum gives MSFT exactly zero weight, and Frank-Wolfe can only shrink a weight by mixing in other vertices, so after 300 iterations it is still $5 \times 10^{-2}$ away. On 26 stocks the problem is much harder ($L/\mu \approx 2.5 \times 10^5$), and only FISTA with the strongly convex momentum reaches $10^{-8}$ within 3000 iterations.

## 3. The penalty method, done properly

The course also asked us to drop the constraint and minimize $f + \frac1\varepsilon(\sum_i \max(-x_i, 0)^2 + (\sum_i x_i - 1)^2)$ with gradient descent and Armijo steps. We had written that a smaller $\varepsilon$ costs more iterations, while our own table showed the opposite (197 iterations for $10^{-2}$, 120 for $10^{-3}$). Sweeping $\varepsilon$ over five decades shows both are true:

![Penalty](figures/penalty.png)

The distance to $x^*$ and the constraint violation go down like $\varepsilon$ (fitted slope 0.96). A first-order argument even predicts the violation: $\sum_i x_i - 1 \approx -\varepsilon \nu^* / 2$, where $\nu^*$ is the KKT multiplier of the budget constraint. For $\varepsilon = 10^{-4}$ that predicts $-2.680 \times 10^{-4}$, and the exact penalized minimizer gives $-2.676 \times 10^{-4}$. The iteration count, on the other hand, dips around $10^{-3}$ before the conditioning blows up like $1/\varepsilon$. Below $3 \times 10^{-5}$, the method no longer converges within 20 000 iterations.

## 4. The units mistake

This was the question that started it all: why did our portfolio ignore $r_0$?

In the course data, $Q$ is the covariance of daily *closing prices* (in dollars squared), while $r$ is a yearly return with no units. Risk then simply means "expensive share". The model put 90% of the budget on AIR (AAR Corp.), the cheapest of the four shares, even though its returns were the second most volatile:

| Stock | std of the price (USD) | volatility of daily returns | weight given by the model |
|---|---|---|---|
| NFLX | 34.6 | 34.7% | 8.9% |
| MSFT | 15.0 | 19.9% | 0.0% |
| BA | 24.5 | 29.0% | 1.1% |
| AIR | 4.7 | 33.8% | 89.9% |

The risk term is huge in these units, so the return term barely registers. As $r_0$ goes from 0 to 0.6, the return of the optimal portfolio only moves from 0.200 to 0.211. Worse, the answer depends on the currency: quote one stock in cents and the "optimal" portfolio changes. With the covariance of daily returns, same stocks, same year, same $\eta$, the optimizer follows the target until the constraints stop it:

![Units bug](figures/units_bug.png)

## 5. A real frontier, and what happened in 2020

With the fix in place, I ran the same code on 26 large US stocks over 2015 to 2019. Sliding $r_0$ from the lowest to the highest asset return traces the long-only efficient frontier:

![Efficient frontier](figures/frontier.gif)

Then I froze three portfolios fitted on 2015 to 2019 and held them through 2020:

![2020](figures/out_of_sample_2020.png)

| Portfolio (fitted on 2015 to 2019) | fitted return / volatility | 2020 return | 2020 volatility | worst drawdown in 2020 |
|---|---|---|---|---|
| minimum variance (KO 24%, MCD 14%, JNJ 10%, ...) | 12.1% / 11.0% | +7.8% | 29.9% | -31.4% |
| middle of the frontier (MCD 31%, UNH 18%, AMZN 15%, ...) | 29.5% / 15.7% | +37.1% | 36.2% | -30.2% |
| highest return (NVDA 100%) | 59.1% / 42.7% | +118.0% | 57.8% | -37.5% |
| equal weights | 19.5% / 13.9% | +16.4% | 34.0% | -31.5% |

I would not read much into this. The "highest return" portfolio is 100% NVIDIA, chosen because NVIDIA had the best five-year run up to 2019, and it then had a great 2020. That is one stock and one year. What I found more instructive is the drawdown column: in March 2020 the minimum-variance portfolio fell about as much as the equal-weight one, because in a crash correlations jump and the covariance estimated in calm years stops describing the risk.

## What I learned

- A numerical routine with a `converged` flag that nobody checks is a silent bug. All the root finders here now return their flag, and the tests look at it.
- Convergence theorems are also a diagnostic tool. When the measured rate beat the textbook bound by a wide margin, the gap pointed at the right structure (the invariance along $(1, \dots, 1)$, then the active face).
- Checking units would have saved us from the main modelling error in the original project, and it costs nothing.
- Writing the proofs down took longer than writing the code, and it changed the code: the one-sided Newton method came out of trying to prove that Newton could not work.

## Limitations and next steps

- The 26 stocks are large companies that still exist today, which is survivorship bias. Mean returns estimated from five years of data are very noisy. A shrinkage estimator (Ledoit and Wolf) and some form of robust optimization would be the natural next step.
- The 2020 test is one path, with no transaction costs and no rebalancing.
- Timings are pure numpy on a laptop and vary by 30 to 40% from run to run. Condat's (2016) algorithm, the usual fastest choice in compiled code, is not implemented.
- Next things I would like to try: cardinality constraints (at most $k$ stocks), projection onto the $\ell_1$ ball and the capped simplex, and batched projections on a GPU.

## Reproducing everything

```bash
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest && python experiments/run_all.py
```

`run_all.py` regenerates every figure, both GIFs, the interactive page and the numbers quoted here (saved in `experiments/results/`). The prices are cached in `data/prices_2015_2020.csv`; `data/download_prices.py` downloads them again from Yahoo Finance. The notes are built with `pdflatex report/notes.tex`.

## Repository layout

```
src/waterfill/      projection.py (6 root finders), solvers.py (6 solvers), portfolio.py, data.py
tests/              projection and solver tests (vertex certificate, KKT, CVXPY cross-checks)
experiments/        one script per section of this README, plus run_all.py
simulation/         make_animation.py (both GIFs), build_pages.py (interactive page)
docs/               the interactive page (GitHub Pages, Pyodide)
notebooks/          walkthrough.ipynb, a guided tour that only calls the package
report/             notes.pdf and its LaTeX source
data/               cached daily prices and the download script
figures/            everything generated by the scripts above
```

## References

- M. Held, P. Wolfe and H. P. Crowder. Validation of subgradient optimization. *Mathematical Programming*, 1974.
- C. Michelot. A finite algorithm for finding the projection of a point onto the canonical simplex of $\mathbb{R}^n$. *JOTA*, 1986.
- J. Duchi, S. Shalev-Shwartz, Y. Singer and T. Chandra. Efficient projections onto the $\ell_1$-ball for learning in high dimensions. *ICML*, 2008.
- K. C. Kiwiel. Breakpoint searching algorithms for the continuous quadratic knapsack problem. *Mathematical Programming*, 2008.
- L. Condat. Fast projection onto the simplex and the $\ell_1$ ball. *Mathematical Programming*, 2016.
- A. Beck and M. Teboulle. A fast iterative shrinkage-thresholding algorithm. *SIAM J. Imaging Sciences*, 2009.
- S. Lacoste-Julien and M. Jaggi. On the global linear convergence of Frank-Wolfe optimization variants. *NeurIPS*, 2015.
- J. V. Burke and J. J. Moré. On the identification of active constraints. *SIAM J. Numerical Analysis*, 1988.
- A. Beck. *First-Order Methods in Optimization*. SIAM, 2017.
- H. Markowitz. Portfolio selection. *Journal of Finance*, 1952.

## Acknowledgements

Thanks to Loïc Feron, with whom I did the original project, and to Grégoire Allaire for the course. The starting problem was designed by Michael Goldman for the course.
