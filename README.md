# water-filling-portfolio

Projection onto the probability simplex, projected gradient, and a small long-only portfolio problem, worked out carefully: six ways to compute the projection, six first-order solvers, the proofs, and a look at what went wrong in the original version of the project.

![Projected gradient on the simplex](figures/water_filling.gif)

*Projected gradient on three stocks (MSFT, KO, NVDA, daily returns 2015 to 2019). The gradient step leaves the triangle and the projection brings it back. On the right, the projection itself: lower a horizontal line until the parts of the columns above it add up to 1. Frank-Wolfe (orange) stays inside the triangle and zigzags.*

There is an [interactive version](https://guillaume845.github.io/water-filling-portfolio/) that runs the code of this repository in the browser (Pyodide). The proofs are in [`report/notes.pdf`](report/notes.pdf).

## Background

This started as a project for the *Optimisation et Contrôle* course at École polytechnique (taught by Grégoire Allaire), which I did with Loïc Feron in spring 2026. We had to compute the projection onto the simplex with a secant method, then use it in projected gradient to choose weights for four stocks. The notebook worked and found the right optimum.

Going back over it later, one of our tables did not add up: whatever target return we asked for, the optimal portfolio stayed almost the same. Finding out why took me through the rest of the project again. This repository is that second pass, rewritten from scratch. The course material is not included.

## The problem

Long-only portfolios live on the simplex

$$\Delta = \lbrace x \in \mathbb{R}^n : x_i \ge 0,\ x_1 + \dots + x_n = 1 \rbrace,$$

and the objective trades risk against a target return $r_0$:

$$\min_{x \in \Delta}\ f(x) = \tfrac12 \langle x, Qx\rangle + \tfrac{1}{2\eta}\big(\langle r, x\rangle - r_0\big)^2,$$

with $Q$ a covariance matrix, $r$ the expected returns and $\eta$ controlling how strictly the target is enforced. Projected gradient iterates $x_{k+1} = P_\Delta(x_k - \tau \nabla f(x_k))$, so the projection $P_\Delta$ is the first thing to get right.

## 1. The projection

$P_\Delta(y)_i = \max(y_i - \kappa, 0)$, where $\kappa$ is the root of the non-increasing, piecewise linear function

$$g(\kappa) = \sum_i \max(y_i - \kappa, 0) - 1.$$

In the course this formula was given without proof. The notes derive it from the KKT conditions, and also prove the test we used to check our projection: $p = P_\Delta(y)$ if and only if $p \in \Delta$ and $\langle p - y, e_i - p\rangle \ge 0$ for each vertex $e_i$. The test suite uses that check.

### When the secant method fails

We solved $g(\kappa) = 0$ with the secant method started at $\max_i y_i$ and $\max_i y_i - 1$. With four assets this is fine. Testing it against an exact method on random inputs, I found that it fails once $n$ is large and the $y_i$ are close together: for $n = 10\,000$ entries with standard deviation $0.01$ it stops after its 100 iterations and returns a vector that sums to 0.174. It does not raise anything.

![Secant failure rate](figures/projection_failures.png)

In that regime the slope of $g$ is about $-n$ at the left end of the starting interval and $-1$ near the root. The first secant step lands on the flat part ($g \approx -1$), and after that each chord joins a point on the flat part to a point on the steep part, so the iterates move very little (left plot).

![Secant stall](figures/secant_stall.png)

### A Newton method that terminates

Our report said Newton's method could not be used because $g$ is not differentiable. It can, with a one-sided slope. Since $g$ is convex, the slope just to the right of $\kappa$ (minus the number of coordinates with $y_i > \kappa$) is a subgradient, so a Newton step from the left of the root never overshoots. The update is

$$\kappa \leftarrow \frac{\sum_{i : y_i > \kappa} y_i - 1}{\lvert \lbrace i : y_i > \kappa \rbrace \rvert},$$

and it reaches the root exactly in at most $n$ steps (Proposition 4 in the notes; it is essentially Michelot's 1986 algorithm). Over 208 random draws with $n$ up to $10^6$ it never needed more than 15 steps.

Timings, best of 25 runs on my laptop, standard Gaussian inputs ("its" = iterations):

| method | n = 100 | n = 10 000 | n = 1 000 000 | always right? |
|---|---|---|---|---|
| secant (original) | 0.10 ms, 4 its | 0.32 ms, 6 its | 129 ms, 7 its | no |
| bisection | 0.27 ms, 32 its | 1.39 ms, 34 its | 383 ms, 32 its | yes |
| Illinois (bracketed secant) | 0.05 ms, 4 its | 0.48 ms, 5 its | 139 ms, 6 its | yes |
| one-sided Newton | 0.04 ms, 3 its | 0.40 ms, 5 its | 31 ms, 4 its | yes, exact |
| sorting | 0.04 ms | 0.58 ms | 120 ms | yes, exact |
| random pivot | 0.17 ms | 0.94 ms | 56 ms | yes, exact |

![Projection speed](figures/projection_speed.png)

Below $10^4$ the differences are a fraction of a millisecond and do not matter. At $10^6$ the one-sided Newton method is about four times faster than sorting. These are numpy timings and they move by 30 to 40% between runs.

## 2. Step size and rate of projected gradient

We had chosen $\tau = 10^{-3}$ by trial and error. For the four-asset problem, $L = 1377.7$ and $\mu = 8.55$, so the usual condition $\tau < 2/L$ gives $1.45 \times 10^{-3}$, and the usual rate for $\tau = 1/L$ is $(1 - \mu/L)^k = 0.9938^k$. In practice steps up to $1.89 \times 10^{-3}$ converged, and the error eventually shrank by a factor $0.757$ per iteration.

![Step size and rate](figures/step_size.png)

The reason is that adding the same constant to every coordinate of $y$ does not change $P_\Delta(y)$, so the curvature of $f$ along $(1, \dots, 1)$ plays no role. The notes show that $\tau < 2/\lambda_+$ is enough, where $\lambda_+$ is the largest eigenvalue of the Hessian restricted to the plane $\sum_i x_i = 1$. Close to the solution, only the face of the simplex that contains $x^*$ matters.

| Hessian restricted to | smallest eigenvalue | largest eigenvalue | $2/\lambda_{\max}$ |
|---|---|---|---|
| all of $\mathbb{R}^4$ | 8.55 | 1377.7 | $1.45 \times 10^{-3}$ |
| the plane $\sum_i x_i = 1$ | 45.8 | 1107.7 | $1.81 \times 10^{-3}$ (proved bound) |
| the face of $x^*$ | 335.1 | 795.5 | $2.51 \times 10^{-3}$ |

The measured limit, $1.89 \times 10^{-3}$, sits between the proved bound and the local one. The measured local rate with $\tau = 1/L$ is $0.75678317$, and $1 - 335.08/1377.68$ gives the same eight digits.

### Other solvers

I compared projected gradient with FISTA, Frank-Wolfe, Frank-Wolfe with away steps, and entropic mirror descent.

![Convergence of the solvers](figures/convergence.png)

On the four-asset problem the relative gap $10^{-8}$ is reached after 16 iterations with away steps, 35 and 42 with the two FISTA variants, and 100 with projected gradient. Plain Frank-Wolfe is still $5 \times 10^{-2}$ away after 300 iterations. I first took that for a bug. It is the known zigzag: the optimum gives MSFT a weight of exactly zero, and Frank-Wolfe can only reduce a weight by moving towards other vertices. On 26 stocks the problem is badly conditioned ($L/\mu \approx 2.5 \times 10^5$) and only FISTA with the strongly convex momentum gets to $10^{-8}$ within 3000 iterations.

## 3. The penalty method

The course also had us replace the constraint by the penalty $\frac1\varepsilon(\sum_i \max(-x_i, 0)^2 + (\sum_i x_i - 1)^2)$ and run gradient descent with Armijo steps. We wrote that a smaller $\varepsilon$ costs more iterations, while our own numbers showed the opposite (197 iterations for $\varepsilon = 10^{-2}$, 120 for $10^{-3}$). Over a wider range, both happen:

![Penalty](figures/penalty.png)

The distance to $x^*$ and the constraint violation decrease like $\varepsilon$ (fitted slope 0.96). A first-order argument predicts the violation from the KKT multiplier $\nu^*$ of the budget constraint, $\sum_i x_i - 1 \approx -\varepsilon \nu^*/2$: for $\varepsilon = 10^{-4}$ this gives $-2.680 \times 10^{-4}$ against $-2.676 \times 10^{-4}$ for the exact minimizer. The number of iterations has a dip around $10^{-3}$, then grows with the conditioning, and below $3 \times 10^{-5}$ the method does not converge within 20 000 iterations. One practical detail: asking for $\lvert \nabla f_\varepsilon \rvert \le 10^{-6}$ did not terminate within 20 000 iterations for $\varepsilon = 10^{-1}$, because the Armijo test then compares values of $f$ that differ by less than rounding error. The experiments use $10^{-5}$.

## 4. Why the portfolio ignored its target

In the data we were given, $Q$ is the covariance of daily closing prices, in dollars squared, while $r$ is a return without units. So the "risk" of a stock mostly reflects its share price. The model put 90% of the budget on AIR (AAR Corp.), the cheapest share of the four, although its returns were the second most volatile:

| Stock | std of the price (USD) | volatility of daily returns | weight in the model |
|---|---|---|---|
| NFLX | 34.6 | 34.7% | 8.9% |
| MSFT | 15.0 | 19.9% | 0.0% |
| BA | 24.5 | 29.0% | 1.1% |
| AIR | 4.7 | 33.8% | 89.9% |

In these units the risk term dominates and the return term hardly counts. As $r_0$ goes from 0 to 0.6, the return of the optimal portfolio moves from 0.200 to 0.211. The result also depends on the currency unit: quoting one stock in cents changes the optimal weights. With the covariance of daily returns (same stocks, year and $\eta$), the optimal return follows $r_0$ until the constraints stop it:

![Units bug](figures/units_bug.png)

## 5. A larger example and 2020

With returns instead of prices, I ran the same code on 26 large US stocks over 2015 to 2019. Moving $r_0$ from the lowest to the highest asset return traces the long-only efficient frontier:

![Efficient frontier](figures/frontier.gif)

I then took three portfolios from that frontier and held them through 2020:

![2020](figures/out_of_sample_2020.png)

| Portfolio (fitted on 2015 to 2019) | fitted return / volatility | 2020 return | 2020 volatility | worst drawdown in 2020 |
|---|---|---|---|---|
| minimum variance (KO 24%, MCD 14%, JNJ 10%, ...) | 12.1% / 11.0% | +7.8% | 29.9% | -31.4% |
| middle of the frontier (MCD 31%, UNH 18%, AMZN 15%, ...) | 29.5% / 15.7% | +37.1% | 36.2% | -30.2% |
| highest return (NVDA 100%) | 59.1% / 42.7% | +118.0% | 57.8% | -37.5% |
| equal weights | 19.5% / 13.9% | +16.4% | 34.0% | -31.5% |

This says little about portfolio construction. The highest-return portfolio is NVIDIA alone, picked because of its 2015 to 2019 run, and 2020 happened to be another good year for it. The drawdown column is more telling: in March 2020 the minimum-variance portfolio lost as much as the equal-weight one, because correlations rose during the crash and a covariance estimated on calmer years no longer described the risk.

## Looking back

Most of what is in this repository came from checking results against something independent. The secant failure only showed up when I compared it with the sorting method on random inputs, and the step-size question only made sense once I had an exact solution to measure the distance to. In the original project we had neither, so we had no way to see that a result was wrong.

## Limitations

- The 26 stocks are companies that still exist today (survivorship bias), and five years of data give noisy mean returns. A shrinkage estimator such as Ledoit and Wolf would be the obvious next step.
- The 2020 test is a single year, without transaction costs or rebalancing.
- Condat's algorithm (2016), usually the fastest projection in compiled code, is not implemented.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest && python experiments/run_all.py
```

`run_all.py` regenerates the figures, both GIFs, the interactive page and the numbers above (saved in `experiments/results/`). Prices are cached in `data/prices_2015_2020.csv`; `data/download_prices.py` downloads them again from Yahoo Finance. The notes are compiled with `pdflatex report/notes.tex`.

## Repository layout

```
src/waterfill/      projection.py (6 root finders), solvers.py (6 solvers), portfolio.py, data.py
tests/              projection and solver tests (vertex check, KKT, comparisons with CVXPY)
experiments/        one script per section above, plus run_all.py
simulation/         make_animation.py (both GIFs), build_pages.py (interactive page)
docs/               the interactive page (GitHub Pages, Pyodide)
notebooks/          walkthrough.ipynb, a guided tour that only calls the package
report/             notes.pdf and its LaTeX source
data/               cached daily prices and the download script
figures/            generated by the scripts above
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

The original project was done with Loïc Feron, for Grégoire Allaire's course. The problem was designed by Michael Goldman.
