# SurvOpt — mathematical reference

This document derives every formula that the code implements. Equation numbers
such as **(3.4)** are quoted in the source next to the line that implements them,
so that each line of numerical code can be traced back to a derivation here.

Contents

1. Data and notation
2. The partial likelihood and tied event times (Breslow, Efron)
3. Gradient and Hessian
4. A per-observation form of the derivatives
5. The O(n log n) risk-set algorithm
6. Newton–Raphson with ridge penalty and backtracking
7. The elastic-net objective, KKT conditions and coordinate descent
8. Screening: the sequential strong rule
9. The Breslow estimator of the baseline hazard
10. Evaluation metrics
11. Scaled Schoenfeld residuals and the proportional-hazards test
12. Resampling: bootstrap intervals and stability selection

References are collected at the end.

---

## 1. Data and notation

| Symbol | Meaning | Code name |
|---|---|---|
| $n$, $p$ | number of observations, number of covariates | `n_samples`, `n_features` |
| $x_i \in \mathbb{R}^p$, $X \in \mathbb{R}^{n\times p}$ | covariate vector of observation $i$; row $i$ of $X$ | `X` |
| $y_i > 0$ | observed time $= \min(T_i, C_i)$ (event time $T_i$, censoring time $C_i$) | `time` |
| $\delta_i \in \{0, 1\}$ | event indicator, $\delta_i = \mathbb{1}\{T_i \le C_i\}$; $0$ means right-censored | `event` (bool) |
| $\beta \in \mathbb{R}^p$ | regression coefficients | `beta` |
| $\eta_i = x_i^\top\beta$ | linear predictor | `eta` |
| $w_i = e^{\eta_i}$ | relative risk | `w` |
| $\tau_1 < \dots < \tau_K$ | distinct times at which at least one event occurs | `event_times` |
| $D_k = \{i : y_i = \tau_k,\ \delta_i = 1\}$, $d_k = \lvert D_k\rvert$ | the events tied at $\tau_k$ and their number | `n_events` |
| $R_k = \{i : y_i \ge \tau_k\}$ | the risk set at $\tau_k$ | — |
| $k(i)$ | for an event $i$, the index $k$ with $\tau_k = y_i$ | `group_of` |

Two conventions are fixed throughout and are the same as in lifelines,
scikit-survival and R's `survival`:

* An observation censored **at** $\tau_k$ is still at risk at $\tau_k$ (it belongs
  to $R_k$): censoring is assumed to happen just after the events at the same time.
* $D_k \subseteq R_k$: the observations that fail at $\tau_k$ are at risk at $\tau_k$.

Risk-set sums of order 0, 1 and 2 are

$$
S^{(0)}_k = \sum_{j\in R_k} w_j,\qquad
S^{(1)}_k = \sum_{j\in R_k} w_j x_j,\qquad
S^{(2)}_k = \sum_{j\in R_k} w_j x_j x_j^\top, \tag{1.1}
$$

and the same sums restricted to the tied events are

$$
T^{(0)}_k = \sum_{j\in D_k} w_j,\qquad
T^{(1)}_k = \sum_{j\in D_k} w_j x_j,\qquad
T^{(2)}_k = \sum_{j\in D_k} w_j x_j x_j^\top. \tag{1.2}
$$

## 2. The partial likelihood and tied event times

### 2.1 Model

The Cox proportional-hazards model specifies the hazard of observation $i$ as

$$
h(t \mid x_i) = h_0(t)\, \exp(x_i^\top \beta), \tag{2.1}
$$

with an unspecified baseline hazard $h_0 \ge 0$. There is no intercept: a constant
covariate would be absorbed into $h_0$, and its coefficient is not identifiable
(the partial likelihood below does not depend on it). Censoring is assumed
independent of $T$ given $x$ (non-informative).

### 2.2 No ties

Suppose all event times are distinct, so $d_k = 1$ and $D_k = \{i_k\}$. Given that
exactly one failure occurs at $\tau_k$ among the observations at risk, the
probability that it is $i_k$ is

$$
\frac{h(\tau_k\mid x_{i_k})}{\sum_{j\in R_k} h(\tau_k\mid x_j)}
= \frac{h_0(\tau_k) w_{i_k}}{h_0(\tau_k)\sum_{j\in R_k} w_j}
= \frac{w_{i_k}}{S^{(0)}_k}. \tag{2.2}
$$

$h_0$ cancels. Cox's partial likelihood is the product of these conditional
probabilities over the event times, and its logarithm is

$$
\ell(\beta) = \sum_{k=1}^K \Big( \eta_{i_k} - \log S^{(0)}_k \Big). \tag{2.3}
$$

Censored observations contribute only through the risk sets.

### 2.3 Tied event times: Breslow's approximation

With continuous time, ties have probability zero; in practice times are rounded
(days, months), so several events can share a $\tau_k$. The exact discrete
likelihood sums over all orderings of the tied events and is combinatorial.
Breslow (1974) treats each of the $d_k$ tied events as if it faced the full risk
set $R_k$:

$$
\ell_{\mathrm{B}}(\beta) = \sum_{k=1}^K \Big( \sum_{i\in D_k}\eta_i - d_k \log S^{(0)}_k \Big). \tag{2.4}
$$

### 2.4 Tied event times: Efron's approximation

If the $d_k$ tied events had happened one after the other in continuous time, the
risk set would lose one of them after each failure. Since we do not know which,
Efron (1977) removes on average a fraction $r/d_k$ of each tied observation's
risk before the $(r+1)$-th failure, $r = 0,\dots,d_k-1$. With

$$
c_{kr} = \frac{r}{d_k}, \qquad
\phi_{kr} = S^{(0)}_k - c_{kr}\, T^{(0)}_k, \tag{2.5}
$$

the Efron log partial likelihood is

$$
\ell_{\mathrm{E}}(\beta) = \sum_{k=1}^K \Big( \sum_{i\in D_k}\eta_i - \sum_{r=0}^{d_k-1} \log \phi_{kr} \Big). \tag{2.6}
$$

**A unified form.** Breslow is (2.6) with $c_{kr} = 0$ for all $r$, because then
$\phi_{kr} = S^{(0)}_k$ and the inner sum is $d_k \log S^{(0)}_k$. The code therefore
implements one set of formulas, parametrised by

$$
c_{kr} = \begin{cases} 0 & \text{Breslow} \\ r/d_k & \text{Efron} \end{cases}
\qquad r = 0, \dots, d_k - 1. \tag{2.7}
$$

Both approximations coincide with (2.3) when there are no ties ($d_k=1$, $c_{k0}=0$).

**$\phi_{kr} > 0$.** Since $D_k\subseteq R_k$,

$$
\phi_{kr} = \sum_{j\in R_k\setminus D_k} w_j + (1 - c_{kr}) \sum_{j\in D_k} w_j, \tag{2.8}
$$

and $1 - c_{kr} \ge 1 - (d_k-1)/d_k = 1/d_k > 0$, so $\phi_{kr} > 0$ for every $\beta$.

## 3. Gradient and Hessian

### 3.1 Weighted means and covariances

Write (2.8) as $\phi_{kr} = \sum_{j\in R_k} v_{kr,j}\, w_j$ with
$v_{kr,j} = 1 - c_{kr}\mathbb{1}\{j\in D_k\} > 0$. Define the probability distribution
$\pi_{kr}$ on $R_k$ with $\pi_{kr}(j) = v_{kr,j} w_j / \phi_{kr}$, its mean and covariance

$$
m_{kr} = \frac{S^{(1)}_k - c_{kr} T^{(1)}_k}{\phi_{kr}} = \mathbb{E}_{\pi_{kr}}[x], \qquad
V_{kr} = \frac{S^{(2)}_k - c_{kr} T^{(2)}_k}{\phi_{kr}} - m_{kr} m_{kr}^\top = \operatorname{Cov}_{\pi_{kr}}[x]. \tag{3.1}
$$

### 3.2 Gradient

Since $\partial w_j / \partial\beta = w_j x_j$,

$$
\frac{\partial \phi_{kr}}{\partial \beta} = \sum_{j\in R_k} v_{kr,j}\, w_j x_j = S^{(1)}_k - c_{kr}T^{(1)}_k,
\qquad
\frac{\partial \log \phi_{kr}}{\partial \beta} = m_{kr}.
$$

Differentiating (2.6) term by term gives the score

$$
\nabla \ell(\beta) = \sum_{k=1}^K \Big( \sum_{i\in D_k} x_i - \sum_{r=0}^{d_k-1} m_{kr} \Big). \tag{3.2}
$$

For Breslow this is the familiar $\sum_k \big(\sum_{i\in D_k} x_i - d_k\, S^{(1)}_k/S^{(0)}_k\big)$.

### 3.3 Hessian

Differentiating $m_{kr} = \phi_{kr}^{-1}\sum_j v_{kr,j} w_j x_j$ with the quotient rule,

$$
\frac{\partial m_{kr}}{\partial \beta^\top}
= \frac{\sum_j v_{kr,j} w_j x_j x_j^\top}{\phi_{kr}} - \frac{\big(\sum_j v_{kr,j} w_j x_j\big)\big(\sum_j v_{kr,j} w_j x_j\big)^\top}{\phi_{kr}^2}
= V_{kr},
$$

hence

$$
\nabla^2 \ell(\beta) = -\sum_{k=1}^K \sum_{r=0}^{d_k-1} V_{kr}
= -\sum_{k,r}\left( \frac{S^{(2)}_k - c_{kr} T^{(2)}_k}{\phi_{kr}} - m_{kr} m_{kr}^\top \right). \tag{3.3}
$$

**Concavity.** Each $V_{kr}$ is a covariance matrix, hence positive semidefinite,
so $\nabla^2\ell \preceq 0$ and $\ell$ is concave for both tie methods. Equivalently,
$\log\phi_{kr} = \log\sum_j \exp(\eta_j + \log v_{kr,j})$ is a log-sum-exp of affine
functions of $\beta$ (convex) and $\sum_{i\in D_k}\eta_i$ is linear.

**Strict concavity.** $u^\top \nabla^2\ell\, u = -\sum_{k,r}\operatorname{Var}_{\pi_{kr}}(u^\top x)$,
which vanishes iff $u^\top x_j$ is constant on every risk set that contains an
event. In particular a column of $X$ that is constant (an intercept) makes $\ell$
flat in that direction; otherwise, with enough events, $\ell$ is strictly concave.

**Diagonal of the Hessian.** Coordinate descent (Section 7) needs only

$$
\big[\nabla^2\ell(\beta)\big]_{jj} = -\sum_{k,r}\left( \frac{S^{(2)}_{k,jj} - c_{kr} T^{(2)}_{k,jj}}{\phi_{kr}} - m_{kr,j}^2 \right). \tag{3.4}
$$

### 3.4 Existence of the maximiser (separation)

$\ell$ is concave but need not have a maximiser. If there is $u\ne 0$ with
$u^\top x_i \ge u^\top x_j$ for every event $i$ and every $j$ in its risk set, then
along $\beta + s u$ the derivative of the $k$-th term of (2.6) is
$\sum_{i\in D_k}u^\top x_i - \sum_r \mathbb{E}_{\pi_{kr}}[u^\top x] \ge 0$, because every
$u^\top x_i$, $i\in D_k$, dominates every value of $u^\top x$ on $R_k$. So $\ell$ is
non-decreasing along $u$; it is also bounded above (each term $\eta_i - \log\phi_{kr}
\le -\log v_{kr,i} \le \log d_k$), so if it is strictly increasing somewhere its
supremum is approached only as $s\to\infty$ and the estimate diverges (monotone
likelihood; Bryson & Johnson, 1981). Conversely, if every $u\ne0$ has some event
$i$ and $j\in R_{k(i)}$ with $u^\top(x_i - x_j) < 0$, then, using
$\phi_{kr}\ge v_{kr,j}w_j$, that event's term is at most
$s\,u^\top(x_i-x_j) + \text{const}\to-\infty$ while all other terms stay bounded
above: $\ell\to-\infty$ along every ray and, $\ell$ being continuous and concave, a
maximiser exists. Writing $\Delta_{ij} = x_i - x_j$, the existence of $u$
is the linear feasibility problem

$$
\max_{u \in [-1,1]^p}\ \sum_{(i,j)} \Delta_{ij}^\top u
\quad\text{s.t.}\quad \Delta_{ij}^\top u \ge 0\ \ \forall\, i \text{ event},\ j\in R_{k(i)}, \tag{3.5}
$$

over all event/risk-set pairs; separation holds iff the optimum is strictly
positive (then some pair is strictly ordered, so $\ell$ strictly increases along
$u$ somewhere). It has $O(n^2)$ constraints, so SurvOpt solves it only on demand,
as a diagnostic.

A ridge penalty $\tfrac{\lambda}{2}\lVert\beta\rVert^2$, $\lambda>0$, makes the penalised
objective coercive and strongly concave, so a unique maximiser always exists.

## 4. A per-observation form of the derivatives

Formulas (3.2)–(3.3) sum over event times; evaluating $S^{(2)}_k$ for every $k$
would cost $O(np^2)$ *per event time*. Exchanging the order of summation removes
this cost.

### 4.1 The weights $a_i$

Using $v_{kr,j} = 1 - c_{kr}\mathbb{1}\{j\in D_k\}$,

$$
\sum_{r} m_{kr}
= \sum_{r} \frac{1}{\phi_{kr}} \sum_{j\in R_k} v_{kr,j} w_j x_j
= \sum_{j\in R_k} w_j x_j \Big( A_k - \mathbb{1}\{j\in D_k\}\, C_k \Big),
$$

with the per-event-time constants

$$
A_k = \sum_{r=0}^{d_k-1}\frac{1}{\phi_{kr}}, \qquad
C_k = \sum_{r=0}^{d_k-1}\frac{c_{kr}}{\phi_{kr}}. \tag{4.1}
$$

(For Breslow, $A_k = d_k / S^{(0)}_k$ and $C_k = 0$.) Summing over $k$, and using
$j\in R_k \iff \tau_k \le y_j$ and $j \in D_k \iff (\delta_j = 1,\ k = k(j))$,

$$
\sum_{k}\sum_{r} m_{kr} = \sum_{j=1}^n w_j a_j x_j,
\qquad
a_j = \sum_{k:\ \tau_k \le y_j} A_k \;-\; \delta_j\, C_{k(j)}. \tag{4.2}
$$

### 4.2 Gradient and Hessian in matrix form

Since $\sum_k\sum_{i\in D_k}x_i = X^\top\delta$, (3.2) becomes

$$
\nabla\ell(\beta) = X^\top\big(\delta - w\odot a\big). \tag{4.3}
$$

The vector $\delta - w\odot a$ is the gradient of $\ell$ with respect to $\eta$ for
fixed weights $a$; for Breslow it is the vector of **martingale residuals**
$\delta_i - \hat\Lambda_0(y_i) e^{\eta_i}$ (compare Section 9).

Applying the same exchange to the first term of (3.3), and keeping the outer
products,

$$
\nabla^2\ell(\beta) = -X^\top \operatorname{diag}(w\odot a)\, X \;+\; M^\top M, \tag{4.4}
$$

where $M$ stacks the row vectors $m_{kr}^\top$ for all $(k, r)$; it has
$\sum_k d_k = $ (number of events) rows. Its diagonal is

$$
\big[\nabla^2\ell\big]_{jj} = -\sum_i w_i a_i x_{ij}^2 + \sum_{k,r} m_{kr,j}^2. \tag{4.5}
$$

Cost: once the $a_i$ and $m_{kr}$ are known, (4.3) is $O(np)$ and (4.4) is
$O(np^2)$, independent of the number of event times.

### 4.3 Log-likelihood

Equation (2.6) needs only $\phi_{kr}$:

$$
\ell(\beta) = \delta^\top\eta - \sum_{k,r}\log\phi_{kr}. \tag{4.6}
$$

### 4.4 Numerical stability

$w_i = e^{\eta_i}$ overflows for $\eta_i \gtrsim 709$. With $s = \max_i \eta_i$ and
$\tilde w_i = e^{\eta_i - s} \in (0, 1]$, all of $S^{(\cdot)}_k$, $T^{(\cdot)}_k$ and $\phi_{kr}$
scale by $e^{-s}$, so

$$
\log\phi_{kr} = \log\tilde\phi_{kr} + s, \qquad
\ell = \delta^\top\eta - \sum_{k,r}\log\tilde\phi_{kr} - s\sum_k d_k, \tag{4.7}
$$

while $m_{kr}$ and $w_i a_i$ are invariant (numerator and denominator both scale by
$e^{-s}$). The code always works with the shifted weights.

## 5. The O(n log n) risk-set algorithm

The only non-trivial quantities are the risk-set sums $S^{(0)}_k$, $S^{(1)}_k$ and
the prefix sums $\sum_{k:\tau_k\le y_j} A_k$.

**Step 1 (once per data set, $O(n\log n)$).** Sort the observations by $y$ in
increasing order with a stable sort, giving a permutation $o$. Mark the start of
each block of equal times. For each distinct event time $\tau_k$ record
`start[k]` $=$ the first sorted position whose time equals $\tau_k$.

*Invariant.* In sorted order, $R_k = \{o_{\text{start}[k]}, \dots, o_{n-1}\}$:
everyone whose time is $\ge\tau_k$ is at or after the first position with time
$\tau_k$, and everyone before it has a strictly smaller time. This is why ties in
$y$ (events and censorings alike) must be grouped by *block start*, not by
individual position.

**Step 2 (per evaluation, $O(n)$ for scalars, $O(np)$ for vectors).** Compute the
reverse cumulative sum $\mathrm{rc}_q = \sum_{q'\ge q} \tilde w_{o_{q'}}$ over sorted
positions; then $S^{(0)}_k = \mathrm{rc}_{\text{start}[k]}$. Likewise for
$\tilde w_i x_i$ (a $n\times p$ reverse cumsum) to get $S^{(1)}_k$. $T^{(0)}_k$,
$T^{(1)}_k$ are group sums over $D_k$ (`np.add.reduceat` or `bincount`).

**Step 3 ($O(\#\text{events})$).** Form $\phi_{kr}$ for $r=0..d_k-1$ by repeating
each group's values $d_k$ times (vectorised; the total length is the number of
events), then $A_k$, $C_k$ by group sums.

**Step 4 ($O(n)$).** $\sum_{k:\tau_k\le y_j}A_k$ is a prefix sum of $A$ evaluated
at the number of event times $\le y_j$, which is `searchsorted(event_times, y_j, side="right")`,
computed once in Step 1.

The total cost is $O(n\log n)$ once plus $O(np)$ per gradient and $O(np^2)$ per
Hessian. The naive algorithm — for each event time, scan all $n$ observations to
build $R_k$ — is $O(nK)\subseteq O(n^2)$ and is kept in `tests/oracles.py` as the
reference the fast version is tested against.

*Rounding.* Reverse cumulative sums of positive terms have relative error
$O(n\varepsilon)$ in the worst case. The shift of (4.7) keeps all terms $\le 1$, so
large weights do not swamp small risk sets at late times more than they must;
tests compare to the oracle at relative tolerance $10^{-10}$.

## 6. Newton–Raphson with ridge penalty and backtracking

### 6.1 Objective

For $\lambda \ge 0$ SurvOpt minimises

$$
f(\beta) = -\ell(\beta) + \frac{\lambda}{2}\lVert\beta\rVert_2^2, \qquad
\nabla f = -\nabla\ell + \lambda\beta, \qquad
\nabla^2 f = -\nabla^2\ell + \lambda I \succeq 0. \tag{6.1}
$$

(lifelines' `penalizer = c` on standardised covariates corresponds to
$\lambda = n c$; scikit-survival's `CoxPHSurvivalAnalysis(alpha=a)` to $\lambda = a$.)

### 6.2 Damped Newton

At iterate $\beta_t$ the Newton direction solves $\nabla^2 f(\beta_t)\, d_t = -\nabla f(\beta_t)$
(Cholesky factorisation; if it fails the Hessian is singular and the fit stops
with a clear error). The **Newton decrement**

$$
\lambda_N(\beta_t)^2 = -\nabla f(\beta_t)^\top d_t = \nabla f^\top [\nabla^2 f]^{-1}\nabla f \tag{6.2}
$$

is affine invariant; $\lambda_N^2/2$ estimates $f(\beta_t) - \inf f$ near the
optimum (Boyd & Vandenberghe, 2004, §9.5). Backtracking (Armijo) chooses
$t = \rho^m$, the largest power of $\rho \in (0,1)$ with

$$
f(\beta_t + t d_t) \le f(\beta_t) + \sigma\, t\, \nabla f(\beta_t)^\top d_t, \qquad \sigma\in(0, 1/2). \tag{6.3}
$$

SurvOpt uses $\sigma = 10^{-4}$, $\rho = 1/2$, and stops when $\lambda_N^2/2 \le \varepsilon$
(default $10^{-10}$, in the units of $f$, i.e. log-likelihood units) — or, as a
second safeguard, when $\lVert\nabla f\rVert_\infty \le \varepsilon_g$.

### 6.3 Why convergence is quadratic

$f$ is $C^\infty$, so its Hessian is Lipschitz on bounded sets. If the optimum
$\beta^\star$ exists and $\nabla^2 f(\beta^\star) \succ 0$, the classical analysis
(Boyd & Vandenberghe, §9.5.3) gives a damped phase followed by a phase where
$t = 1$ is accepted and

$$
\lVert\beta_{t+1} - \beta^\star\rVert \le \frac{L}{2 m}\lVert \beta_t - \beta^\star\rVert^2, \tag{6.4}
$$

with $m$ the smallest eigenvalue of $\nabla^2 f$ and $L$ the Hessian's Lipschitz
constant near $\beta^\star$. Consequently $\log(f(\beta_t) - f^\star)$ roughly
doubles in magnitude each iteration; the experiment
`scripts/convergence.py` plots this.

### 6.4 Standard errors

For $\lambda = 0$ the observed information is $\mathcal{I}(\hat\beta) = -\nabla^2\ell(\hat\beta)$
and $\widehat{\operatorname{Var}}(\hat\beta) = \mathcal{I}^{-1}$; Wald intervals are
$\hat\beta_j \pm z_{1-\alpha/2}\,\mathrm{se}_j$. For $\lambda > 0$ SurvOpt reports, like
lifelines, $(\nabla^2 f)^{-1} = (\mathcal{I} + \lambda I)^{-1}$. This is a convenient
summary of curvature, **not** a valid sampling variance of a biased estimator;
the documentation and README say so.

### 6.5 Detecting separation

Under separation (Section 3.4) the Newton iterates move off to infinity along $u$,
the likelihood creeps up to its supremum and the iteration "converges" only in
the sense that the gradient becomes tiny. Along the separating direction $u$ the
log-likelihood behaves like $\text{const} - c\,e^{-s}$, whose Newton step is a
constant $+1$ in $s$: the decrement shrinks only by a constant factor per
iteration (linear convergence), whereas near a finite optimum with
$\nabla^2 f(\beta^\star)\succ0$ the ratio $\lambda_N(\beta_{t+1})^2/\lambda_N(\beta_t)^2$ tends to
zero (§6.3). SurvOpt therefore flags `status = "separation_suspected"` when

* the spread of the linear predictor $\max_i\eta_i - \min_i\eta_i$ exceeds a
  threshold (default 30, i.e. fitted hazard ratios beyond $e^{30}\approx 10^{13}$
  between two observations), or
* the stopping rule was met after at least three consecutive iterations in the
  local phase ($\lambda_N^2 < 10^{-2}$) whose decrement ratio was $\ge 10^{-2}$
  (a linear tail).

Both criteria are invariant to rescaling the covariates. The LP (3.5) gives a
certificate on demand.

## 7. The elastic-net objective, KKT conditions and coordinate descent

### 7.1 Objective

Following glmnet (Simon et al., 2011) and scikit-survival's `CoxnetSurvivalAnalysis`,
for $\lambda > 0$ and $\alpha\in(0,1]$ (`l1_ratio`) SurvOpt minimises

$$
F_\lambda(\beta) = \underbrace{-\frac{1}{n}\ell(\beta) + \frac{\lambda(1-\alpha)}{2}\lVert\beta\rVert_2^2}_{g(\beta)\ \text{(smooth, convex)}}
\;+\; \underbrace{\lambda\alpha\lVert\beta\rVert_1}_{\text{non-smooth, convex}}. \tag{7.1}
$$

The factor $1/n$ makes $\lambda$ comparable across sample sizes. scikit-survival
uses Breslow's ties in Coxnet; SurvOpt supports both.

### 7.2 Optimality (KKT) conditions

$F_\lambda$ is convex, so $\hat\beta$ is a minimiser iff $0 \in \partial F_\lambda(\hat\beta)$.
With $\partial|\beta_j| = \{\operatorname{sign}\beta_j\}$ if $\beta_j\ne 0$ and $[-1, 1]$ if $\beta_j=0$,
and the *scaled score* $s_j(\beta) = \frac{1}{n}\big[\nabla\ell(\beta)\big]_j$:

$$
\begin{aligned}
\hat\beta_j \ne 0:&\quad s_j(\hat\beta) - \lambda(1-\alpha)\hat\beta_j = \lambda\alpha\,\operatorname{sign}(\hat\beta_j),\\
\hat\beta_j = 0:&\quad \lvert s_j(\hat\beta)\rvert \le \lambda\alpha.
\end{aligned} \tag{7.2}
$$

The code measures the violation

$$
\kappa_j = \begin{cases}
\lvert s_j - \lambda(1-\alpha)\hat\beta_j - \lambda\alpha\operatorname{sign}\hat\beta_j\rvert & \hat\beta_j\ne0\\
\max\big(0,\ \lvert s_j\rvert - \lambda\alpha\big) & \hat\beta_j=0
\end{cases} \tag{7.3}
$$

and the tests require $\max_j\kappa_j \le$ a stated tolerance at every $\lambda$.

**Smallest $\lambda$ with $\hat\beta = 0$.** By (7.2) at $\beta = 0$,

$$
\lambda_{\max} = \frac{\max_j \lvert s_j(0)\rvert}{\alpha} = \frac{\lVert X^\top(\delta - a(0))\rVert_\infty}{n\alpha}, \tag{7.4}
$$

where $a(0)$ is (4.2) with all $w_i = 1$. The path uses $\lambda_\ell$ log-spaced
from $\lambda_{\max}$ down to $\lambda_{\max}\cdot$`lambda_min_ratio`.

### 7.3 Coordinate update: one-dimensional proximal Newton

Coordinate descent cycles through $j = 1..p$, changing only $\beta_j$. The
1-D restriction $g_j(z) = g(\beta + (z-\beta_j)e_j)$ is smooth and convex, with

$$
g_j'(\beta_j) = -s_j(\beta) + \lambda(1-\alpha)\beta_j, \qquad
h_j := g_j''(\beta_j) = -\frac{1}{n}\big[\nabla^2\ell(\beta)\big]_{jj} + \lambda(1-\alpha), \tag{7.5}
$$

where $[\nabla^2\ell]_{jj}$ is (4.5). Replacing $g_j$ by its second-order model and
keeping the $\ell_1$ term exactly gives

$$
z^+ = \arg\min_z\ g_j'(\beta_j)(z-\beta_j) + \tfrac{h_j}{2}(z-\beta_j)^2 + \lambda\alpha\lvert z\rvert
= \frac{\mathcal{S}\big(h_j\beta_j - g_j'(\beta_j),\ \lambda\alpha\big)}{h_j}, \tag{7.6}
$$

with the soft-threshold operator $\mathcal{S}(u, \gamma) = \operatorname{sign}(u)\max(|u|-\gamma, 0)$.

*Derivation of (7.6).* The model is $\tfrac{h_j}{2}\big(z - (\beta_j - g_j'/h_j)\big)^2 + \lambda\alpha|z| + \text{const}$,
whose minimiser is the proximal operator of $(\lambda\alpha/h_j)|\cdot|$ at
$\beta_j - g_j'/h_j$, i.e. $\mathcal{S}(\beta_j - g_j'/h_j, \lambda\alpha/h_j) = \mathcal{S}(h_j\beta_j - g_j', \lambda\alpha)/h_j$.

Unlike least squares, $g_j$ is not quadratic, so the full step $d = z^+ - \beta_j$
need not decrease $F_\lambda$. SurvOpt therefore uses the coordinate gradient
descent method of Tseng & Yun (2009): with

$$
\Delta_j = g_j'(\beta_j)\, d + \lambda\alpha\big(\lvert\beta_j + d\rvert - \lvert\beta_j\rvert\big), \tag{7.7}
$$

it accepts the step $t d$ with the largest $t\in\{1, \tfrac12, \tfrac14, \dots\}$ such that

$$
F_\lambda(\beta + t d e_j) \le F_\lambda(\beta) + \sigma t \Delta_j. \tag{7.8}
$$

**Claim: $\Delta_j \le -h_j d^2 \le 0$, so (7.8) forces monotone decrease.**
$z^+$ minimises $\psi(z) = g_j'(z-\beta_j) + \tfrac{h_j}{2}(z-\beta_j)^2 + \lambda\alpha|z|$,
which is $h_j$-strongly convex, so $\psi(\beta_j) \ge \psi(z^+) + \tfrac{h_j}{2}d^2$.
Since $\psi(\beta_j) = \lambda\alpha|\beta_j|$, this reads
$\lambda\alpha|\beta_j| \ge g_j' d + \tfrac{h_j}{2}d^2 + \lambda\alpha|\beta_j+d| + \tfrac{h_j}{2}d^2$, i.e. $\Delta_j \le -h_j d^2$. $\square$

A finite number of halvings satisfies (7.8). For $t\in(0,1]$, convexity of
$|\cdot|$ gives $|\beta_j + td| - |\beta_j| \le t(|\beta_j+d|-|\beta_j|)$, and
Taylor's theorem gives $g_j(\beta_j+td) \le g_j(\beta_j) + t g_j' d + \tfrac{L}{2}t^2d^2$
with $L$ the maximum of $g_j''$ on the segment. Hence
$F_\lambda(\beta+tde_j) - F_\lambda(\beta) \le t\Delta_j + \tfrac{L}{2}t^2d^2$, which is
$\le\sigma t\Delta_j$ as soon as $t \le 2(1-\sigma)h_j/L$ (using $-\Delta_j\ge h_jd^2$); and if $d=0$ then $\beta_j$ already satisfies its
coordinate-wise KKT condition. If $h_j = 0$ (possible only when $\lambda(1-\alpha)=0$
and $x_j$ is constant on every risk set), $\beta_j$ does not affect $\ell$ and is set to $0$.

*Cost.* After each accepted update $\eta \leftarrow \eta + t d\,x_j$ and the
weights $a$, $w$ are refreshed in $O(n)$; $g_j'$ is an $O(n)$ dot product and
$h_j$ needs the reverse cumsums of $w x_j$ and $w x_j^2$, also $O(n)$. A full
cycle over the active set $\mathcal{A}$ costs $O(n\lvert\mathcal{A}\rvert)$ plus line-search
evaluations of (4.6), $O(n)$ each.

*Stopping rule.* A sweep ends the inner loop when
$\max_j h_j\lvert\Delta\beta_j\rvert \le \varepsilon$: $h_j\lvert\Delta\beta_j\rvert$ is, to
first order, the change of coordinate $j$'s scaled score caused by its own update,
i.e. the size of the KKT violation (7.3) that the update removed. Then KKT is
checked on all coordinates (Section 8).

*Rounding floor.* $F_\lambda$ is computed to a relative accuracy of about
$\epsilon_{\text{mach}}$. A KKT violation $\kappa$ on coordinate $j$ corresponds to a
predicted decrease $\lvert\Delta_j\rvert\approx\kappa^2/h_j$, which (7.8) can only
confirm if it exceeds the rounding level of $F_\lambda$; this would cap the
attainable KKT accuracy at $\kappa\approx\sqrt{\epsilon_{\text{mach}}\lvert F\rvert h_j}\approx10^{-8}$.
SurvOpt therefore accepts the full step without the test (7.8) when
$-\Delta_j \le 100\,\epsilon_{\text{mach}}(1+\lvert F_\lambda\rvert)$: at that point the
one-dimensional convex problem is resolved to rounding precision and the Newton
step cannot increase $F_\lambda$ by more than rounding.

### 7.4 Path and warm starts

The solution path $\lambda\mapsto\hat\beta(\lambda)$ is continuous (strong
convexity when $\alpha<1$; generically when $\alpha=1$). Starting coordinate
descent at $\lambda_\ell$ from $\hat\beta(\lambda_{\ell-1})$ (warm start) therefore
needs only a few cycles.

## 8. Screening: the sequential strong rule

Let $\lambda_{\ell-1} > \lambda_\ell$ be consecutive path values. Tibshirani et al.
(2012) assume the scaled score is a slowly varying function of $\lambda$ along the
path, $\lvert s_j(\hat\beta(\lambda)) - s_j(\hat\beta(\lambda'))\rvert \le \alpha\lvert\lambda-\lambda'\rvert$
("unit slope" bound, in our scaling). Then, if

$$
\lvert s_j(\hat\beta(\lambda_{\ell-1}))\rvert < \alpha\,(2\lambda_\ell - \lambda_{\ell-1}), \tag{8.1}
$$

we get $\lvert s_j(\hat\beta(\lambda_\ell))\rvert < \alpha(2\lambda_\ell - \lambda_{\ell-1}) + \alpha(\lambda_{\ell-1}-\lambda_\ell) = \alpha\lambda_\ell$,
which by (7.2) means $\hat\beta_j(\lambda_\ell) = 0$, so coordinate $j$ can be discarded.

The unit-slope bound can fail, so the rule is **not safe**. SurvOpt therefore:

1. solves (7.1) on the strong set $\mathcal{E} = \{j : (8.1) \text{ fails}\} \cup \{j : \hat\beta_j(\lambda_{\ell-1})\ne0\}$;
2. computes the full score $s(\hat\beta)$ ($O(np)$) and checks (7.2) for every discarded $j$;
3. adds every violator to $\mathcal{E}$, re-solves, and repeats until there are no violations.

Every violation found in step 2 is counted and reported (`n_strong_violations`),
so "zero undetected violations" is exactly the statement that the final KKT
check of step 2 passes at every $\lambda$, which the tests assert.

## 9. The Breslow estimator of the baseline hazard

Given $\hat\beta$, the profile maximum-likelihood estimator of the cumulative
baseline hazard $\Lambda_0(t) = \int_0^t h_0$ that puts mass only at event times
(Breslow, 1972) is found by maximising the full log-likelihood over the jumps
$\lambda_k = \Delta\Lambda_0(\tau_k)$:

$$
\sum_k \Big(d_k\log\lambda_k + \sum_{i\in D_k}\eta_i\Big) - \sum_{i=1}^n w_i\sum_{k:\tau_k\le y_i}\lambda_k
= \sum_k \Big(d_k\log\lambda_k - \lambda_k S^{(0)}_k\Big) + \text{const},
$$

since $\sum_i w_i\mathbb{1}\{\tau_k\le y_i\} = S^{(0)}_k$. Setting the derivative in
$\lambda_k$ to zero gives $\hat\lambda_k = d_k/S^{(0)}_k(\hat\beta)$ and

$$
\hat\Lambda_0(t) = \sum_{k:\ \tau_k\le t}\frac{d_k}{S^{(0)}_k(\hat\beta)}, \qquad
\hat S(t\mid x) = \exp\!\big(-\hat\Lambda_0(t)\, e^{x^\top\hat\beta}\big). \tag{9.1}
$$

This is the same estimator whichever tie method was used to fit $\hat\beta$
(lifelines and scikit-survival do the same). $\hat\Lambda_0$ is the cumulative
hazard at $x = 0$; libraries that centre covariates (lifelines) report it at
$x = \bar x$, i.e. $\hat\Lambda_0(t)e^{\bar x^\top\hat\beta}$. Survival predictions
$\hat S(t\mid x)$ are identical. $\hat\Lambda_0$ is a right-continuous step function;
beyond the last event time it stays constant. (lifelines' `predict_survival_function`
interpolates $\hat\Lambda_0$ linearly between event times; SurvOpt and scikit-survival
do not, so predictions agree exactly only at event times.)

*Implementation.* With shifted weights $e^{\eta_i - s}$, $s=\max_i\eta_i$, the jumps
$d_k/\tilde S^{(0)}_k$ are those of a reference subject with $\eta = s$ (cf. 4.7). SurvOpt
stores them and evaluates $\hat\Lambda_0(t)e^{\eta} = \tilde\Lambda(t)\,e^{\eta - s}$ as
$\exp(\eta - s + \log\tilde\Lambda(t))$, which neither overflows nor underflows.

## 10. Evaluation metrics

Throughout, "risk score" means $\hat\eta = x^\top\hat\beta$ (higher = earlier
predicted failure). The conventions match scikit-survival exactly.

### 10.1 Kaplan–Meier and the censoring distribution

At distinct observed times $u_1 < \dots < u_L$ with $e_l$ events and $n_l$ at risk,

$$
\hat S_{\mathrm{KM}}(t) = \prod_{l:\ u_l\le t}\Big(1 - \frac{e_l}{n_l}\Big). \tag{10.1}
$$

The censoring survivor function $G(t) = P(C > t)$ is estimated by the "reverse"
Kaplan–Meier $\hat G$, which swaps the roles of events and censorings. With ties
between an event and a censoring at the same time, the event is taken to happen
first, so at $u_l$ the number at risk for censoring is $n_l - e_l$ and the number
of "events" is the number $c_l$ censored at $u_l$:

$$
\hat G(t) = \prod_{l:\ u_l\le t}\Big(1 - \frac{c_l}{n_l - e_l}\Big). \tag{10.2}
$$

$\hat G$ is always estimated on the **training** data and evaluated at test times,
as a right-continuous step function.

### 10.2 Harrell's concordance index

A pair $(i, j)$ is *comparable* if $\delta_i = 1$ and either $y_i < y_j$, or
$y_i = y_j$ with $\delta_j = 0$ (the censored one is still at risk). It is
concordant if $\hat\eta_i > \hat\eta_j$; a tie in risk ($|\hat\eta_i-\hat\eta_j|\le 10^{-8}$)
counts $1/2$:

$$
C_H = \frac{\sum_{(i,j)\ \text{comparable}}\Big(\mathbb{1}\{\hat\eta_i > \hat\eta_j\} + \tfrac12\mathbb{1}\{\hat\eta_i \approx \hat\eta_j\}\Big)}{\#\{\text{comparable pairs}\}}. \tag{10.3}
$$

Pairs of tied event times are not comparable. $C_H$ depends on the censoring
distribution (Uno et al., 2011). If there are no comparable pairs the index is
undefined: SurvOpt raises an error (scikit-survival returns NaN or raises,
depending on the case).

### 10.3 Uno's concordance index

Uno et al. (2011) weight each comparable pair by $\hat G(y_i)^{-2}$ and truncate at
a time $\tau$ (only $i$ with $y_i < \tau$ contribute):

$$
C_U(\tau) = \frac{\sum_{(i,j)\ \text{comparable},\ y_i<\tau} \hat G(y_i)^{-2}\Big(\mathbb{1}\{\hat\eta_i > \hat\eta_j\} + \tfrac12\mathbb{1}\{\hat\eta_i\approx\hat\eta_j\}\Big)}{\sum_{(i,j)\ \text{comparable},\ y_i<\tau}\hat G(y_i)^{-2}}. \tag{10.4}
$$

Under independent censoring it is a consistent estimator of
$P(\hat\eta_1 > \hat\eta_2 \mid T_1 < T_2,\ T_1 < \tau)$, which does not depend on the
censoring distribution.

### 10.4 Cumulative/dynamic time-dependent AUC

At time $t$, *cases* are $\{i: y_i\le t, \delta_i = 1\}$, weighted by $\omega_i = 1/\hat G(y_i)$,
and *controls* are $\{j : y_j > t\}$ (Uno et al., 2007; Hung & Chiang, 2010):

$$
\mathrm{AUC}(t) = \frac{\sum_{i\ \text{case}}\sum_{j\ \text{control}}\omega_i\Big(\mathbb{1}\{\hat\eta_i>\hat\eta_j\} + \tfrac12\mathbb{1}\{\hat\eta_i\approx\hat\eta_j\}\Big)}{\big(\sum_{i\ \text{case}}\omega_i\big)\cdot\#\{\text{controls}\}}. \tag{10.5}
$$

This is the area under the empirical ROC curve built from the weighted true- and
false-positive rates; the $\tfrac12$ for ties is the trapezoid over a diagonal
segment. Over several times, the summary is $\overline{\mathrm{AUC}} = \sum_m \mathrm{AUC}(t_m)\,[\hat S(t_{m-1}) - \hat S(t_m)] / [1 - \hat S(t_M)]$
with $\hat S$ the Kaplan–Meier estimate on the test data and $\hat S(t_0) = 1$.

### 10.5 Brier score and integrated Brier score

With predicted survival $\hat S(t\mid x_i)$, the inverse-probability-of-censoring
weighted Brier score (Graf et al., 1999) is

$$
\mathrm{BS}(t) = \frac{1}{n}\sum_{i=1}^n\left[
\frac{\hat S(t\mid x_i)^2\ \mathbb{1}\{y_i\le t,\ \delta_i=1\}}{\hat G(y_i)}
+ \frac{\big(1-\hat S(t\mid x_i)\big)^2\ \mathbb{1}\{y_i > t\}}{\hat G(t)}\right]. \tag{10.6}
$$

Observations censored before $t$ get weight $0$; their mass is redistributed to
others by the weights. The integrated Brier score over a grid $t_1<\dots<t_M$
uses the trapezoid rule:

$$
\mathrm{IBS} = \frac{1}{t_M - t_1}\sum_{m=1}^{M-1}\frac{\mathrm{BS}(t_m)+\mathrm{BS}(t_{m+1})}{2}(t_{m+1}-t_m). \tag{10.7}
$$

### 10.6 Calibration at a fixed horizon

At a horizon $t_0$, sort test observations by predicted risk $1-\hat S(t_0\mid x_i)$
and split them into $G$ groups of (almost) equal size. For each group compare
the mean predicted risk with the observed risk $1 - \hat S_{\mathrm{KM}}(t_0)$ of
the Kaplan–Meier estimate computed within the group (which accounts for
censoring). The calibration plot shows observed versus predicted; a summary is
the mean absolute difference over groups.

## 11. Scaled Schoenfeld residuals and the proportional-hazards test

For an event $i$ at $\tau_k$, the Schoenfeld residual (Schoenfeld, 1982) is the
difference between its covariates and their expected value under the model at
that time. With Efron's ties the expectation is averaged over the $d_k$
fractional risk sets:

$$
r_i = x_i - \frac{1}{d_k}\sum_{r=0}^{d_k-1} m_{kr}, \qquad i\in D_k. \tag{11.1}
$$

Summing over events recovers the score (3.2): $\sum_i r_i = \nabla\ell(\beta)$, so
at $\hat\beta$ (unpenalised) the residuals sum to zero. If the effect of covariate
$j$ varies in time as $\beta_j(t) = \beta_j + \theta_j g(t)$, Grambsch & Therneau
(1994) show $\mathbb{E}[r^\ast_{i}] \approx \beta(t_i)$ for the scaled residuals

$$
r^\ast_i = \hat\beta + D\,\widehat{\operatorname{Var}}(\hat\beta)\,r_i, \tag{11.2}
$$

where $D$ is the total number of events (this approximates the per-time
information $V_k$ by its average $\mathcal{I}/D$). Plotting $r^\ast_{ij}$ against
time shows $\beta_j(t)$. The score test of $\theta_j = 0$ for a chosen time
transform $g$ (SurvOpt and lifelines use $g$ = rank of the event time; R uses
$1-\hat S_{\mathrm{KM}}$) is

$$
T_j = \frac{\Big(\sum_{i\ \text{event}}(g_i - \bar g)\,(r^\ast_{ij} - \hat\beta_j)\Big)^2}{D\,\widehat{\operatorname{Var}}(\hat\beta)_{jj}\,\sum_{i\ \text{event}}(g_i-\bar g)^2}
\ \overset{H_0}{\approx}\ \chi^2_1, \tag{11.3}
$$

which is the statistic lifelines computes. A small p-value indicates evidence
against proportional hazards for that covariate; a large one is not proof of
proportionality (low power with few events).

## 12. Resampling

**Repeated stratified cross-validation.** The data are split into $K$ folds
stratified by the event indicator, so each fold has (almost) the same censoring
rate; this is repeated $R$ times with different seeds. All tuning (the elastic
net's $\lambda$) happens by an inner cross-validation on the training folds only.

**Choosing $\lambda$: cross-validated partial likelihood** (Verweij & van
Houwelingen, 1993). The partial likelihood of a small fold alone has tiny risk
sets and is a poor score. Instead, with $\hat\beta_{-k}(\lambda)$ fitted without
fold $k$ (inner folds of the outer training set),

$$
\mathrm{CVL}(\lambda) = \sum_{k=1}^{K}\Big[\ell\big(\hat\beta_{-k}(\lambda)\big) - \ell_{-k}\big(\hat\beta_{-k}(\lambda)\big)\Big], \tag{12.1}
$$

where $\ell$ is the log partial likelihood of all the (outer training) data and
$\ell_{-k}$ that of the data without fold $k$. Each bracket is the log-likelihood
contribution of fold $k$'s events, computed with the full risk sets. SurvOpt picks
$\hat\lambda = \arg\max_\lambda \mathrm{CVL}(\lambda)$ on a log-spaced grid and refits.

**Bootstrap percentile intervals.** For a fitted model and a held-out test set of
size $m$, draw $B$ resamples of the test set with replacement, recompute the
metric on each, and report the $2.5\%$ and $97.5\%$ quantiles. This captures
test-set sampling variability only, not the variability of the fit.
For the integrated Brier score the censoring weights $\hat G$ come from the
training data and are held fixed, so (10.6)–(10.7) is a mean of per-subject terms

$$
\mathrm{IBS} = \frac1m\sum_{i=1}^m b_i, \qquad b_i = \frac{1}{t_M-t_1}\int_{t_1}^{t_M}\Big[\tfrac{\hat S(t\mid x_i)^2\,\mathbb 1\{y_i\le t,\delta_i=1\}}{\hat G(y_i)} + \tfrac{(1-\hat S(t\mid x_i))^2\,\mathbb 1\{y_i>t\}}{\hat G(t)}\Big]dt \tag{12.2}
$$

(trapezoid rule), and a bootstrap resample just averages resampled $b_i$.

**Stability selection** (Meinshausen & Bühlmann, 2010). Draw $B$ subsamples of
size $\lfloor n/2\rfloor$ without replacement, fit the elastic-net path on each, and
record for each covariate the fraction of subsamples in which it is selected
(non-zero) at a fixed $\lambda$. Selection frequencies near 1 indicate stable
selection; they are a property of the method on these data, not evidence of a
clinical effect.

## References

* Breslow, N. (1972). Discussion of "Regression models and life-tables". *JRSS B* 34, 216–217.
* Breslow, N. (1974). Covariance analysis of censored survival data. *Biometrics* 30, 89–99.
* Boyd, S. & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
* Bryson, M. C. & Johnson, M. E. (1981). The incidence of monotone likelihood in the Cox model. *Technometrics* 23, 381–383.
* Cox, D. R. (1972). Regression models and life-tables. *JRSS B* 34, 187–220.
* Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *JASA* 72, 557–565.
* Graf, E., Schmoor, C., Sauerbrei, W. & Schumacher, M. (1999). Assessment and comparison of prognostic classification schemes for survival data. *Stat. Med.* 18, 2529–2545.
* Grambsch, P. M. & Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika* 81, 515–526.
* Harrell, F. E., Califf, R. M., Pryor, D. B., Lee, K. L. & Rosati, R. A. (1982). Evaluating the yield of medical tests. *JAMA* 247, 2543–2546.
* Hung, H. & Chiang, C.-T. (2010). Estimation methods for time-dependent AUC models with survival data. *Can. J. Stat.* 38, 8–26.
* Meinshausen, N. & Bühlmann, P. (2010). Stability selection. *JRSS B* 72, 417–473.
* Schoenfeld, D. (1982). Partial residuals for the proportional hazards regression model. *Biometrika* 69, 239–241.
* Simon, N., Friedman, J., Hastie, T. & Tibshirani, R. (2011). Regularization paths for Cox's proportional hazards model via coordinate descent. *J. Stat. Softw.* 39(5).
* Tibshirani, R., Bien, J., Friedman, J., Hastie, T., Simon, N., Taylor, J. & Tibshirani, R. J. (2012). Strong rules for discarding predictors in lasso-type problems. *JRSS B* 74, 245–266.
* Tseng, P. & Yun, S. (2009). A coordinate gradient descent method for nonsmooth separable minimization. *Math. Program.* 117, 387–423.
* Uno, H., Cai, T., Pencina, M. J., D'Agostino, R. B. & Wei, L. J. (2011). On the C-statistics for evaluating overall adequacy of risk prediction procedures with censored survival data. *Stat. Med.* 30, 1105–1117.
* Uno, H., Cai, T., Tian, L. & Wei, L. J. (2007). Evaluating prediction rules for t-year survivors with censored regression models. *JASA* 102, 527–537.
* Verweij, P. J. M. & van Houwelingen, H. C. (1993). Cross-validation in survival analysis. *Stat. Med.* 12, 2305–2314.
