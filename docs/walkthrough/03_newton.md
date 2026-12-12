# 3. Newton–Raphson (`survopt/newton.py`)

## What the module does

`fit_newton(X, time, event, ties, penalty)` finds the maximum partial-likelihood
estimate β̂ (or, with `penalty = λ > 0`, the ridge estimate) by minimising

f(β) = −ℓ(β) + (λ/2)‖β‖²   (`docs/math.md`, eq. 6.1).

Each iteration:

1. computes ∇f and ∇²f with `CoxState` (walkthrough 2);
2. solves ∇²f · d = −∇f with a Cholesky factorisation (fails loudly if ∇²f is not
   positive definite, e.g. for a constant column);
3. computes the squared **Newton decrement** λ² = −∇fᵀd (eq. 6.2), which
   estimates twice the remaining gap f(β) − f*; stops if λ²/2 ≤ `tol`;
4. backtracks t = 1, 1/2, 1/4, … until the Armijo condition
   f(β + t d) ≤ f(β) + 10⁻⁴ t ∇fᵀd holds (eq. 6.3), then moves.

It returns the coefficients, the log-likelihood, standard errors from the inverse
Hessian, a status and the full iteration history.

## Key invariant

Every accepted step strictly decreases f (Armijo), and near the optimum the full
step t = 1 is accepted and the decrement is roughly squared at each iteration
(quadratic convergence, math.md §6.3).

**Separation.** When a covariate combination perfectly orders the deaths (for
example, everyone with x = 1 dies before anyone with x = 0 leaves the study),
the maximum does not exist: ℓ keeps increasing as β → ∞ (math.md §3.4). Newton
then "converges" only linearly towards infinity. SurvOpt recognises this in two
scale-free ways — the linear predictor spreads by more than 30 (a hazard ratio
e³⁰), or the stopping rule is reached after a *linear* tail of decrements — and
returns `status = "separation_suspected"` with a warning instead of a misleading
estimate. `separation_certificate` proves separation exactly by solving the
linear programme (3.5). A ridge penalty always restores a finite solution.

## Worked example

The five patients of walkthrough 1, Efron ties, starting at β = 0
(`python scripts/walkthrough_example.py`):

| iteration | f(β) = −ℓ(β) | λ² | step |
|---|---|---|---|
| 0 | 3.6888794541 | 1.044e-01 | 1.0 |
| 1 | 3.6354402604 | 1.648e-04 | 1.0 |
| 2 | 3.6353577266 | 1.064e-09 | 1.0 |
| 3 | 3.6353577261 | 4.575e-20 | stop |

The decrement goes 10⁻¹ → 10⁻⁴ → 10⁻⁹ → 10⁻²⁰: the exponent roughly doubles at
each step, which is what quadratic convergence means. The estimate is
β̂ = 0.395448 with standard error 1.231599 — with five patients the data say
almost nothing, as they should.

On the real datasets, `python scripts/convergence.py` writes the same trace for
all five datasets to `results/convergence_newton.csv` and plots it in
`results/figures/convergence_newton.png`.

## Complexity

Per iteration: O(np²) for the Hessian, O(p³) for the Cholesky factorisation, and
O(np) per line-search trial. Newton needs 4–8 iterations on the datasets here.
For large p (hundreds or more) the O(p³) solve dominates and coordinate descent
(walkthrough 4) is the better tool.

## Tests that prove it

- `tests/test_newton.py::test_solution_satisfies_first_order_condition` — on all
  five datasets, both tie methods, with and without ridge: the decrement at the
  solution is ≤ 1e-9 and |∂f/∂β_j|·se_j ≤ 1e-5.
- `test_unpenalised_fit_matches_lifelines`, `test_ridge_fit_matches_lifelines` —
  coefficients and standard errors equal lifelines' (Efron ties) to relative
  1e-6 on all five datasets; the measured difference is about 1e-8.
- `test_fit_matches_scikit_survival` — Breslow and Efron, with and without ridge.
- `test_convergence_is_quadratic_near_the_optimum` — in the local phase
  d_{t+1} ≤ d_t² and full steps are accepted.
- `test_separation_is_detected_and_warned`, `test_separation_certificate_is_negative_on_regular_data`,
  `test_ridge_penalty_restores_a_finite_solution_under_separation`,
  `test_constant_column_gives_a_clear_error`.
