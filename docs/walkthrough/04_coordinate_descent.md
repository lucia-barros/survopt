# 4. Elastic net: coordinate descent and screening (`survopt/elasticnet.py`)

## What the module does

`elastic_net_path(X, time, event, l1_ratio=α, ...)` computes the solutions of

F_λ(β) = −ℓ(β)/n + λ(1−α)/2 ‖β‖² + λα‖β‖₁   (`docs/math.md`, eq. 7.1)

for a decreasing sequence of λ, from λ_max (where every coefficient is zero,
eq. 7.4) down to a small fraction of it. This is the same objective as
scikit-survival's `CoxnetSurvivalAnalysis` (with `alpha` = λ and `l1_ratio` = α).

Three ingredients:

1. **Coordinate update** (eqs. 7.5–7.8). For one coefficient β_j at a time, take
   the exact first and second derivative of the smooth part, solve the
   one-dimensional quadratic model *plus the exact absolute value* — the answer is a
   soft-threshold, eq. 7.6 — and then halve the step until F decreases enough
   (Armijo). Because the Cox likelihood is not quadratic the full step can
   overshoot; the line search is what guarantees that F never goes up.
2. **Warm starts.** The solution at the previous λ is the starting point for the
   next one, so each λ needs few sweeps.
3. **Sequential strong rule** (eq. 8.1). Coefficient j is not even looked at for
   λ_ℓ if its score at the previous solution is small:
   |s_j| < α(2λ_ℓ − λ_{ℓ−1}). The rule is a heuristic, not a guarantee, so after
   solving on the kept set SurvOpt recomputes the full score and checks the KKT
   condition |s_j| ≤ λα for every discarded j; any violator is added back and the
   problem is re-solved. The number of violations is recorded.

## Key invariant

**At every λ of the returned path, every coordinate satisfies the KKT
conditions (eq. 7.2) to the stated tolerance** — including the coordinates the
strong rule discarded — and every accepted coordinate update decreased F (up to
rounding, see "rounding floor" in math.md §7.3).

## Worked example

The five patients of walkthrough 1 with the lasso (α = 1), Breslow ties
(`python scripts/walkthrough_example.py`):

- At β = 0 the scaled score is s(0) = ∇ℓ(0)/n = 0.060000, so λ_max = 0.060000:
  for any λ ≥ 0.06 the penalty wins and β̂ = 0.
- λ = 0.03: β̂ = 0.209031. λ = 0.006: β̂ = 0.383597 (approaching the
  unpenalised Breslow estimate as λ → 0).
- At λ = 0.03, starting from the warm start β = 0, the objective after each
  accepted update is 0.7824046 → 0.77928977 → 0.77928889 → 0.77928889 → …:
  it only decreases.

## Complexity

One coordinate update costs O(n) (derivatives along x_j from reverse cumulative
sums) plus O(n) per line-search trial. A sweep over the candidate set E costs
O(n|E|); the KKT check after each solve is one full score, O(np). The strong rule
makes |E| close to the number of non-zero coefficients for most of the path.

Convergence of cyclic coordinate descent is linear, with a rate that degrades
when covariates are strongly correlated: on a synthetic design with pairwise
correlation 0.9^|j−k| and p = 60, n = 80, the last λ values need hundreds of
sweeps. Each sweep is pure NumPy in a Python loop, so SurvOpt's path is much slower
than scikit-survival's compiled implementation (the README quantifies this).

## Tests that prove it

- `tests/test_elasticnet.py::test_kkt_conditions_hold_at_every_lambda` — five
  datasets × α ∈ {0.5, 1}: max KKT violation ≤ 1e-6 at every λ, recomputed from
  scratch.
- `test_single_fit_satisfies_kkt_on_random_problems` — Hypothesis, tied data.
- `test_strong_rule_violations_are_detected_and_do_not_change_the_path` — on a
  correlated design where the rule fails (1 violation), the screened and
  unscreened paths coincide to 1e-7.
- `test_path_matches_scikit_survival_coxnet` — five datasets × two α: equal
  coefficients to 5e-5 (measured ≈5e-6, the residual inaccuracy of
  scikit-survival's own solution, whose KKT residual is ≈5e-7 versus ≈1e-9 here).
- `test_objective_decreases_monotonically_at_every_update`.
- `test_tiny_lasso_penalty_recovers_the_newton_solution`,
  `test_coordinate_descent_matches_newton_for_pure_ridge_limit` — the two
  optimisers agree where their problems coincide.
- `python scripts/convergence.py` writes the coordinate-descent traces to
  `results/convergence_cd.csv`, `results/convergence_cd_summary.json` (number of
  updates, largest increase of F, KKT) and `results/figures/convergence_cd.png`.
