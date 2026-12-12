# 06 — Experiments: evaluation, resampling, diagnostics

Modules: `src/survopt/evaluation.py`, `src/survopt/residuals.py`, the
per-subject Brier terms in `src/survopt/metrics.py`, and `scripts/`.
Maths: `docs/math.md` §11–§12.

## What it does

1. **Repeated stratified cross-validation** (`scripts/experiment_cv.py`). Folds are
   stratified by the event indicator so each fold has the same censoring rate.
   Five models are scored by the *same* SurvOpt metric code.
2. **Tuning without leakage** (`ElasticNetCV`). λ is chosen by the cross-validated
   partial likelihood (eq. 12.1) using only the data passed to `fit` — inside the
   outer CV that is the training fold.
3. **Bootstrap intervals** (`scripts/experiment_bootstrap.py`). The test set is
   resampled; all models are scored on the same resample, so differences are paired.
4. **Proportional-hazards checks** (`scripts/ph_checks.py`) with scaled Schoenfeld
   residuals (eq. 11.1–11.3).
5. **Synthetic recovery** (`scripts/synthetic_recovery.py`) and **stability
   selection** (`scripts/stability_selection.py`), and a **speed benchmark**
   (`scripts/benchmark_fit.py`).
6. `scripts/build_readme.py` writes every number in the README from `results/`.

## Key invariants

* Tuning sees only training data: `ElasticNetCV.fit` receives `X[train]` only.
* `integrated_brier_contributions(...).mean() == integrated_brier_score(...)`,
  because the censoring weights G come from the training set and are fixed.
* Schoenfeld residuals sum to the score: Σ r_i = ∇ℓ(β), so they sum to 0 at β̂.
* The README equals the builder's output (`tests/test_readme.py`).

## Worked example: cross-validated partial likelihood

Take two inner folds. For fold k, fit β̂₋ₖ without it, then compute

    contribution_k = ℓ(β̂₋ₖ; all data) − ℓ(β̂₋ₖ; data without fold k).

The first term uses the full risk sets; subtracting the second leaves exactly the
log-likelihood terms of fold k's events (their numerators and the denominators at
their times). This is why it beats computing ℓ on a small fold alone, whose risk
sets would contain only a handful of people. CVL(λ) = Σₖ contribution_k; the λ
with the largest CVL is chosen.

## Worked example: a per-subject Brier term

For a test subject who dies at y = 2 with predicted survival Ŝ(t) and evaluation
times t ∈ {1, 3}: at t = 1 they are alive, term (1 − Ŝ(1))² / G(1); at t = 3 they
have died, term Ŝ(3)² / G(2). Their contribution b_i is the trapezoid average of
those two values (eq. 12.2); the IBS is the mean of b_i, and a bootstrap resample
just averages resampled b_i.

## Complexity

One CV fold of the elastic net costs (inner folds + 1) paths; the bootstrap
reuses fitted predictions, so each resample is only metric evaluation.

## Tests that prove it

* `tests/test_evaluation.py`: folds partition and balance events; CVL equals a
  direct recomputation; IBS contributions average to the IBS; bootstrap intervals
  cover the mean with the right width and pairing.
* `tests/test_residuals.py`: residuals and PH statistics match lifelines; residuals
  sum to the score; the test detects a time-varying effect and is calibrated under H₀.
* `tests/test_metrics.py::test_subjects_followed_beyond_training_do_not_need_censoring_weights`.
* `tests/test_readme.py`.

## How to read the results

Differences between Cox, elastic net and forest are mostly within bootstrap
intervals; Kaplan–Meier is clearly worse everywhere. Several covariates violate
proportional hazards (see README), so the Cox models are misspecified there. None
of this is a clinical finding.
