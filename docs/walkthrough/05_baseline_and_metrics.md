# 5. Baseline hazard and metrics (`survopt/baseline.py`, `survopt/metrics.py`, `survopt/model.py`)

## What the modules do

The partial likelihood estimates β without the baseline hazard h₀. To predict
*survival probabilities* one needs h₀ too. `breslow_estimator(eta, time, event)`
gives the cumulative baseline hazard

Λ̂₀(t) = Σ_{τ_k ≤ t} d_k / S0_k(β̂)   (`docs/math.md`, eq. 9.1)

(deaths at τ_k divided by the total relative risk of those at risk), and a subject
with linear predictor η gets Ŝ(t | x) = exp(−Λ̂₀(t) e^η). `CoxPH` and
`ElasticNetCox` (`model.py`) fit β, attach this baseline and offer `predict`,
`predict_cumulative_hazard` and `predict_survival`.

`metrics.py` evaluates predictions on test data (math.md §10):

| metric | question it answers | needs |
|---|---|---|
| Harrell's C | among comparable pairs, how often does the earlier death have the higher risk? | risk scores |
| Uno's C | the same, with inverse-probability-of-censoring weights 1/Ĝ(y_i)², up to a time τ | risk scores, training data for Ĝ |
| cumulative/dynamic AUC(t) | how well does the risk separate those who died by t from those still alive at t? | risk scores, Ĝ |
| Brier score BS(t), IBS | mean squared error of the predicted survival probability at t, censoring-weighted; IBS averages it over a time window | survival probabilities, Ĝ |
| calibration at a horizon | in risk deciles, does the mean predicted risk match the Kaplan–Meier observed risk? | survival probabilities |

Ĝ is the "reverse" Kaplan–Meier estimate of the censoring distribution, fitted on
the training data (eq. 10.2).

## Key invariants and conventions

- Λ̂₀ is a right-continuous step function, zero before the first death and
  constant after the last one; predicted survival curves lie in [0, 1] and never
  increase.
- Adding a constant to every η leaves predictions unchanged. The code stores the
  baseline relative to the largest training η and evaluates
  exp(η − s + log Λ̃(t)), so it never overflows (tested with η shifted by 900).
- Pair conventions match scikit-survival exactly: a subject censored at the time
  of a death is still at risk; two deaths at the same time are not comparable;
  risk scores within 10⁻⁸ are a tie (credit ½).
- The only deliberate difference: when there are no comparable pairs, SurvOpt
  raises an error where scikit-survival returns NaN.

## Worked example

The five patients of walkthrough 1, risk η = x·log 2
(`python scripts/walkthrough_example.py`):

- Λ̂₀(2) = 2/8 = 0.25, Λ̂₀(4) = 0.25 + 1/3 = 0.583333.
- A patient with x = 0 has Ŝ = 0.778801 on [2, 4) and 0.558035 from t = 4; a
  patient with x = 1 (twice the hazard) has Ŝ = 0.606531 = 0.778801² and then
  0.311403 = 0.558035².
- Harrell's C: the 7 comparable pairs are
  (patient 1 vs 0, 2, 3), (patient 4 vs 0, 2, 3) and (patient 0 vs 2) —
  patient 3 is censored at t = 2 but still at risk, so it is comparable with the
  two deaths at t = 2. With η ∈ {0, log 2}, 3 pairs have tied risk, 2 are
  concordant and 2 discordant: C = (2 + 3/2)/7 = 0.500000.

## Complexity

Breslow: O(n log n). Harrell's and Uno's C: O(n × number of events) time, O(n)
memory (a loop over deaths, vectorised over partners) — scikit-survival uses the
same order. AUC: O(T × cases × controls). Brier/IBS: O(nT).

## Tests that prove it

- `tests/test_baseline.py::test_baseline_matches_scikit_survival` — 4 datasets ×
  both tie methods: Λ̂₀ equals scikit-survival's `BreslowEstimator` to 1e-10 given
  the same β; end-to-end survival predictions to 1e-6.
- `test_baseline_matches_lifelines` — lifelines reports Λ̂₀ at the covariate mean;
  after multiplying by exp(x̄ᵀβ̂) the two agree to 1e-6.
- `test_hand_example`, `test_survival_curves_are_valid_probabilities`,
  `test_shift_of_linear_predictor_does_not_change_predictions`.
- `tests/test_metrics.py` — Kaplan–Meier and reverse Kaplan–Meier (Hypothesis,
  heavy ties), Harrell's C including all pair counts (Hypothesis, ties in time and
  in risk), Uno's C with and without τ, cumulative/dynamic AUC with constant and
  time-varying scores and with tied scores, Brier score and IBS: all equal
  scikit-survival to relative 1e-12 on the same inputs; calibration groups equal
  lifelines' Kaplan–Meier.
