# 2. Partial likelihood and its derivatives (`survopt/likelihood.py`)

## What the module does

`CoxState.from_eta(eta, rs)` evaluates, for a linear predictor η = Xβ, everything
the optimisers need: the partial log-likelihood ℓ, the score ∇ℓ, the Hessian ∇²ℓ,
its diagonal, and the first and second derivative along a single coordinate. The
same code handles Breslow's and Efron's treatment of tied deaths: Breslow is
Efron with every fraction c_kr set to zero (`docs/math.md`, eq. 2.7).

## Key idea: one weight per patient

Exchanging the order of summation (math.md §4) shows that the whole sum over
event times collapses into one weight a_i per patient:

- a_i = sum over event times τ_k ≤ y_i of A_k, minus C_{k(i)} if patient i died
  (eq. 4.2), with A_k = Σ_r 1/φ_kr and C_k = Σ_r c_kr/φ_kr;
- score: ∇ℓ = Xᵀ(δ − w ⊙ a) (eq. 4.3);
- Hessian: ∇²ℓ = −Xᵀ diag(w ⊙ a) X + MᵀM, where M has one row m_kr per death
  (eq. 4.4).

So a gradient costs O(np) and a Hessian O(np²), however many distinct event times
there are. For Breslow ties the vector δ − w ⊙ a is exactly the vector of
martingale residuals, which is tested.

**Invariant:** ℓ, ∇ℓ and ∇²ℓ are unchanged if a constant is added to every η
(the constant is absorbed by the baseline hazard). The code uses this to subtract
max(η) before exponentiating, so it never overflows (eq. 4.7).

## Worked example

Same five patients as in walkthrough 1, β = log 2 (`python scripts/walkthrough_example.py`).

**Breslow.** At τ=2 both deaths face the full risk set S0 = 8; at τ=4 the risk
set {patient 0, patient 2} has S0 = 3:

ℓ = (η₁ + η₄ − 2 log 8) + (η₀ − log 3) = (0 + log 2 − 2 log 8) + (log 2 − log 3) = −3.871201.

A = [2/8, 1/3], so a = 0.25 for the three patients with time 2 and
0.25 + 1/3 = 0.583333 for patients 0 and 2. The residuals δ − w a are
`[-0.166667, 0.75, -0.583333, -0.5, 0.5]`, the score is their inner product with
x: −0.166667, and the Hessian is −0.597222.

**Efron.** The second tied death at τ=2 sees the risk set with half of the two
dying patients' weight removed: φ = 8 − 0.5·3 = 6.5. Then ℓ = −3.663562, the score
is −0.185897 and the Hessian −0.587237. For the patients who died at t = 2,
a = 1/8 + 1/6.5 − 0.5/6.5 = 0.201923, while patient 3 (censored at 2, so
still fully at risk) gets a = 1/8 + 1/6.5 = 0.278846.

## Complexity

After the O(n log n) sort: ℓ and a in O(n), ∇ℓ in O(np), ∇²ℓ in O(np²),
diag(∇²ℓ) in O(np), a single coordinate's derivatives in O(n).

## Tests that prove it

- `tests/test_likelihood.py::test_matches_oracle_on_random_tied_data` — 20 random
  tied data sets × both tie methods; ℓ, ∇ℓ and ∇²ℓ equal the literal formulas
  (2.6), (3.2), (3.3) of `tests/oracles.py` to relative precision 1e-10.
- `test_matches_oracle_on_edge_cases`, `test_all_censored_gives_zero_likelihood_and_derivatives`.
- `test_gradient_and_hessian_match_central_differences` — Hypothesis draws 150
  problems (n ≤ 30, p ≤ 4, heavy ties, both tie methods); the analytic gradient
  and Hessian agree with central finite differences (h = 1e-5, float64).
- `test_hand_computed_value`, `test_efron_hand_computed_value` — two values
  computed by hand.
- `test_hessian_is_negative_semidefinite_and_symmetric` — concavity (math.md §3.3).
- `test_large_linear_predictor_does_not_overflow` — the shift invariant.
- `test_breslow_residuals_are_martingale_residuals`.
- `test_diagonal_and_coordinate_derivatives_match_full_hessian`.
