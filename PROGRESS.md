# SurvOpt — progress log

A new session must be able to continue from this file alone. Read `CLAUDE.md` first.

## Status by phase

| Phase | Branch | State |
|---|---|---|
| 0. Mathematics | `phase-0-math` | done — `docs/math.md` written and self-reviewed |
| 1. Scaffold + data | `phase-1-scaffold` | not started |
| 2. Risk sets + likelihood | `phase-2-risksets` | not started |
| 3. Newton–Raphson | `phase-3-newton` | not started |
| 4. Elastic-net path | `phase-4-elasticnet` | not started |
| 5. Baseline hazard + metrics | `phase-5-metrics` | not started |
| 6. Experiments + README | `phase-6-experiments` | not started |

## Phase 0 notes

- One unified set of formulas covers both tie methods: Breslow is Efron with
  `c_kr = 0` (math.md eq. 2.7). Gradient and Hessian are written in a
  per-observation form (eqs. 4.2–4.5) so that each evaluation is O(np) / O(np^2)
  after a single O(n log n) sort.
- Conventions checked against the reference libraries' source code:
  lifelines ridge = `n * penalizer / 2 * ||beta||^2` on covariates standardised
  with `std(ddof=1)`, Efron ties only; scikit-survival `CoxPHSurvivalAnalysis(alpha)`
  = `alpha / 2 * ||beta||^2` on `-loglik`; `CoxnetSurvivalAnalysis` minimises
  `-loglik/n + alpha*(l1_ratio*|b|_1 + (1-l1_ratio)/2*|b|^2)` with Breslow ties on
  centred X; scikit-survival metrics conventions are written in math.md §10.
- Coordinate descent uses a 1-D proximal Newton step with exact curvature and an
  Armijo line search (Tseng & Yun 2009), which guarantees monotone decrease
  (math.md §7.3) — unlike glmnet's IRLS outer loop, which has no line search.

## Known issues

None yet.

## Next step

Phase 1: `pyproject.toml`, `requirements.txt`, CI workflow, ruff, data loaders
with validation, seeded synthetic generator.
