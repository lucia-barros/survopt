# 1. Risk sets (`survopt/risksets.py`)

## What the module does

Every quantity of the Cox model is a sum over a *risk set*: the patients still
under observation just before an event time. `build_risk_sets(time, event, ties)`
sorts the data once and records, for every distinct event time, where its risk
set starts in the sorted order. After that, any risk-set sum costs one reverse
cumulative sum (`risk_set_sums`) and any sum over tied deaths one grouped sum
(`event_group_sums`). Nothing in this module depends on the coefficients, so it is
computed once per data set and reused by every optimiser iteration.

## Key invariant

After a stable sort by time, **the risk set of event time τ_k is the suffix of
the sorted order that starts at the first position whose time equals τ_k**
(`start[k]`). Everyone before that position has a strictly smaller time; everyone
from it on has time ≥ τ_k. Two conventions follow from this and are tested:

- a patient censored *at* τ_k is still in the risk set at τ_k;
- ties are grouped by the first position of the tied block, never by the
  individual position, otherwise patients tied with an event would be lost.

## Worked example

Five patients (all numbers below are printed by
`python scripts/walkthrough_example.py`):

| patient (0-based) | time | event | x | w = e^{x·log 2} |
|---|---|---|---|---|
| 0 | 4 | death | 1 | 2 |
| 1 | 2 | death | 0 | 1 |
| 2 | 6 | censored | 0 | 1 |
| 3 | 2 | censored | 1 | 2 |
| 4 | 2 | death | 1 | 2 |

- Sorted order: `[1, 3, 4, 0, 2]` (times 2, 2, 2, 4, 6; the stable sort keeps the
  original order inside the tie).
- Distinct event times τ = `[2, 4]` with d = `[2, 1]` deaths.
- `start = [0, 3]`: the risk set at τ=2 is sorted positions 0..4 (everyone),
  at τ=4 positions 3..4 (patients 0 and 2).
- w in sorted order is `[1, 2, 2, 2, 1]`; its reverse cumulative sum is
  `[8, 7, 5, 3, 1]`, which read at
  `start` gives S0 = `[8, 3]`. Patient 3, censored at t = 2, is counted in the
  first risk set, as the convention requires.
- Sums over the tied deaths: T0 = `[1 + 2, 2] = [3, 2]`.
- For Efron's method each event time is expanded into d_k "pairs" with
  fractions c = r/d_k: here `(k=0, c=0)`, `(k=0, c=0.5)`, `(k=1, c=0)`.

## Complexity

- `build_risk_sets`: one stable sort, O(n log n) time, O(n) memory.
- `risk_set_sums` / `event_group_sums`: O(n) for a vector, O(np) for an n×p matrix.
- The naive alternative (scan all n patients for each of the K event times) is
  O(nK), i.e. O(n²) for continuous times.

`python scripts/benchmark_risksets.py` measures this: the fitted log-log slope of
time versus n (for n ≥ 10⁴, p = 10) is written to
`results/scaling_risksets.json` (≈1 for SurvOpt, ≈2 for the naive oracle), and the
plot is `results/figures/scaling_risksets.png`.

## Tests that prove it

- `tests/test_risksets.py::test_matches_oracle_on_random_heavily_tied_data` —
  Hypothesis generates up to 200 random data sets with times in {1, 2, 3, 4}
  (heavy ties); S0 and T0 must equal the naive loop in `tests/oracles.py` to
  relative precision 1e-12.
- `test_matches_oracle_on_edge_cases` — all tied, no ties, all censored, a
  single event, a single observation.
- `test_censored_at_event_time_is_in_the_risk_set` — the convention above.
- `test_structure_fields_on_a_hand_example` — the example of this page.
