"""Write README.md from the files in results/ (no number in the README is typed by hand).

Usage: python scripts/build_readme.py [--check]
With --check, exit with status 1 if README.md differs from what would be written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"

MODEL_LABELS = {
    "kaplan_meier": "Kaplan–Meier",
    "lifelines_cox": "lifelines CoxPH",
    "survopt_cox": "SurvOpt CoxPH",
    "survopt_enet": "SurvOpt elastic net (inner CV)",
    "rsf": "Random survival forest",
}


def table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def cv_table() -> str:
    s = pd.read_csv(RESULTS / "cv_summary.csv")
    out = pd.DataFrame(
        {
            "dataset": s["dataset"],
            "model": s["model"].map(MODEL_LABELS),
            "Harrell C": [
                f"{m:.3f} ± {d:.3f}" for m, d in zip(s.harrell_c_mean, s.harrell_c_std, strict=True)
            ],
            "Uno C": [f"{m:.3f} ± {d:.3f}" for m, d in zip(s.uno_c_mean, s.uno_c_std, strict=True)],
            "IBS": [f"{m:.3f} ± {d:.3f}" for m, d in zip(s.ibs_mean, s.ibs_std, strict=True)],
            "fit (s)": [f"{m:.3f}" for m in s.fit_seconds_mean],
            "folds ok / not conv. / error": [
                f"{a} / {b} / {c}"
                for a, b, c in zip(
                    s.n_folds_ok, s.n_folds_not_converged, s.n_folds_error, strict=True
                )
            ],
        }
    )
    return table(out)


def lifelines_retry() -> str:
    r = pd.read_csv(RESULTS / "cv_lifelines_retry.csv")
    if r.empty:
        return "lifelines with default settings converged on every fold."
    ok = int((r.retry_status == "ok").sum())
    datasets = ", ".join(sorted(r.dataset.unique()))
    return (
        f"lifelines with default settings failed on {len(r)} folds ({datasets}); refitted "
        f"with `step_size=0.5` it converged on {ok} of them "
        "(`results/cv_lifelines_retry.csv`). Those refits are not mixed into the table."
    )


def bootstrap_table() -> str:
    c = pd.read_csv(RESULTS / "bootstrap_ci.csv")
    c = c[c.metric.isin(["harrell_c", "ibs"])]
    c["value"] = [
        f"{e:.3f} [{lo:.3f}, {up:.3f}]"
        for e, lo, up in zip(c.estimate, c.lower, c.upper, strict=True)
    ]
    wide = c.pivot_table(
        index=["dataset", "model"], columns="metric", values="value", aggfunc="first", sort=False
    ).reset_index()
    wide["model"] = wide["model"].map(MODEL_LABELS)
    wide = wide.rename(columns={"harrell_c": "Harrell C [95% CI]", "ibs": "IBS [95% CI]"})
    return table(wide[["dataset", "model", "Harrell C [95% CI]", "IBS [95% CI]"]])


def difference_table() -> str:
    d = pd.read_csv(RESULTS / "bootstrap_differences.csv")
    d = d[(d.metric == "harrell_c") & d.model.isin(["survopt_enet", "rsf"])]
    out = pd.DataFrame(
        {
            "dataset": d.dataset,
            "model − SurvOpt CoxPH": d.model.map(MODEL_LABELS),
            "ΔHarrell C [95% CI]": [
                f"{x:+.3f} [{lo:+.3f}, {up:+.3f}]"
                for x, lo, up in zip(d.difference, d.lower, d.upper, strict=True)
            ],
        }
    )
    return table(out)


def recovery_table() -> str:
    r = pd.read_csv(RESULTS / "synthetic_recovery.csv")
    g = (
        r.groupby("n")
        .agg(
            max_abs_bias=("bias", lambda x: x.abs().max()),
            mean_rmse=("rmse", "mean"),
            se_over_sd=("mean_se", "sum"),
            sd=("sd", "sum"),
            min_cov=("coverage", "min"),
            max_cov=("coverage", "max"),
        )
        .reset_index()
    )
    out = pd.DataFrame(
        {
            "n": g.n,
            "max |bias|": [f"{v:.4f}" for v in g.max_abs_bias],
            "mean RMSE": [f"{v:.4f}" for v in g.mean_rmse],
            "Σ mean SE / Σ SD": [f"{a / b:.3f}" for a, b in zip(g.se_over_sd, g.sd, strict=True)],
            "coverage (min–max over β_j)": [
                f"{a:.3f}–{b:.3f}" for a, b in zip(g.min_cov, g.max_cov, strict=True)
            ],
        }
    )
    return table(out)


def ties_table() -> str:
    t = pd.read_csv(RESULTS / "synthetic_ties.csv")
    t = t[t.coefficient == "beta1"]
    rows = []
    for res, g in t.groupby("time_resolution"):
        b, e = g[g.ties == "breslow"].iloc[0], g[g.ties == "efron"].iloc[0]
        rows.append(
            {
                "time grid": res,
                "tied event fraction": f"{b.tied_event_fraction:.3f}",
                "Breslow bias / coverage": f"{b.bias:+.4f} / {b.coverage:.3f}",
                "Efron bias / coverage": f"{e.bias:+.4f} / {e.coverage:.3f}",
            }
        )
    return table(pd.DataFrame(rows))


def ph_summary() -> str:
    p = pd.read_csv(RESULTS / "ph_tests.csv")
    lines = []
    for dataset, g in p.groupby("dataset", sort=False):
        bad = g[g.rejects_bonferroni]
        some = g[g["rejects_at_0.05"]]
        text = ", ".join(
            f"`{c}` (p = {v:.2g})" for c, v in zip(some.covariate, some.p_value, strict=True)
        )
        lines.append(
            f"* **{dataset}**: {len(some)} of {len(g)} covariates with p < 0.05"
            + (f": {text}" if text else "")
            + f"; {len(bad)} below the Bonferroni threshold."
        )
    return "\n".join(lines)


def stability_summary() -> str:
    s = pd.read_csv(RESULTS / "stability_selection.csv")
    lines = []
    for dataset, g in s.groupby("dataset", sort=False):
        stable = g[g.selection_frequency >= 0.9]
        lines.append(
            f"* **{dataset}** (λ = {g['lambda'].iloc[0]:.3g}): {len(stable)} of {len(g)} "
            f"covariates selected in ≥ 90% of {int(g.n_subsamples.iloc[0])} half-subsamples."
        )
    return "\n".join(lines)


def benchmark_table() -> tuple[str, str]:
    b = pd.read_csv(RESULTS / "benchmark_fit.csv")
    out = pd.DataFrame(
        {
            "task": b.task,
            "n": b.n,
            "SurvOpt (s)": [f"{v:.3f}" for v in b.survopt_seconds],
            "reference": b.reference,
            "reference (s)": [f"{v:.3f}" for v in b.reference_seconds],
            "ratio": [f"{v:.2f}" for v in b.survopt_over_reference],
            "max |Δcoef|": [f"{v:.1e}" for v in b.max_abs_coef_difference],
        }
    )
    return table(out), f"{b.machine.iloc[0]}, Python {b.python.iloc[0]}"


def render() -> str:
    scaling = json.loads((RESULTS / "scaling_risksets.json").read_text())
    cd = json.loads((RESULTS / "convergence_cd_summary.json").read_text())
    max_increase = max(v["max_increase"] for v in cd.values())
    max_kkt = max(v["kkt_max_violation_on_path"] for v in cd.values())
    bench, machine = benchmark_table()
    return f"""<!-- Generated by scripts/build_readme.py from results/. Do not edit by hand. -->
# SurvOpt

Penalized Cox proportional-hazards regression implemented from scratch in NumPy/SciPy:
the partial likelihood with Breslow and Efron ties, its gradient and Hessian with
O(n log n) risk-set sums, damped Newton–Raphson with separation detection, cyclic
coordinate descent for the elastic-net path with strong rules and KKT checks, the
Breslow baseline hazard, and survival metrics (Harrell's and Uno's C, time-dependent
AUC, integrated Brier score, calibration). Everything is validated against naive
oracles, finite differences, lifelines and scikit-survival.

The results below are **methodological**: they compare algorithms on public
benchmark datasets. No coefficient or selected variable is a clinical finding.

## Documentation

* `docs/math.md` — every formula derived step by step; code cites its equation numbers.
* `docs/walkthrough/` — one file per module with a worked numerical example
  (01 risk sets → 02 likelihood → 03 Newton → 04 coordinate descent → 05 baseline and
  metrics → 06 experiments).
* `PROGRESS.md` — phase log, test status and known issues.
* `data/README.md` — datasets, sources, sizes, censoring rates and citations.

## Install and reproduce

```bash
pip install -r requirements.txt && pip install -e . --no-deps
```

```bash
pytest -q
```

```bash
python scripts/run_all.py
```

`run_all.py` regenerates every file in `results/` and then this README.

## Correctness and convergence

* Risk sets, log-likelihood, gradient and Hessian equal an O(n²) oracle (heavy ties,
  all tied, all censored, single event) and central finite differences (tests).
* Scaling (`results/scaling_risksets.json`): log-log slope of the fast likelihood and
  gradient {scaling["fast_loglik_grad_slope_n_ge_1e4"]:.2f} for n ≥ 10⁴, versus
  {scaling["oracle_loglik_grad_slope"]:.2f} for the naive oracle.
* Newton: quadratic convergence (`results/figures/convergence_newton.png`).
* Coordinate descent: largest objective increase between updates on the five
  datasets {max_increase:.1e} (rounding level), largest KKT violation along the path
  {max_kkt:.1e} (`results/convergence_cd_summary.json`).

## Repeated stratified cross-validation

5 folds stratified by event × 3 repeats; mean ± SD over folds. The elastic-net λ is
chosen by inner cross-validated partial likelihood on the training folds only; the
random survival forest uses fixed hyperparameters (200 trees, min leaf 15). IBS and
the Uno truncation use the window between the 10th and 80th percentiles of event
times. Lower IBS is better. Command: `python scripts/experiment_cv.py`.

{cv_table()}

{lifelines_retry()}

## Bootstrap confidence intervals (one 70/30 split, B = 1000)

Percentile intervals over resampled test subjects (test-set variability only).
Command: `python scripts/experiment_bootstrap.py`.

{bootstrap_table()}

Paired differences in Harrell's C relative to SurvOpt CoxPH:

{difference_table()}

## Coefficient recovery on synthetic data

True β = (0.5, −0.5, 0.25, 0, 0), Weibull baseline, 30% censoring, 500 replicates
per n, Efron ties. Monte Carlo error of a coverage is about ±0.019.
Command: `python scripts/synthetic_recovery.py`.

{recovery_table()}

Tied times (n = 1000, times rounded up to a grid; β₁ shown):

{ties_table()}

## Proportional-hazards checks

Grambsch–Therneau test with rank time transform on a full-data Cox fit; reported
whether it passes or fails (`results/ph_tests.csv`, `results/figures/ph_residuals.png`).
Where proportionality is rejected, the Cox models in the tables above are
misspecified for that covariate and their comparisons should be read with that in mind.

{ph_summary()}

## Stability selection (elastic net, l1_ratio 0.5)

{stability_summary()}

## Speed (`results/benchmark_fit.csv`, {machine})

{bench}

## Limitations

* The elastic-net path is pure NumPy coordinate descent with a Python loop over
  coordinates; it is one to two orders of magnitude slower than scikit-survival's
  compiled glmnet-style solver (table above). Numba was not used.
* Coefficients agree with scikit-survival's path to about 5·10⁻⁵ (its convergence
  tolerance), not to machine precision.
* Not supported: time-varying covariates, stratified Cox models, weights, competing
  risks, frailty, left truncation, or Efron ties in the elastic net (Breslow only there).
* lifelines interpolates survival curves between event times; SurvOpt uses step
  functions, so IBS differs slightly (third decimal).
* Bootstrap intervals use one split and do not include variability of the fit.

## Development

This project was developed with AI assistance (Claude Code).
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        sys.exit(0 if README.read_text() == text else 1)
    README.write_text(text)


if __name__ == "__main__":
    main()
