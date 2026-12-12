"""Coefficient recovery on synthetic data with known coefficients (docs/math.md §6.4).

Part 1 (consistency and coverage): data from a Cox model with Weibull baseline
(shape 1.5), AR(1) covariates (rho 0.3), true beta = (0.5, -0.5, 0.25, 0, 0) and 30%
independent censoring. For each n in {100, 250, 500, 1000, 2500, 5000}, R = 500
replicates are fitted by SurvOpt's Newton–Raphson (Efron ties). Reported per n and
coefficient: bias, empirical SD, mean model-based SE, RMSE and coverage of the
Wald 95% interval. Coverage has Monte Carlo error about 1.96 * sqrt(0.95 * 0.05 / R)
= 0.019.

Part 2 (tied times): n = 1000, times rounded up to a grid (time_resolution) to
create ties; Breslow and Efron fits are compared on the same replicates.

Outputs: results/synthetic_recovery.csv, results/synthetic_ties.csv,
results/figures/synthetic_recovery.png.

Usage: python scripts/synthetic_recovery.py [--replicates 500]
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _experiments import FIGURES, RESULTS

from survopt.newton import fit_newton
from survopt.synthetic import simulate_cox

SEED = 20240603
BETA = np.array([0.5, -0.5, 0.25, 0.0, 0.0])
SIZES = [100, 250, 500, 1000, 2500, 5000]
RESOLUTIONS = [0.0, 0.05, 0.1, 0.25, 0.5]
SETTINGS = {"shape": 1.5, "scale": 1.0, "censoring_rate": 0.3, "rho": 0.3}
Z = 1.959963984540054


def simulate(n, replicate, resolution=None):
    rng = np.random.default_rng([SEED, n, replicate])
    return simulate_cox(n, BETA, rng=rng, time_resolution=resolution, **SETTINGS)


def summarise(estimates, ses, n_failed):
    """Per-coefficient summary of R fits (rows: replicates, columns: coefficients)."""
    error = estimates - BETA
    covered = np.abs(error) <= Z * ses
    return {
        "bias": error.mean(0),
        "sd": estimates.std(0, ddof=1),
        "mean_se": ses.mean(0),
        "rmse": np.sqrt((error**2).mean(0)),
        "coverage": covered.mean(0),
        "n_fits": np.full(BETA.size, estimates.shape[0]),
        "n_failed": np.full(BETA.size, n_failed),
    }


def fit(data, ties):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a non-converged fit counts as failed
        result = fit_newton(data.X, data.time, data.event, ties=ties)
    return result.coef, result.standard_errors


def consistency(replicates: int) -> pd.DataFrame:
    rows = []
    for n in SIZES:
        estimates, ses, failed, censored = [], [], 0, []
        for r in range(replicates):
            data = simulate(n, r)
            censored.append(1.0 - data.event.mean())
            try:
                coef, se = fit(data, "efron")
            except Exception:
                failed += 1
                continue
            estimates.append(coef)
            ses.append(se)
        summary = summarise(np.array(estimates), np.array(ses), failed)
        for j in range(BETA.size):
            rows.append(
                {"n": n, "coefficient": f"beta{j + 1}", "true": BETA[j]}
                | {key: value[j] for key, value in summary.items()}
                | {"censoring_observed": float(np.mean(censored))}
            )
        print(f"n = {n} done", flush=True)
    return pd.DataFrame(rows)


def ties(replicates: int, n: int = 1000) -> pd.DataFrame:
    rows = []
    for resolution in RESOLUTIONS:
        fits = {"breslow": ([], []), "efron": ([], [])}
        failed = dict.fromkeys(fits, 0)
        tied_fraction = []
        for r in range(replicates):
            data = simulate(n, r, resolution or None)
            event_times = data.time[data.event]
            tied_fraction.append(1.0 - np.unique(event_times).size / event_times.size)
            for method, (estimates, ses) in fits.items():
                try:
                    coef, se = fit(data, method)
                except Exception:
                    failed[method] += 1
                    continue
                estimates.append(coef)
                ses.append(se)
        for method, (estimates, ses) in fits.items():
            summary = summarise(np.array(estimates), np.array(ses), failed[method])
            for j in range(BETA.size):
                rows.append(
                    {"time_resolution": resolution, "ties": method, "coefficient": f"beta{j + 1}"}
                    | {"true": BETA[j], "tied_event_fraction": float(np.mean(tied_fraction))}
                    | {key: value[j] for key, value in summary.items()}
                )
        print(f"resolution {resolution} done", flush=True)
    return pd.DataFrame(rows)


def plot(recovery: pd.DataFrame, replicates: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, group in recovery.groupby("coefficient"):
        axes[0].loglog(group["n"], group["rmse"], "o-", label=name)
        axes[1].plot(group["n"], group["coverage"], "o-", label=name)
    n = np.array(SIZES, dtype=float)
    anchor = recovery[recovery["n"] == SIZES[0]]["rmse"].mean()
    axes[0].loglog(n, anchor * np.sqrt(n[0] / n), "k--", label=r"$\propto n^{-1/2}$")
    axes[0].set(xlabel="n", ylabel="RMSE", title="RMSE of the Cox estimates")
    mc = 1.96 * np.sqrt(0.95 * 0.05 / replicates)
    axes[1].axhspan(0.95 - mc, 0.95 + mc, color="0.85", label="0.95 ± MC error")
    axes[1].axhline(0.95, color="k", lw=1)
    axes[1].set(xscale="log", xlabel="n", ylabel="coverage", title="Wald 95% interval coverage")
    axes[1].set_ylim(0.85, 1.0)
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "synthetic_recovery.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=500)
    args = parser.parse_args()
    recovery = consistency(args.replicates)
    tied = ties(args.replicates)
    RESULTS.mkdir(exist_ok=True)
    recovery.to_csv(RESULTS / "synthetic_recovery.csv", index=False, float_format="%.6g")
    tied.to_csv(RESULTS / "synthetic_ties.csv", index=False, float_format="%.6g")
    plot(recovery, args.replicates)
    print(recovery.to_string())
    print(tied.to_string())


if __name__ == "__main__":
    main()
