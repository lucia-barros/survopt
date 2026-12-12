"""Stability selection for the elastic-net Cox model (docs/math.md §12).

For each dataset, lambda is first chosen on all the data by cross-validated partial
likelihood (eq. 12.1, l1_ratio 0.5). Then B = 100 subsamples of size floor(n/2) are
drawn without replacement; on each, the covariates are standardised and the
elastic-net path is computed on the same lambda grid down to the chosen lambda; a
covariate is "selected" if its coefficient at that lambda is non-zero.

The frequencies describe how stable the *method's* selection is on these data.
They are not evidence of a clinical effect of any covariate.

Output: results/stability_selection.csv, results/figures/stability_selection.png.

Usage: python scripts/stability_selection.py [--subsamples 100]
"""

from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _experiments import DATASET_NAMES, FIGURES, RESULTS, load

from survopt.elasticnet import elastic_net_path
from survopt.evaluation import ElasticNetCV
from survopt.model import standardisation

SEED = 20240604
L1_RATIO = 0.5


def frequencies(data, model: ElasticNetCV, subsamples: int, rng) -> tuple[np.ndarray, int]:
    n = data.time.size
    grid = model.lambdas_[model.lambdas_ >= model.lambda_]
    selected = np.zeros(data.X.shape[1])
    not_converged = 0
    for _ in range(subsamples):
        index = rng.choice(n, size=n // 2, replace=False)
        mean, scale = standardisation(data.X[index])
        Z = (data.X[index] - mean) / scale
        path = elastic_net_path(
            Z, data.time[index], data.event[index], l1_ratio=L1_RATIO, lambdas=grid
        )
        not_converged += int(not path.converged[-1])
        selected += path.coefs[-1] != 0
    return selected / subsamples, not_converged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subsamples", type=int, default=100)
    args = parser.parse_args()
    rows = []
    for dataset in DATASET_NAMES:
        data = load(dataset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # convergence is recorded per subsample
            model = ElasticNetCV(l1_ratio=L1_RATIO, seed=SEED).fit(data.X, data.time, data.event)
            freq, not_converged = frequencies(
                data, model, args.subsamples, np.random.default_rng([SEED, len(rows)])
            )
        for j, name in enumerate(data.feature_names):
            rows.append(
                {
                    "dataset": dataset,
                    "covariate": name,
                    "selection_frequency": freq[j],
                    "selected_on_full_data": bool(model.coef_[j] != 0),
                    "lambda": model.lambda_,
                    "n_subsamples": args.subsamples,
                    "n_not_converged": not_converged,
                }
            )
        print(f"{dataset} done", flush=True)
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "stability_selection.csv", index=False, float_format="%.6g")

    fig, axes = plt.subplots(1, len(DATASET_NAMES), figsize=(4 * len(DATASET_NAMES), 4))
    for ax, (dataset, group) in zip(axes, table.groupby("dataset", sort=False), strict=True):
        group = group.sort_values("selection_frequency")
        ax.barh(group["covariate"], group["selection_frequency"], color="C0")
        ax.axvline(0.6, color="k", ls="--", lw=1)
        ax.set(xlim=(0, 1), title=dataset, xlabel="selection frequency")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "stability_selection.png", dpi=150)
    print(table.to_string())


if __name__ == "__main__":
    main()
