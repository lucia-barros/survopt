"""Bootstrap confidence intervals for Harrell's C, Uno's C and the integrated Brier score.

Design (docs/math.md §12): for each dataset one stratified 70/30 train/test split
(seeded); every model is fitted once on the training part; the test set is
resampled B = 1000 times with replacement and all metrics of all models are
recomputed on the *same* resample, so that the intervals of differences between
models are paired. The censoring weights G come from the training data and stay
fixed; the IBS is a mean of per-subject terms (eq. 12.2). The intervals reflect
test-set sampling variability only, not the variability of the fit.

Outputs: results/bootstrap_ci.csv (estimate and 95% percentile interval per dataset,
model and metric) and results/bootstrap_differences.csv (paired intervals of each
model minus SurvOpt CoxPH).

Usage: python scripts/experiment_bootstrap.py [--datasets gbsg2] [--n-boot 1000]
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from _experiments import (
    DATASET_NAMES,
    MODEL_NAMES,
    RESULTS,
    LifelinesCox,
    evaluation_grid,
    fit_model,
    harrell,
    ibs_terms,
    load,
    predict_test,
    uno,
)
from sklearn.model_selection import train_test_split

from survopt.evaluation import bootstrap_samples

SEED = 20240602
METRICS = ["harrell_c", "uno_c", "ibs"]
REFERENCE = "survopt_cox"


def fit_all(data, train, test, times, tau):
    """Fit every model; lifelines falls back to step_size 0.5 if its default fails."""
    predictions, notes = {}, {}
    for name in MODEL_NAMES:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = fit_model(name, SEED, data, train).model
                notes[name] = "default"
            except Exception as error:
                if name != "lifelines_cox":
                    raise
                model = LifelinesCox(step_size=0.5).fit(
                    data.X[train], data.time[train], data.event[train]
                )
                notes[name] = f"default failed ({type(error).__name__}); step_size 0.5"
        if any("Convergence" in w.category.__name__ for w in caught):
            notes[name] += "; convergence warning"
        predictions[name] = predict_test(model, data, train, test, times, tau)
    return predictions, notes


def run(datasets: list[str], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ci_rows, diff_rows = [], []
    for dataset in datasets:
        data = load(dataset)
        times, tau = evaluation_grid(data)
        train, test = train_test_split(
            np.arange(data.time.size), test_size=0.3, stratify=data.event, random_state=SEED
        )
        predictions, notes = fit_all(data, train, test, times, tau)
        terms = {name: ibs_terms(p) for name, p in predictions.items()}

        def statistic(index, predictions=predictions, terms=terms):
            out = []
            for name in MODEL_NAMES:
                sub = predictions[name].subset(index)
                out += [harrell(sub), uno(sub), terms[name][index].mean()]
            return out

        full = np.asarray(statistic(np.arange(test.size))).reshape(len(MODEL_NAMES), 3)
        # Paired: one call evaluates all models on the same resample.
        samples, failed = bootstrap_samples(
            statistic, test.size, np.random.default_rng(SEED), n_boot=n_boot
        )
        samples_arr = samples.reshape(-1, len(MODEL_NAMES), 3)
        lower, upper = np.quantile(samples_arr, [0.025, 0.975], axis=0)
        ref = MODEL_NAMES.index(REFERENCE)
        for m, name in enumerate(MODEL_NAMES):
            for k, metric in enumerate(METRICS):
                ci_rows.append(
                    {
                        "dataset": dataset,
                        "model": name,
                        "metric": metric,
                        "estimate": full[m, k],
                        "lower": lower[m, k],
                        "upper": upper[m, k],
                        "n_test": test.size,
                        "n_boot": n_boot,
                        "n_failed": failed,
                        "fit_note": notes[name],
                    }
                )
                if m != ref:
                    diff = samples_arr[:, m, k] - samples_arr[:, ref, k]
                    lo, up = np.quantile(diff, [0.025, 0.975])
                    diff_rows.append(
                        {
                            "dataset": dataset,
                            "model": name,
                            "reference": REFERENCE,
                            "metric": metric,
                            "difference": full[m, k] - full[ref, k],
                            "lower": lo,
                            "upper": up,
                        }
                    )
        print(f"{dataset} done", flush=True)
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    ci, diff = run(args.datasets, args.n_boot)
    RESULTS.mkdir(exist_ok=True)
    ci.to_csv(RESULTS / "bootstrap_ci.csv", index=False, float_format="%.6g")
    diff.to_csv(RESULTS / "bootstrap_differences.csv", index=False, float_format="%.6g")
    print(ci.to_string())


if __name__ == "__main__":
    main()
