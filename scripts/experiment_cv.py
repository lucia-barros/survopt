"""Repeated stratified cross-validation of five models on five public datasets.

Design (docs/math.md §12): 5 folds stratified by the event indicator, repeated 3
times with different seeds. Models: Kaplan–Meier (no covariates), lifelines
CoxPHFitter, SurvOpt CoxPH (Efron), SurvOpt elastic net (l1_ratio 0.5, lambda by
inner 3-fold cross-validated partial likelihood on the training folds only) and a
scikit-survival random survival forest with fixed hyperparameters. Every model is
scored by the same SurvOpt metric code on the held-out fold.

A model that raises while fitting is recorded with ``status`` set to the exception
type and NaN metrics; a fit after which the library warns that it did not converge
is recorded with ``status`` "not_converged" (metrics kept in cv_folds.csv). Neither
enters the means in cv_summary.csv, and both are counted there; nothing is dropped
silently.

Outputs: results/cv_folds.csv (one row per dataset, repeat, fold, model),
results/cv_summary.csv (mean and standard deviation over the 15 folds) and
results/cv_lifelines_retry.csv: every fold where lifelines with default settings
failed is refitted with a smaller Newton step (``step_size=0.5``) to show whether the
failure is a step-size issue; these refits are reported separately, not mixed in.

Usage: python scripts/experiment_cv.py [--datasets gbsg2 rossi] [--repeats 3]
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
    all_metrics,
    evaluation_grid,
    fit_model,
    load,
    predict_test,
)

from survopt.evaluation import stratified_folds

SEED = 20240601
N_SPLITS = 5


def run(datasets: list[str], repeats: int) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        data = load(dataset)
        times, tau = evaluation_grid(data)
        for repeat in range(repeats):
            rng = np.random.default_rng([SEED, repeat])
            for fold, (train, test) in enumerate(stratified_folds(data.event, N_SPLITS, rng)):
                for model_name in MODEL_NAMES:
                    row = {"dataset": dataset, "repeat": repeat, "fold": fold, "model": model_name}
                    try:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            fitted = fit_model(model_name, SEED + repeat, data, train)
                            predictions = predict_test(fitted.model, data, train, test, times, tau)
                        status = "ok"
                        if any("Convergence" in w.category.__name__ for w in caught):
                            # The library itself says the fit did not converge.
                            status = "not_converged"
                        row |= {"status": status, "fit_seconds": fitted.fit_seconds}
                        row |= all_metrics(predictions)
                        if model_name == "survopt_enet":
                            row["enet_lambda"] = fitted.model.lambda_
                            row["enet_nonzero"] = int(np.count_nonzero(fitted.model.coef_))
                    except Exception as error:  # recorded, never hidden
                        row["status"] = type(error).__name__
                    rows.append(row)
                print(f"{dataset} repeat {repeat} fold {fold} done", flush=True)
    return pd.DataFrame(rows)


def retry_lifelines(folds: pd.DataFrame, repeats: int) -> pd.DataFrame:
    failed = folds[(folds["model"] == "lifelines_cox") & (folds["status"] != "ok")]
    rows = []
    for dataset, group in failed.groupby("dataset", sort=False):
        data = load(dataset)
        times, tau = evaluation_grid(data)
        splits = {
            repeat: stratified_folds(data.event, N_SPLITS, np.random.default_rng([SEED, repeat]))
            for repeat in range(repeats)
        }
        for _, failure in group.iterrows():
            train, test = splits[failure["repeat"]][failure["fold"]]
            row = {"dataset": dataset, "repeat": failure["repeat"], "fold": failure["fold"]}
            row |= {"default_status": failure["status"], "step_size": 0.5}
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = LifelinesCox(step_size=0.5).fit(
                        data.X[train], data.time[train], data.event[train]
                    )
                    metrics = all_metrics(predict_test(model, data, train, test, times, tau))
                converged = not any("Convergence" in w.category.__name__ for w in caught)
                row |= {"retry_status": "ok" if converged else "not_converged"} | metrics
            except Exception as error:
                row["retry_status"] = type(error).__name__
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    ok = folds[folds["status"] == "ok"]
    metrics = ["harrell_c", "uno_c", "ibs", "mean_auc", "fit_seconds"]
    summary = ok.groupby(["dataset", "model"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_folds_ok"] = ok.groupby(["dataset", "model"], sort=False).size()
    for status in ["not_converged", "error"]:
        selected = folds["status"] == "not_converged"
        if status == "error":
            selected = ~folds["status"].isin(["ok", "not_converged"])
        counts = folds[selected].groupby(["dataset", "model"], sort=False).size()
        summary[f"n_folds_{status}"] = counts.reindex(summary.index).fillna(0).astype(int)
    return summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    folds = run(args.datasets, args.repeats)
    RESULTS.mkdir(exist_ok=True)
    folds.to_csv(RESULTS / "cv_folds.csv", index=False)
    summarise(folds).to_csv(RESULTS / "cv_summary.csv", index=False, float_format="%.6g")
    retry_lifelines(folds, args.repeats).to_csv(RESULTS / "cv_lifelines_retry.csv", index=False)
    print(summarise(folds).to_string())


if __name__ == "__main__":
    main()
