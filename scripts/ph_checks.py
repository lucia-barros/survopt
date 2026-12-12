"""Proportional-hazards checks with scaled Schoenfeld residuals (docs/math.md §11).

For every dataset an unpenalised Cox model (Efron ties) is fitted to all the data
and the Grambsch–Therneau test with the rank time transform (eq. 11.3) is computed
for each covariate. The tests are reported whether they pass or fail; a small
p-value is evidence against proportional hazards for that covariate in this
model, and a large one is not proof of proportionality. No multiplicity correction
is applied; the Bonferroni threshold per dataset is listed for reference.

Outputs: results/ph_tests.csv and results/figures/ph_residuals.png (scaled
residuals against event-time rank, with a running mean, for the covariate with the
smallest p-value in each dataset).

Usage: python scripts/ph_checks.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _experiments import DATASET_NAMES, FIGURES, RESULTS, load

from survopt.newton import fit_newton
from survopt.residuals import proportional_hazards_test


def running_mean(values: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def main() -> None:
    rows, worst = [], {}
    for dataset in DATASET_NAMES:
        data = load(dataset)
        fit = fit_newton(data.X, data.time, data.event, ties="efron")
        test = proportional_hazards_test(data.X, data.time, data.event, fit)
        p = data.X.shape[1]
        for j, name in enumerate(data.feature_names):
            rows.append(
                {
                    "dataset": dataset,
                    "covariate": name,
                    "coef": fit.coef[j],
                    "statistic": test.statistic[j],
                    "p_value": test.p_value[j],
                    "bonferroni_threshold": 0.05 / p,
                    "rejects_at_0.05": bool(test.p_value[j] < 0.05),
                    "rejects_bonferroni": bool(test.p_value[j] < 0.05 / p),
                }
            )
        j = int(np.argmin(test.p_value))
        worst[dataset] = (data.feature_names[j], test.scaled_residuals[:, j], test.p_value[j])
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "ph_tests.csv", index=False, float_format="%.6g")

    fig, axes = plt.subplots(1, len(worst), figsize=(4 * len(worst), 3.4))
    for ax, (dataset, (name, residual, p_value)) in zip(axes, worst.items(), strict=True):
        rank = np.arange(1, residual.size + 1)
        window = max(5, residual.size // 10)
        ax.scatter(rank, residual, s=4, alpha=0.4)
        smooth = running_mean(residual, window)
        ax.plot(rank[window // 2 : window // 2 + smooth.size], smooth, "r-", lw=2)
        ax.set(title=f"{dataset}: {name}\np = {p_value:.2g}", xlabel="event-time rank")
    axes[0].set_ylabel(r"scaled Schoenfeld residual ($\approx \beta_j(t)$)")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "ph_residuals.png", dpi=150)
    print(table.to_string())


if __name__ == "__main__":
    main()
