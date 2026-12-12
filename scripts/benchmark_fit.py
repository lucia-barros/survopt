"""Wall-clock comparison of SurvOpt with lifelines and scikit-survival.

Synthetic data (p = 10, AR(1) rho 0.3, 30% censoring, times rounded to 0.01 so that
ties occur). Each configuration is timed 3 times and the median is reported, on the
same machine and in the same process. The maximum absolute coefficient difference
between the two implementations is reported alongside each timing.

* Unpenalised Cox, Efron ties: SurvOpt ``fit_newton`` vs lifelines ``CoxPHFitter``.
* Elastic-net path, Breslow ties, l1_ratio 0.5, 50 lambdas down to 0.01 lambda_max:
  SurvOpt ``elastic_net_path`` (pure NumPy) vs scikit-survival
  ``CoxnetSurvivalAnalysis`` (compiled C++ coordinate descent), same lambdas,
  standardised covariates.

Output: results/benchmark_fit.csv. Timings depend on the machine; the README quotes
the ratio and the machine description recorded in the file.

Usage: python scripts/benchmark_fit.py
"""

from __future__ import annotations

import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
from _experiments import RESULTS

from survopt.elasticnet import elastic_net_path, lambda_max
from survopt.newton import fit_newton
from survopt.synthetic import simulate_cox

SEED = 20240605
P = 10
COX_SIZES = [1_000, 10_000, 100_000]
PATH_SIZES = [1_000, 10_000, 50_000]
N_LAMBDAS = 50
L1_RATIO = 0.5
REPEATS = 3


def data(n):
    beta = np.zeros(P)
    beta[:4] = [0.5, -0.5, 0.25, -0.25]
    sim = simulate_cox(
        n,
        beta,
        rng=np.random.default_rng([SEED, n]),
        rho=0.3,
        censoring_rate=0.3,
        time_resolution=0.01,
    )
    Z = (sim.X - sim.X.mean(0)) / sim.X.std(0)
    return Z, sim.time, sim.event


def median_time(function):
    times, result = [], None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def cox_rows():
    from lifelines import CoxPHFitter

    rows = []
    for n in COX_SIZES:
        Z, t, e = data(n)
        frame = pd.DataFrame(Z, columns=[f"x{j}" for j in range(P)])
        frame["time"], frame["event"] = t, e
        ours, fit = median_time(lambda Z=Z, t=t, e=e: fit_newton(Z, t, e, ties="efron"))
        theirs, ref = median_time(lambda frame=frame: CoxPHFitter().fit(frame, "time", "event"))
        rows.append(
            {
                "task": "cox_efron",
                "n": n,
                "p": P,
                "survopt_seconds": ours,
                "reference": "lifelines CoxPHFitter",
                "reference_seconds": theirs,
                "max_abs_coef_difference": float(np.max(np.abs(fit.coef - ref.params_.to_numpy()))),
            }
        )
        print(rows[-1], flush=True)
    return rows


def path_rows():
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv

    rows = []
    for n in PATH_SIZES:
        Z, t, e = data(n)
        lam_max = lambda_max(Z, t, e, L1_RATIO, "breslow")
        lambdas = lam_max * np.logspace(0, -2, N_LAMBDAS)
        y = Surv.from_arrays(e, t)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ours, path = median_time(
                lambda Z=Z, t=t, e=e, lambdas=lambdas: elastic_net_path(
                    Z, t, e, l1_ratio=L1_RATIO, lambdas=lambdas, tol=1e-8
                )
            )
            theirs, ref = median_time(
                lambda Z=Z, y=y, lambdas=lambdas: CoxnetSurvivalAnalysis(
                    l1_ratio=L1_RATIO,
                    alphas=lambdas,
                    normalize=False,
                    tol=1e-9,
                    max_iter=1_000_000,
                ).fit(Z, y)
            )
        rows.append(
            {
                "task": f"elastic_net_path_{N_LAMBDAS}_lambdas",
                "n": n,
                "p": P,
                "survopt_seconds": ours,
                "reference": "scikit-survival CoxnetSurvivalAnalysis",
                "reference_seconds": theirs,
                # Coxnet stops the path early once the deviance stops changing;
                # compare over the lambdas both computed.
                "max_abs_coef_difference": float(
                    np.max(np.abs(path.coefs[: ref.coef_.shape[1]] - ref.coef_.T))
                ),
                "reference_lambdas_computed": ref.coef_.shape[1],
            }
        )
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    table = pd.DataFrame(cox_rows() + path_rows())
    table["survopt_over_reference"] = table["survopt_seconds"] / table["reference_seconds"]
    table["machine"] = f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs"
    table["python"] = platform.python_version()
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "benchmark_fit.csv", index=False, float_format="%.6g")
    print(table.to_string())


if __name__ == "__main__":
    main()
