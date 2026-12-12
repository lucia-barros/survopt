"""Timing of the risk-set algorithm: O(n log n) fast path versus the O(n^2) oracle.

Usage: python scripts/benchmark_risksets.py

Writes results/scaling_risksets.csv, results/scaling_risksets.json (fitted log-log
slopes) and results/figures/scaling_risksets.png. Times are wall-clock medians of
repeated runs on the machine that runs the script; only the slopes are meant to be
compared across machines.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from survopt.likelihood import CoxState  # noqa: E402
from survopt.risksets import build_risk_sets  # noqa: E402
from survopt.synthetic import simulate_cox  # noqa: E402
from tests import oracles  # noqa: E402

P = 10
SEED = 20260101


def median_time(fn, repeats, *args):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def evaluate(eta, rs, X):
    return CoxState.from_eta(eta, rs).gradient(X)


def evaluate_oracle(beta, data):
    oracles.log_likelihood(beta, data.X, data.time, data.event, "efron")
    oracles.gradient(beta, data.X, data.time, data.event, "efron")


def main() -> None:
    rng = np.random.default_rng(SEED)
    beta = rng.normal(scale=0.3, size=P)
    rows = []
    fast_sizes = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
    oracle_sizes = [100, 200, 400, 800, 1_600]
    for n in fast_sizes:
        data = simulate_cox(n, beta, rng=rng, censoring_rate=0.3)
        repeats = 7 if n <= 100_000 else 3
        t_build = median_time(build_risk_sets, repeats, data.time, data.event, "efron")
        rs = build_risk_sets(data.time, data.event, "efron")
        eta = data.X @ beta
        t_eval = median_time(evaluate, repeats, eta, rs, data.X)
        rows.append({"method": "fast", "n": n, "build_s": t_build, "loglik_grad_s": t_eval})
        print(f"fast   n={n:>9,d}  sort {t_build:.4f}s  loglik+grad {t_eval:.4f}s")
    for n in oracle_sizes:
        data = simulate_cox(n, beta, rng=rng, censoring_rate=0.3)
        t = median_time(evaluate_oracle, 3, beta, data)
        rows.append({"method": "oracle", "n": n, "build_s": float("nan"), "loglik_grad_s": t})
        print(f"oracle n={n:>9,d}  loglik+grad {t:.4f}s")

    def slope(method, column, min_n=0):
        pts = [(r["n"], r[column]) for r in rows if r["method"] == method and r["n"] >= min_n]
        x, y = np.log([q[0] for q in pts]), np.log([q[1] for q in pts])
        return float(np.polyfit(x, y, 1)[0])

    # Small n is dominated by Python overhead; fit the slope on n >= 10^4.
    summary = {
        "p": P,
        "fast_loglik_grad_slope_n_ge_1e4": slope("fast", "loglik_grad_s", 10_000),
        "fast_sort_slope_n_ge_1e4": slope("fast", "build_s", 10_000),
        "oracle_loglik_grad_slope": slope("oracle", "loglik_grad_s"),
    }
    out = ROOT / "results"
    with open(out / "scaling_risksets.csv", "w") as fh:
        fh.write("method,n,build_s,loglik_grad_s\n")
        for r in rows:
            fh.write(f"{r['method']},{r['n']},{r['build_s']:.6g},{r['loglik_grad_s']:.6g}\n")
    (out / "scaling_risksets.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for method, label, marker in [
        ("fast", "SurvOpt O(n log n)", "o"),
        ("oracle", "naive O(n²)", "s"),
    ]:
        pts = [(r["n"], r["loglik_grad_s"]) for r in rows if r["method"] == method]
        ax.loglog(*zip(*pts, strict=True), marker=marker, label=label)
    ax.set_xlabel("n (observations)")
    ax.set_ylabel(f"seconds per log-likelihood + gradient (p = {P})")
    ax.set_title("Risk-set algorithm scaling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "figures" / "scaling_risksets.png", dpi=150)


if __name__ == "__main__":
    main()
