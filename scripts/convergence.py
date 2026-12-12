"""Convergence diagnostics of the optimisers on every dataset.

Usage: python scripts/convergence.py

Newton–Raphson (math.md §6): objective gap f(beta_t) - f* and squared Newton
decrement per iteration, which shrink quadratically near the optimum.

Coordinate descent (math.md §7.3): the elastic-net objective F after every accepted
coordinate update at the middle lambda of a 30-value path (l1_ratio = 0.5,
standardised covariates), which must never increase.

Writes results/convergence_newton.csv, results/convergence_cd.csv,
results/convergence_cd_summary.json and the two figures in results/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from survopt.data import DATASETS, load_dataset
from survopt.elasticnet import elastic_net_path
from survopt.newton import fit_newton

ROOT = Path(__file__).resolve().parents[1]


def newton_traces():
    rows = []
    for name in DATASETS:
        data = load_dataset(name)
        # tol = 0: iterate until the decrement reaches the rounding level of f, so
        # that f* is the best attainable float64 value.
        result = fit_newton(data.X, data.time, data.event, tol=0.0, gradient_tol=0.0)
        f_star = min(h.objective for h in result.history)
        for h in result.history:
            rows.append(
                {
                    "dataset": name,
                    "iteration": h.iteration,
                    "objective_gap": h.objective - f_star,
                    "newton_decrement_sq": h.newton_decrement_sq,
                    "step_size": h.step_size,
                }
            )
    return rows


CD_LAMBDA_INDEX = 15


def cd_traces():
    rows, summary = [], {}
    for name in DATASETS:
        data = load_dataset(name)
        Z = (data.X - data.X.mean(axis=0)) / data.X.std(axis=0)
        path = elastic_net_path(
            Z,
            data.time,
            data.event,
            l1_ratio=0.5,
            n_lambdas=30,
            tol=1e-12,
            trace_at=[CD_LAMBDA_INDEX],
        )
        trace = np.array(path.traces[CD_LAMBDA_INDEX])
        increases = np.diff(trace)
        summary[name] = {
            "lambda": float(path.lambdas[CD_LAMBDA_INDEX]),
            "n_updates": int(trace.size - 1),
            "max_increase": float(max(increases.max(), 0.0)),
            "kkt_max_violation_on_path": float(path.kkt_max_violation.max()),
        }
        f_star = trace.min()
        for k, value in enumerate(trace):
            rows.append(
                {
                    "dataset": name,
                    "update": k,
                    "objective": float(value),
                    "objective_gap": float(value - f_star),
                }
            )
    return rows, summary


def plot_cd(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name in DATASETS:
        pts = [r for r in rows if r["dataset"] == name]
        ax.semilogy(
            [r["update"] for r in pts], [max(r["objective_gap"], 1e-16) for r in pts], label=name
        )
    ax.set_xlabel("accepted coordinate update")
    ax.set_ylabel("F(β) − F* (floored at 1e-16)")
    ax.set_title(f"Coordinate descent at path index {CD_LAMBDA_INDEX} (warm start)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_newton(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in DATASETS:
        pts = [r for r in rows if r["dataset"] == name]
        it = [r["iteration"] for r in pts]
        gap = [max(r["objective_gap"], 1e-17) for r in pts]
        dec = [max(r["newton_decrement_sq"], 1e-30) for r in pts]
        axes[0].semilogy(it, gap, marker="o", label=name)
        axes[1].semilogy(it, dec, marker="o", label=name)
    axes[0].set_title("Newton: objective gap f(β_t) − f*")
    axes[1].set_title("Newton: squared decrement λ²(β_t)")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("gap (floored at 1e-17 for display)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def write_csv(rows, path):
    keys = list(rows[0])
    with open(path, "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(
                ",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys)
            )
            fh.write("\n")


def main() -> None:
    rows = newton_traces()
    write_csv(rows, ROOT / "results" / "convergence_newton.csv")
    plot_newton(rows, ROOT / "results" / "figures" / "convergence_newton.png")
    print(f"wrote {len(rows)} Newton iterations")
    cd_rows, summary = cd_traces()
    write_csv(cd_rows, ROOT / "results" / "convergence_cd.csv")
    plot_cd(cd_rows, ROOT / "results" / "figures" / "convergence_cd.png")
    (ROOT / "results" / "convergence_cd_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
