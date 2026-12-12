"""Convergence diagnostics of the optimisers on every dataset.

Usage: python scripts/convergence.py

Newton–Raphson (math.md §6): objective gap f(beta_t) - f* and squared Newton
decrement per iteration, which shrink quadratically near the optimum.

Writes results/convergence_newton.csv and results/figures/convergence_newton.png.
"""

from __future__ import annotations

from pathlib import Path

from survopt.data import DATASETS, load_dataset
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


if __name__ == "__main__":
    main()
