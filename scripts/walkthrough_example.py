"""Print every number used in the worked examples of docs/walkthrough/.

Usage: python scripts/walkthrough_example.py

Five patients, one binary covariate x, beta = log 2 (so every relative risk w is
1 or 2): two tied deaths at t = 2, one censoring at t = 2, one death at t = 4 and
one censoring at t = 6.
"""

from __future__ import annotations

import numpy as np

from survopt.baseline import breslow_estimator
from survopt.elasticnet import elastic_net_path, lambda_max
from survopt.likelihood import CoxState
from survopt.metrics import concordance_harrell
from survopt.newton import fit_newton
from survopt.risksets import build_risk_sets, event_group_sums, reverse_cumsum, risk_set_sums

TIME = np.array([4.0, 2.0, 6.0, 2.0, 2.0])
EVENT = np.array([True, True, False, False, True])
X = np.array([[1.0], [0.0], [0.0], [1.0], [1.0]])
BETA = np.array([np.log(2.0)])


def main() -> None:
    np.set_printoptions(precision=6, suppress=True)
    print("time  =", TIME)
    print("event =", EVENT)
    print("x     =", X[:, 0])
    print("w = exp(x * log 2) =", np.exp(X @ BETA))
    for ties in ("breslow", "efron"):
        rs = build_risk_sets(TIME, EVENT, ties)
        state = CoxState.from_eta(X @ BETA, rs)
        w = np.exp(X @ BETA)  # unshifted, for readability
        print(f"\n== {ties} ==")
        print("sorted order (0-based)      :", rs.order)
        print("event times tau_k           :", rs.event_times)
        print("d_k                         :", rs.n_events)
        print("start[k]                    :", rs.start)
        print("w in sorted order           :", w[rs.order])
        print("reverse cumsum of sorted w  :", reverse_cumsum(w[rs.order]))
        print("S0_k (risk-set sums of w)   :", risk_set_sums(w, rs))
        print("T0_k (tied-event sums of w) :", event_group_sums(w, rs))
        print(
            "pairs (k, c_kr)             :",
            list(zip(rs.pair_group.tolist(), rs.pair_c.tolist(), strict=True)),
        )
        print("phi_kr (unshifted)          :", state.phi * np.exp(state.shift))
        print("a_i                         :", state.a * np.exp(-state.shift))
        print("residual delta - w a        :", state.residual)
        print("log-likelihood              :", round(state.loglik, 6))
        print("gradient                    :", state.gradient(X))
        print("Hessian                     :", state.hessian(X))


def newton_example() -> None:
    """Walkthrough 3: Newton iterations on the five-patient example (Efron ties)."""
    result = fit_newton(X, TIME, EVENT, ties="efron", tol=0.0, gradient_tol=0.0)
    print("\n== Newton-Raphson, Efron ties, from beta = 0 ==")
    for h in result.history:
        print(
            f"iteration {h.iteration}: objective {h.objective:.10f}  "
            f"decrement^2 {h.newton_decrement_sq:.3e}  step {h.step_size}"
        )
    print("beta_hat =", np.round(result.coef, 6), " se =", np.round(result.standard_errors, 6))
    print("status   =", result.status)


def lasso_example() -> None:
    """Walkthrough 4: lasso by coordinate descent on the five-patient example (Breslow)."""
    lam_max = lambda_max(X, TIME, EVENT, l1_ratio=1.0, ties="breslow")
    rs = build_risk_sets(TIME, EVENT, "breslow")
    score0 = CoxState.from_eta(np.zeros(5), rs).gradient(X)[0] / 5
    print("\n== Lasso (l1_ratio = 1), Breslow ties ==")
    print(f"scaled score at beta = 0: s(0) = {score0:.6f}  ->  lambda_max = |s(0)| = {lam_max:.6f}")
    path = elastic_net_path(
        X,
        TIME,
        EVENT,
        l1_ratio=1.0,
        ties="breslow",
        lambdas=[lam_max, lam_max / 2, lam_max / 10],
        tol=1e-12,
        trace_at=[1],
    )
    for lam, beta, kkt in zip(path.lambdas, path.coefs, path.kkt_max_violation, strict=True):
        print(f"lambda = {lam:.6f}: beta = {beta[0]:.6f}  (max KKT violation {kkt:.1e})")
    print(
        "F after each accepted update at lambda_max / 2:",
        [round(float(v), 8) for v in path.traces[1]],
    )


def metrics_example() -> None:
    """Walkthrough 5: Breslow baseline, survival curves and Harrell's C on the example."""
    eta = X @ BETA
    base = breslow_estimator(eta, TIME, EVENT)
    print("\n== Breslow baseline at beta = log 2 ==")
    print("event times              :", base.event_times)
    print("Lambda0 at event times   :", base.cumulative_hazard)
    grid = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    print("grid                     :", grid)
    print("S(t | x = 0) on grid     :", base.survival(np.array([0.0]), grid)[0])
    print("S(t | x = 1) on grid     :", base.survival(np.array([np.log(2.0)]), grid)[0])
    c = concordance_harrell(TIME, EVENT, eta)
    print(
        f"Harrell's C with risk = x log 2: {c.cindex:.6f} "
        f"(concordant {c.concordant}, discordant {c.discordant}, tied risk {c.tied_risk}, "
        f"comparable {c.comparable})"
    )


if __name__ == "__main__":
    main()
    newton_example()
    lasso_example()
    metrics_example()
