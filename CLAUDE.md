# Instructions for AI-assisted sessions (Claude Code) — SurvOpt

This file tells every Claude Code session how to work in this repository. Read it fully before doing anything, and re-read `PROGRESS.md` at the start of every session.

## Project in one paragraph

SurvOpt implements penalized Cox proportional-hazards regression from scratch: the partial likelihood with tied event times (Breslow and Efron), its gradient and Hessian, risk-set sums in O(n log n), Newton–Raphson with line search, cyclic coordinate descent for the elastic net with warm starts, strong screening rules and KKT checks, the Breslow baseline hazard, and survival-model metrics (Harrell's and Uno's C-index, integrated Brier score, calibration). It is validated against lifelines and scikit-survival and applied to public clinical survival datasets. It is a portfolio project for Lucía's application to the EPFL MSc in Data Science: it must demonstrate optimization, numerical linear algebra, algorithms, probability and statistics, and software engineering, at a quality a demanding professor of optimization and statistics would accept.

## Working mode: autonomous

Claude Code implements the whole project, end to end, without waiting for approval between phases. Lucía reviews the result. Stop and ask only in the cases listed under "Stop and ask".

## Language

- Repository files (code, comments, docs, commit messages, README): **English**.
- Messages to Lucía: **Spanish**.

## Phases and exit criteria

Work through the phases in order. A phase is finished only when its exit criterion is met and recorded in `PROGRESS.md`.

| Phase | Content | Exit criterion |
|---|---|---|
| 0. Mathematics | `docs/math.md`: partial likelihood with Breslow and Efron ties, gradient, Hessian (full and diagonal), the elastic-net objective, its KKT conditions, the strong rule, the Breslow estimator, the O(n log n) risk-set algorithm, metric definitions | Every formula derived step by step, with the notation used in the code |
| 1. Scaffold + data | `pyproject.toml`, CI, formatting and linting; loaders for the public datasets with validation; a seeded synthetic generator with known coefficients (exponential and Weibull baselines, independent censoring at a chosen rate) | Loaders reject invalid data (non-positive times, non-boolean events, missing values); generator reproduces its configured censoring rate within tolerance |
| 2. Risk sets + likelihood | Sorting, cumulative sums, tie handling; partial log-likelihood, gradient, Hessian | Identical to a naive O(n^2) oracle on random data with heavy ties; gradient and Hessian match central finite differences in float64; timing shows O(n log n) scaling |
| 3. Newton–Raphson | Unpenalized and ridge Newton with backtracking line search, convergence diagnostics, detection of non-convergence (separation) | Coefficients, log-likelihood and standard errors match lifelines within tolerance on every dataset; quadratic convergence visible near the optimum |
| 4. Elastic-net path | Cyclic coordinate descent with proximal (soft-threshold) updates, regularization path with warm starts, strong rules, KKT check and re-fit after violations | KKT conditions hold at every lambda; zero undetected strong-rule violations; path matches scikit-survival's `CoxnetSurvivalAnalysis` within tolerance |
| 5. Baseline hazard + metrics | Breslow estimator, individual survival curves, Harrell's and Uno's C-index, time-dependent AUC, integrated Brier score, calibration at a fixed horizon | Every metric matches scikit-survival (or lifelines) on the same inputs |
| 6. Experiments + README | Repeated stratified cross-validation, bootstrap confidence intervals, baselines, stability selection, proportional-hazards checks, coefficient recovery on synthetic data, scaling benchmark, walkthrough documents | Every number in the README is produced by one documented command |

Out of scope: time-varying covariates, competing risks, frailty models, deep survival models, GPU code. Do not add them.

## Technical standards

- Python 3.11+, `pyproject.toml`, `src/` layout, type hints on public functions, docstrings with shapes and units.
- Pure NumPy/SciPy for the core; Numba allowed only for inner loops that profiling shows to matter, with the NumPy version kept as reference.
- Every public function documents its inputs (shapes, dtypes, how ties and censoring are encoded), outputs and failure modes. Invalid input raises a clear exception; no silent coercion.
- Code is written to be read: small functions, meaningful names, comments that explain *why*, a reference to the equation number in `docs/math.md` next to each formula.
- Deterministic: every random operation takes an explicit seed or `numpy.random.Generator`.
- Formatting and linting with `ruff`; CI on GitHub Actions (`ubuntu-latest`) runs lint and tests on every push.
- Development environment: Windows laptop with WSL2 (Ubuntu). No GPU.

## Pre-approved dependencies

Core: `numpy`, `scipy`. Optional speed-up: `numba`.
References and data: `scikit-survival`, `lifelines`, `scikit-learn`, `pandas`.
Tooling: `pytest`, `hypothesis`, `ruff`, `matplotlib`.
Pin exact versions in `requirements.txt`. Anything else: stop and ask.

## Data

- Only public datasets distributed with scikit-survival or lifelines, for example `load_gbsg2` (breast cancer), `load_whas500` (heart attack), `load_veterans_lung_cancer`, `load_flchain`, and lifelines' `rossi`. Record each dataset's source, size, censoring rate and required citation in `data/README.md`.
- Never use, copy or reference data or code from Lucía's TFG, CITMAGA, UCL, the hospital, her MRI work or any other private source.
- Synthetic data must come from a documented, seeded script.
- Results are methodological. Never present a coefficient or a selected variable as a clinical finding.

## Validation (nothing is "done" without this)

1. Risk sets: identical to the O(n^2) oracle, including all-tied, no-ties, all-censored and single-event inputs.
2. Derivatives: gradient and Hessian against central finite differences in float64; Hypothesis-generated inputs.
3. Optimality: Newton solutions satisfy the gradient condition to tolerance; elastic-net solutions satisfy KKT at every lambda of the path.
4. External agreement: lifelines for unpenalized and ridge fits; scikit-survival for the elastic-net path and every metric. Tolerances stated and justified in the test.
5. Convergence: plots of objective gap versus iteration showing quadratic convergence for Newton and monotone decrease for coordinate descent.
6. Statistics: repeated stratified cross-validation (stratified by event), bootstrap confidence intervals for C-index and integrated Brier score, comparison with Kaplan–Meier, unpenalized Cox (lifelines) and Random Survival Forest (scikit-survival). Hyperparameters chosen only on training folds.
7. Assumptions: proportional hazards checked with scaled Schoenfeld residuals and reported, including where it fails.
8. Synthetic recovery: on data with known coefficients, estimates converge to the truth as n grows, with confidence-interval coverage close to nominal.
9. Honesty: the README states where SurvOpt is slower or less general than the reference libraries and why. No cherry-picked runs. Never write a number by hand: results files are generated by scripts and the README quotes them.

## Documentation for Lucía

Alongside the code, write `docs/walkthrough/` with one file per module (risk sets, likelihood and derivatives, Newton, coordinate descent and screening, baseline hazard and metrics, experiments). Each file explains, in English, what the module does, the key invariant, a small worked example with numbers (for example five patients, two tied deaths, one censored), the complexity, and the test that proves it. These files must let Lucía understand and explain the project without reading every line of code.

## Git workflow

- One branch per phase (`phase-2-risksets`, …). Small, focused commits with imperative English messages; one commit per meaningful step, so the history shows how the project was built. Never squash the project into one commit.
- Run the full test suite before every commit. Before committing, check `git status` and `git diff --staged`; commit only project files.
- Push the branch, check that CI is green, then merge into `main` with a merge commit.
- Never force-push to `main`. Never change repository visibility or settings.

## Progress log

Keep `PROGRESS.md` up to date after every phase and before ending any session: what is done, test status, open problems, next step. A new session must be able to continue from this file alone.

## Stop and ask

- A dependency outside the pre-approved list.
- A licence or data-access problem.
- A test that still fails after a serious, documented attempt to fix it. Record it in `PROGRESS.md` under "Known issues" before stopping.

## Claims and attribution

- Never claim in the README, docs or commit messages that something works, is faster or is correct unless a test or benchmark in the repository shows it. List limitations explicitly.
- The README includes a short "Development" note stating that the project was developed with AI assistance (Claude Code). Add "reviewed by Lucía" only once she has reviewed it.
