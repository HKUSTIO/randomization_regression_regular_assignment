# Randomization Regression and Regular Assignment Exercise

This assignment has two designs, each following the same concise flow as the original course notes: set parameters, generate potential outcomes, apply assignment, and analyze observed data with clear estimators.

## Learning goals

Implement simulation-based treatment-effect analysis for randomized and observational settings, connect formulas to code, and produce reproducible outputs through the pipeline.

## Project structure

```text
randomization_regression_regular_assignment/
|-- .github/workflows/classroom.yml
|-- config/assignment.json
|-- input/
|-- cleaned/
|-- output/
|-- report/solution.qmd
|-- scripts/
|   |-- run_cleaning.py
|   |-- run_analysis.py
|   |-- run_pipeline.py
|   `-- run_assignment.py
|-- src/
|   |-- __init__.py
|   `-- regression_observational.py
|-- tests/
|   |-- test_core.py
|   |-- test_report.py
|   `-- test_workflow_modifiable.py
|-- pyproject.toml
`-- README.md
```

## Setting and tasks

### Part I. Randomized Experiment: Regression Analysis

#### 1) Setting constants and parameters
Use `config/assignment.json` (`randomized`, `seed_randomized_population`, `seed_randomized_assignment`) as the only source of constants. Main parameters are `n_total`, `n_treated`, `tau_population`, `sd_y0`, `sd_y1`.

#### 2) Generating potential outcomes
Generate
$$
X_i \sim \mathcal{N}(0,1),
$$
$$
Y_i(0) \sim \mathcal{N}(\exp(X_i)-\exp(1/2),\sigma_0^2),
$$
$$
Y_i(1) \sim \mathcal{N}(\tau,\sigma_1^2).
$$
Implement in `generate_randomized_potential_outcomes(config)`.
Output contract: `unit_id, x, y0, y1`.
Pipeline usage: `run_cleaning.py` writes `cleaned/potential_outcomes_randomized.csv`.

#### 3) Complete random assignment and realized outcomes
Assign exactly `n_treated` units to treatment and compute
$$
Y_i = Z_iY_i(1) + (1-Z_i)Y_i(0).
$$
Implement in `assign_treatment_complete_randomization(potential, n_treated, seed)`.
Output contract: `unit_id, x, z, y`.
Pipeline usage: `run_cleaning.py` writes `cleaned/observed_data_randomized.csv`.

#### 4) Regression analysis tasks
Estimate treatment effect with four specifications:
`y ~ z`, `y ~ z + x`, `y ~ z + exp(x)`, and correctly specified model with
$$
\dot X_i = \exp(X_i)-\exp(1/2), \quad y ~ z + x_dot + z:x_dot.
$$
Implement in `estimate_ols_ate(data, model_key)` and return `tau_hat`, `se_hc2`.

Statistical package requirement for this task:
Use `statsmodels.formula.api.ols` and HC2 via `fit.get_robustcov_results(cov_type="HC2")`.

#### 5) Manual robust standard error task
Implement `manual_hc2_se_binary_treatment(data, residuals, df_resid)` using the manual binary-treatment robust-variance formula.
This is a direct formula implementation task, not a model-fitting package task.

### Part II. Observational Study: Regular Assignment Mechanism

#### 1) Setting constants and parameters
Use `config/assignment.json` (`observational`, `seed_observational_population`, `seed_observational_assignment`). Main parameters are `n_total`, `beta_t`, `beta_c`, `sd_eps`, `n_blocks`, `matching_ratio`.

#### 2) Generating potential outcomes
Generate
$$
Y_i(0)=\beta_{c0}+\beta_{c1}X_i+\epsilon_{0i},
$$
$$
Y_i(1)=\beta_{t0}+\beta_{t1}X_i+\epsilon_{1i}.
$$
Implement in `generate_observational_potential_outcomes(config)`.
Output contract: `unit_id, x, y0, y1`.
Pipeline usage: `run_cleaning.py` writes `cleaned/potential_outcomes_observational.csv`.

#### 3) Regular assignment mechanism and observed outcomes
Assign treatment with
$$
e(X_i)=\frac{\exp(X_i)}{1+\exp(X_i)}, \quad Z_i \sim \mathrm{Bernoulli}(e(X_i)).
$$
Then compute observed outcomes.
Implement in `assign_treatment_regular_mechanism(potential, seed)`.
Output contract: `unit_id, x, e, z, y`.
Pipeline usage: `run_cleaning.py` writes `cleaned/observed_data_observational.csv`.

#### 4) Estimation tasks and function-level logic
Implement the estimator functions below, with the listed logic.

1. `estimate_ate_regression_imputation(data)`:
Logic: fit `y ~ x * z`, build treated/control counterfactual designs, predict `Y(1)` and `Y(0)`, average the difference.
Helpers: `_fit_imputation_model`, `_build_counterfactual_designs`, `_predict_counterfactual_outcomes`.
Package requirement: `statsmodels` OLS.

2. `estimate_propensity_score_logit(data)`:
Logic: fit logit `z ~ x`, predict propensity, clip away from 0 and 1.
Helpers: `_fit_propensity_model`, `_clip_propensity`.
Package requirement: `statsmodels` GLM Binomial.

3. `estimate_ate_ipw(data, propensity)`:
Logic: compute normalized inverse-probability weights and treated-minus-control weighted mean.
Helper: `_compute_ipw_weights`.

4. `estimate_ate_blocking(data, propensity, n_blocks)`:
Logic: form propensity quantile blocks, compute within-block treated-control differences, aggregate by block size.
Helpers: `_build_block_dataframe`, `_compute_block_differences`.

5. `estimate_ate_matching(data, ratio)`:
Logic: nearest-neighbor matching on `x`; for each treated unit compute treated-minus-matched-control outcome; average effects.
Helpers: `_split_treated_control`, `_compute_matched_effects`.

## Pipeline outputs and workflow

`run_cleaning.py` creates cleaned datasets for both parts. `run_analysis.py` computes finite-sample truths and all estimators, then writes `output/results.json`. `run_pipeline.py` runs both steps in sequence.

Workflow: run `uv sync`, implement `src/regression_observational.py`, run `uv run python scripts/run_pipeline.py`, render `uv run quarto render report/solution.qmd`, then commit and push.

## Grading policy

Grading checks formula correctness, assignment behavior, output-column contracts, model-based tasks (HC2 and logit), manual-calculation tasks, required output files, `results.json` keys, and report rendering.