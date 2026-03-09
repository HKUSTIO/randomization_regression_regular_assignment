import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.regression_observational import (
    estimate_ate_blocking,
    estimate_ate_ipw,
    estimate_ate_matching,
    estimate_ate_regression_imputation,
    estimate_ols_ate,
    estimate_propensity_score_logit,
    manual_hc2_se_binary_treatment,
)


def _fit_for_manual(data: pd.DataFrame, model_key: str):
    if model_key == "no_covariate":
        return data, smf.ols("y ~ z", data=data).fit()
    if model_key == "linear":
        return data, smf.ols("y ~ z + x", data=data).fit()
    if model_key == "exponential":
        return data, smf.ols("y ~ z + I(np.exp(x))", data=data).fit()
    design = data.copy()
    design["x_dot"] = np.exp(design["x"]) - math.exp(0.5)
    return design, smf.ols("y ~ z + x_dot + z:x_dot", data=design).fit()


def main() -> None:
    config = json.loads((ROOT / "config" / "assignment.json").read_text(encoding="utf-8"))
    cleaned_dir = ROOT / "cleaned"
    output_dir = ROOT / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    potential_rand = pd.read_csv(cleaned_dir / "potential_outcomes_randomized.csv")
    observed_rand = pd.read_csv(cleaned_dir / "observed_data_randomized.csv")
    potential_obs = pd.read_csv(cleaned_dir / "potential_outcomes_observational.csv")
    observed_obs = pd.read_csv(cleaned_dir / "observed_data_observational.csv")

    model_keys = ["no_covariate", "linear", "exponential", "correctly_specified"]
    ols_results = {k: estimate_ols_ate(observed_rand, k) for k in model_keys}

    manual_ses = {}
    for key in model_keys:
        design, fit = _fit_for_manual(observed_rand, key)
        manual_ses[key] = float(manual_hc2_se_binary_treatment(design, fit.resid, int(fit.df_resid)))

    propensity = estimate_propensity_score_logit(observed_obs)
    obs_estimators = {
        "regression_imputation": float(estimate_ate_regression_imputation(observed_obs)),
        "ipw": float(estimate_ate_ipw(observed_obs, propensity)),
        "blocking": float(estimate_ate_blocking(observed_obs, propensity, int(config["observational"]["n_blocks"]))),
        "matching": float(estimate_ate_matching(observed_obs, int(config["observational"]["matching_ratio"]))),
    }

    results = {
        "randomized_sample_tau": float((potential_rand["y1"] - potential_rand["y0"]).mean()),
        "randomized_ols_tau": {k: float(v["tau_hat"]) for k, v in ols_results.items()},
        "randomized_hc2_se": {k: float(v["se_hc2"]) for k, v in ols_results.items()},
        "randomized_manual_se": manual_ses,
        "observational_true_tau": float((potential_obs["y1"] - potential_obs["y0"]).mean()),
        "observational_estimators": obs_estimators,
    }

    (output_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
