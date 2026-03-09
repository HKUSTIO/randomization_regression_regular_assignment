import math

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.regression_observational import (
    assign_treatment_complete_randomization,
    assign_treatment_regular_mechanism,
    estimate_ate_blocking,
    estimate_ate_ipw,
    estimate_ate_matching,
    estimate_ate_regression_imputation,
    estimate_ols_ate,
    estimate_propensity_score_logit,
    generate_observational_potential_outcomes,
    generate_randomized_potential_outcomes,
    manual_hc2_se_binary_treatment,
)


def test_generate_randomized_potential_outcomes_shape():
    config = {
        "seed_randomized_population": 1,
        "randomized": {
            "n_total": 10,
            "n_treated": 5,
            "tau_population": 0.2,
            "sd_y0": 1.0,
            "sd_y1": 1.0,
        },
    }
    df = generate_randomized_potential_outcomes(config)
    assert list(df.columns) == ["unit_id", "x", "y0", "y1"]
    assert len(df) == 10


def test_assign_treatment_complete_randomization_count_and_columns():
    potential = pd.DataFrame(
        {
            "unit_id": [1, 2, 3, 4],
            "x": [0.0, 0.1, 0.2, 0.3],
            "y0": [0.0, 0.0, 0.0, 0.0],
            "y1": [1.0, 1.0, 1.0, 1.0],
        }
    )
    observed = assign_treatment_complete_randomization(potential, n_treated=2, seed=7)
    assert observed["z"].sum() == 2
    assert list(observed.columns) == ["unit_id", "x", "z", "y"]


def test_estimate_ols_ate_recovers_effect_on_fixed_data():
    rng = np.random.default_rng(123)
    x = rng.normal(size=1000)
    z = rng.binomial(1, 0.5, size=1000)
    y = 1.5 + 2.0 * z + 0.4 * x + rng.normal(scale=0.1, size=1000)
    df = pd.DataFrame({"x": x, "z": z, "y": y})

    out = estimate_ols_ate(df, "linear")
    assert abs(out["tau_hat"] - 2.0) < 0.05
    assert out["se_hc2"] > 0.0


def test_manual_hc2_se_binary_treatment_matches_formula():
    df = pd.DataFrame(
        {
            "z": [1, 1, 0, 0, 1, 0],
            "x": [0.0, 1.0, -1.0, 0.5, -0.5, 0.2],
            "y": [3.0, 4.0, 1.0, 2.0, 3.5, 1.5],
        }
    )
    fit = smf.ols("y ~ z", data=df).fit()
    se = manual_hc2_se_binary_treatment(df, fit.resid, int(fit.df_resid))

    z = df["z"].to_numpy(dtype=float)
    u = fit.resid.to_numpy(dtype=float)
    z_bar = float(z.mean())
    numer = np.sum(((z - z_bar) ** 2) * (u**2) / ((z_bar * (1 - z_bar)) ** 2))
    manual = math.sqrt(numer / (len(z) * fit.df_resid))
    assert np.isclose(se, manual)


def test_observational_generation_and_assignment_columns():
    config = {
        "seed_observational_population": 1,
        "seed_observational_assignment": 2,
        "observational": {
            "n_total": 20,
            "n_blocks": 4,
            "matching_ratio": 1,
            "beta_t": [1.0, 0.1],
            "beta_c": [0.0, 0.05],
            "sd_eps": 1.0,
        },
    }
    potential = generate_observational_potential_outcomes(config)
    observed = assign_treatment_regular_mechanism(potential, seed=2)
    assert list(potential.columns) == ["unit_id", "x", "y0", "y1"]
    assert list(observed.columns) == ["unit_id", "x", "e", "z", "y"]
    assert observed["e"].between(0.0, 1.0).all()


def test_observational_estimators_close_on_constant_effect_data():
    x = np.array([-1.2, -0.8, -0.3, 0.1, 0.4, 0.9, 1.2, 1.6])
    z = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y = 1.0 + 0.5 * x + 2.0 * z
    data = pd.DataFrame({"x": x, "z": z, "y": y})

    propensity = pd.Series([0.40, 0.42, 0.60, 0.62, 0.44, 0.46, 0.58, 0.64])
    p_hat = estimate_propensity_score_logit(data)

    reg_imp = estimate_ate_regression_imputation(data)
    ipw = estimate_ate_ipw(data, propensity)
    block = estimate_ate_blocking(data, propensity, n_blocks=2)
    match = estimate_ate_matching(data, ratio=1)

    assert p_hat.between(0.0, 1.0).all()
    assert np.isclose(reg_imp, 2.0)
    assert np.isclose(ipw, 2.0, atol=0.05)
    assert np.isclose(block, 2.0, atol=0.25)
    assert abs(match - 2.0) < 0.35



