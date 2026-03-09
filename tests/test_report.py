import json
from pathlib import Path


def test_output_files_exist_after_run():
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "cleaned" / "potential_outcomes_randomized.csv",
        root / "cleaned" / "observed_data_randomized.csv",
        root / "cleaned" / "potential_outcomes_observational.csv",
        root / "cleaned" / "observed_data_observational.csv",
        root / "output" / "results.json",
    ]
    for path in required:
        assert path.exists(), f"Missing file: {path}"


def test_results_json_keys():
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "output" / "results.json").read_text(encoding="utf-8"))
    required = {
        "randomized_sample_tau",
        "randomized_ols_tau",
        "randomized_hc2_se",
        "randomized_manual_se",
        "observational_true_tau",
        "observational_estimators",
    }
    assert required.issubset(results.keys())


def test_rendered_html_exists_and_contains_sections():
    root = Path(__file__).resolve().parents[1]
    html_path = root / "report" / "solution.html"
    assert html_path.exists(), "Missing report/solution.html."
    html = html_path.read_text(encoding="utf-8")
    required_strings = [
        "Randomized Experiment: Regression Analysis",
        "Observational Study: Regular Assignment Mechanism",
        "no_covariate",
        "matching",
    ]
    for token in required_strings:
        assert token in html
