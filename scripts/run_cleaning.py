import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.regression_observational import (
    assign_treatment_complete_randomization,
    assign_treatment_regular_mechanism,
    generate_observational_potential_outcomes,
    generate_randomized_potential_outcomes,
)


def main() -> None:
    config = json.loads((ROOT / "config" / "assignment.json").read_text(encoding="utf-8"))
    cleaned_dir = ROOT / "cleaned"
    cleaned_dir.mkdir(parents=True, exist_ok=True)

    potential_rand = generate_randomized_potential_outcomes(config)
    observed_rand = assign_treatment_complete_randomization(
        potential=potential_rand,
        n_treated=int(config["randomized"]["n_treated"]),
        seed=int(config["seed_randomized_assignment"]),
    )

    potential_obs = generate_observational_potential_outcomes(config)
    observed_obs = assign_treatment_regular_mechanism(
        potential=potential_obs,
        seed=int(config["seed_observational_assignment"]),
    )

    potential_rand.to_csv(cleaned_dir / "potential_outcomes_randomized.csv", index=False)
    observed_rand.to_csv(cleaned_dir / "observed_data_randomized.csv", index=False)
    potential_obs.to_csv(cleaned_dir / "potential_outcomes_observational.csv", index=False)
    observed_obs.to_csv(cleaned_dir / "observed_data_observational.csv", index=False)


if __name__ == "__main__":
    main()
