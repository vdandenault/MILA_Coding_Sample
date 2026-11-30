import tempfile
import unittest
from pathlib import Path

from serving_sim.experiments import load_experiment_config, validate_windows


class ExperimentConfigTests(unittest.TestCase):
    def test_yaml_overrides_packaged_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trial.yaml"
            path.write_text("scheduler:\n  risk_budget: 0.05\n", encoding="utf-8")
            config = load_experiment_config(path)
        self.assertEqual(config.scheduler.risk_budget, 0.05)
        self.assertEqual(list(config.simulation.initial_models), ["small", "large"])
        validate_windows(config)

    def test_rejects_overlapping_validation_window(self):
        config = load_experiment_config()
        config.data.windows.validation.start_us = config.data.windows.train.duration_us - 1
        with self.assertRaisesRegex(ValueError, "overlapping validation"):
            validate_windows(config)


if __name__ == "__main__":
    unittest.main()
