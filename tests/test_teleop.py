"""Offline teleop config tests (no Isaac Sim boot required)."""
import unittest

from legged_training.teleop import keyboard_sensitivities


class TeleopTest(unittest.TestCase):
    def test_sensitivity_uses_scenario_command_bounds(self):
        scenario = {
            "vx_range": [-0.15, 0.15],
            "vy_range": [-0.08, 0.08],
            "wz_range": [-0.25, 0.25],
        }
        self.assertEqual(keyboard_sensitivities(scenario), (0.15, 0.08, 0.25))

    def test_positive_only_range_rejected(self):
        scenario = {
            "vx_range": [0.1, 0.2],
            "vy_range": [-0.08, 0.08],
            "wz_range": [-0.25, 0.25],
        }
        with self.assertRaisesRegex(ValueError, "including zero"):
            keyboard_sensitivities(scenario)

    def test_bad_finite_bounds_rejected(self):
        scenario = {
            "vx_range": [-float("inf"), 0.15],
            "vy_range": [-0.08, 0.08],
            "wz_range": [-0.25, 0.25],
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            keyboard_sensitivities(scenario)

    def test_zero_magnitude_rejected(self):
        scenario = {
            "vx_range": [0, 0],
            "vy_range": [-0.08, 0.08],
            "wz_range": [-0.25, 0.25],
        }
        with self.assertRaisesRegex(ValueError, "permit motion"):
            keyboard_sensitivities(scenario)


if __name__ == "__main__":
    unittest.main()
