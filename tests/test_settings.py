import unittest
from copy import deepcopy

from legged_training.settings import ROOT, SettingsError, load_experiment, load_yaml, resolve_config
from legged_training.contracts import observation_contract


class SettingsTest(unittest.TestCase):
    def test_example(self):
        cfg = load_experiment("static_residual_flat")
        self.assertEqual(cfg["controller"]["mode"], "static")
        self.assertEqual(cfg["simulation"]["num_envs"], 32)
        self.assertTrue(cfg["_paths"]["runtime"].endswith("static.yaml"))
        self.assertEqual(
            cfg["_robot"]["articulation_root_prim_path"],
            "/base_link/base_link",
        )

    def test_invalid(self):
        with self.assertRaises(SettingsError):
            load_experiment("not_an_experiment")

    def test_native_runtime_is_static(self):
        cfg = load_yaml(resolve_config("controllers", "static"))
        self.assertEqual(cfg["locomotion"]["control_mode"], "static")
        self.assertFalse(cfg["locomotion"]["contact_feedback"])
        self.assertTrue(cfg["safety"]["allow_residual"])
        self.assertGreater(cfg["locomotion"]["stance_controller"]["mass_kg"], 0)

    def test_scenario_exists(self):
        sc = load_yaml(resolve_config("scenarios", "flat_ground"))
        self.assertEqual(sc["name"], "flat_ground")


if __name__ == "__main__":
    unittest.main()
