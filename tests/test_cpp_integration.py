"""Optional native C++ parity test: run with LEGGED_SRC and compiled pybind.

Not part of the Isaac GPU smoke test; skipped when native C++ is unavailable.
"""
import os
import unittest

import numpy as np

from legged_training.contracts import canonical_joint_names
from legged_training.settings import SettingsError, load_experiment, robot_paths, source_root


class NativeControllerTest(unittest.TestCase):
    def test_zero_residual_equals_static(self):
        try:
            import legged_runtime
            cfg = load_experiment("static_residual_flat")
            paths = robot_paths(cfg, source_root())
        except (ImportError, SettingsError, OSError) as exc:
            self.skipTest(f"Native C++ dependency unavailable: {exc}")
        names = canonical_joint_names(paths["urdf"])
        self.assertEqual(len(names), 12)
        q = np.zeros((1, len(names)), dtype=np.float64)
        for i, name in enumerate(names):
            if "_thigh_joint" in name:
                q[0, i] = .5
            elif "_calf_joint" in name:
                q[0, i] = -1.
        dq = np.zeros_like(q)
        base_pos = np.array([[0, 0, .378]], dtype=np.float64)
        base_rpy = np.zeros((1, 3), dtype=np.float64)
        base_vel = np.zeros((1, 3), dtype=np.float64)
        base_ang = np.zeros((1, 3), dtype=np.float64)
        # Semantic limb order: front_left, front_right, rear_left, rear_right.
        feet = np.array([[[.22, .155, .028], [.22, -.155, .028],
                          [-.22, .155, .028], [-.22, -.155, .028]]], dtype=np.float64)
        contacts = np.ones((1, 4), dtype=np.float64)
        cmd = np.array([[0, 0, 0, 0, 0, .35]], dtype=np.float64)
        args = (0.0, q, dq, base_pos, base_rpy, base_vel, base_ang, feet, contacts, cmd)
        native = legged_runtime.BatchControlPipeline(
            str(paths["urdf"]), str(paths["semantics"]), 1,
            runtime_config_path=cfg["_paths"]["runtime"])
        residual = legged_runtime.BatchControlPipeline(
            str(paths["urdf"]), str(paths["semantics"]), 1,
            runtime_config_path=cfg["_paths"]["runtime"])
        result_a = native.step(*args)
        result_b = residual.step(*args, residual_q=np.zeros_like(q))
        np.testing.assert_array_equal(result_a["valid"], result_b["valid"])
        np.testing.assert_array_equal(result_a["updated"], result_b["updated"])
        self.assertTrue(bool(result_a["valid"][0]), "Static baseline must produce a valid command")
        for key in ("q", "dq", "kp", "kd", "tau"):
            np.testing.assert_allclose(result_a[key], result_b[key], rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
