import tempfile
import unittest
from pathlib import Path

import numpy as np

from legged_training.contracts import (
    ACTION_DIM, OBSERVATION_DIM, canonical_joint_names,
    observation_contract, reorder_indices, to_residual,
)


class ContractsTest(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(ACTION_DIM, 12)
        self.assertEqual(OBSERVATION_DIM, 52)
        self.assertEqual(sum(x["size"] for x in observation_contract()["fields"]), 52)

    def test_joint_names(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "test.urdf"
            p.write_text("<robot name='x'><joint name='b' type='revolute'/><joint name='a' type='fixed'/><joint name='c' type='prismatic'/></robot>")
            self.assertEqual(canonical_joint_names(p), ("b", "c"))

    def test_joint_order(self):
        self.assertEqual(reorder_indices(["RL", "FR", "FL"], ["FL", "FR", "RL"]), (2, 1, 0))
        with self.assertRaises(ValueError):
            reorder_indices(["a", "a"], ["a", "b"])
        with self.assertRaises(ValueError):
            reorder_indices(["a"], ["b"])

    def test_residual_limits(self):
        actions = np.zeros((3, 12))
        actions[0, 0] = 2.0
        actions[1, 0] = -2.0
        out = to_residual(actions, .1, .1)
        self.assertEqual(out[0, 0], .1)
        self.assertEqual(out[1, 0], -.1)
        with self.assertRaises(ValueError):
            to_residual(np.full((1, 12), np.nan), .1, .2)


if __name__ == "__main__":
    unittest.main()
