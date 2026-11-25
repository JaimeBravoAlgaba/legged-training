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

    def test_v2_contract(self):
        from legged_training.contracts import observation_version
        v2 = observation_contract(2)
        self.assertEqual(v2["total_dim"], 68)
        self.assertEqual(v2["action_dim"], 12)
        self.assertEqual(v2["limb_order"], ["front_left", "front_right", "rear_left", "rear_right"])
        self.assertEqual(v2["fields"][-1]["name"], "previous_residual_action")
        self.assertEqual(observation_version({}), 1)
        with self.assertRaises(ValueError):
            observation_version({"observations": {"version": 3}})

    def test_position_velocity_contract_and_split(self):
        from legged_training.contracts import contract_for, split_residual, POSITION_VELOCITY_POLICY
        cfg={"observations":{"version":2},"policy":{"type":POSITION_VELOCITY_POLICY}}
        contract=contract_for(cfg)
        self.assertEqual(contract["total_dim"],80)
        self.assertEqual(contract["action_dim"],24)
        self.assertEqual(contract["fields"][-1]["size"],24)
        a=np.ones((2,24));a[:,12:]=-1
        q,dq=split_residual(a,.05,.5)
        np.testing.assert_allclose(q,.05);np.testing.assert_allclose(dq,-.5)
        self.assertIsNone(split_residual(a[:,:12],.05)[1])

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
