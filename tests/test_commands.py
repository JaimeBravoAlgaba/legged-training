import importlib.util
import unittest
from legged_training.commands import mixture_weights, apply_mixture
from legged_training.settings import load_experiment

class CommandMixtureTest(unittest.TestCase):
    def test_preserve_old_scenario(self):
        self.assertIsNone(mixture_weights(load_experiment("soberano_static_residual_v2")["scenario"]))

    def test_mixed_config(self):
        cfg = load_experiment("soberano_static_residual_v2_mixed")
        weights = mixture_weights(cfg["scenario"])
        self.assertEqual(weights, (.4, .2, .15, .15, .1))
        cfg["scenario"]["command_mixture"]["stand"] = .2
        with self.assertRaises(ValueError):
            mixture_weights(cfg["scenario"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_axis_masks(self):
        import torch
        commands = torch.ones((5, 3))
        draws = torch.tensor([.1, .45, .65, .8, .95])
        actual = apply_mixture(commands, draws, (.4,.2,.15,.15,.1))
        torch.testing.assert_close(actual, torch.tensor([[1.,1.,1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]]))
