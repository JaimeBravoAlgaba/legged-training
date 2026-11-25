"""Offline tests of visual experiment drafts and isolation."""
import tempfile
import shutil
import unittest
from pathlib import Path

from legged_training.settings import ROOT, load_experiment
from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.drafts import ExperimentDraft

class DraftTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        shutil.copytree(ROOT/"configs",self.root/"configs")
        self.store=ConfigStore(self.root)
        self.draft=ExperimentDraft(self.store,"soberano_static_residual_v2_mixed")

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary_and_snapshot(self):
        self.assertEqual(self.draft.summary()["Transiciones totales"],6144000)
        self.assertEqual(self.draft.summary()["Parámetros actor (MLP)"],59596)
        self.draft.patch("experiment",{"simulation.num_envs":64})
        self.draft.patch("runtime",{"controller.kp":32.})
        self.draft.patch("agent",{"algorithm.num_learning_epochs":6})
        path,cfg=self.draft.build()
        self.assertEqual(cfg["simulation"]["num_envs"],64)
        self.assertEqual(self.store.validate(Path(cfg["_paths"]["runtime"]).read_text())["controller"]["kp"],32.)
        self.assertEqual(self.store.validate(Path(cfg["_paths"]["agent"]).read_text())["algorithm"]["num_learning_epochs"],6)
        self.assertEqual(load_experiment("soberano_static_residual_v2_mixed",root=self.root)["simulation"]["num_envs"],128)

    def test_save_as_preserves_shared_components_and_aliases(self):
        original=self.store.read("scenarios","flat_ground_mixed")
        self.draft.patch("scenario",{"command_mixture.combined":.35,"command_mixture.stand":.15})
        self.draft.patch("robot",{"effort_limit_nm":20.})
        self.draft.save("mixed_variant")
        self.assertEqual(self.store.read("scenarios","flat_ground_mixed"),original)
        cfg=load_experiment("mixed_variant",root=self.root)
        self.assertEqual(cfg["scenario"]["command_mixture"]["stand"],.15)
        self.assertEqual(cfg["_robot"]["effort_limit_nm"],20.)
        variant=ExperimentDraft(self.store,"mixed_variant")
        self.assertEqual(variant.names["scenario"],"mixed_variant_scenario")
        variant.build(preview=True)

    def test_invalid_minibatches_and_external_edit(self):
        self.draft.patch("agent",{"algorithm.num_mini_batches":7})
        with self.assertRaises(ConfigError):
            self.draft.build(preview=True)
        self.draft.patch("agent",{"algorithm.num_mini_batches":4})
        self.store.write("experiments",self.draft.names["experiment"],self.draft.original["experiment"]+"\n# external edit")
        with self.assertRaises(ConfigError):
            self.draft.save()

    def test_smoke_count_and_compare(self):
        _,cfg=self.draft.build(preview=True,mode="smoke",smoke_envs=3)
        self.assertEqual(cfg["simulation"]["num_envs"],3)
        other=ExperimentDraft(self.store,"soberano_static_residual_v2")
        self.assertTrue(any("command_mixture" in k for k,_,_ in self.draft.compare(other)))

    def test_raw_document_removes_unknown_key(self):
        self.draft.texts["runtime"] += "\nextra_example: true\n"
        self.draft.patch("runtime",{"controller.kp":22.})
        _,cfg=self.draft.build()
        self.assertTrue(self.store.validate(Path(cfg["_paths"]["runtime"]).read_text())["extra_example"])
