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
        self.draft=ExperimentDraft(self.store,"soberano_static_residual")

    def tearDown(self):
        self.tmp.cleanup()

    def test_summary_and_snapshot(self):
        self.assertEqual(self.draft.summary()["Transiciones totales"],6144000)
        self.assertEqual(self.draft.summary()["Parámetros actor (MLP)"],63448)
        self.draft.patch("experiment",{"simulation.num_envs":64})
        self.draft.patch("runtime",{"controller.kp":32.})
        self.draft.patch("agent",{"algorithm.num_learning_epochs":6})
        path,cfg=self.draft.build()
        self.assertEqual(cfg["simulation"]["num_envs"],64)
        self.assertEqual(self.store.validate(Path(cfg["_paths"]["runtime"]).read_text())["controller"]["kp"],32.)
        self.assertEqual(self.store.validate(Path(cfg["_paths"]["agent"]).read_text())["algorithm"]["num_learning_epochs"],6)
        self.assertEqual(load_experiment("soberano_static_residual",root=self.root)["simulation"]["num_envs"],128)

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
        other=ExperimentDraft(self.store,"static_residual_flat")
        self.assertTrue(any("command_mixture" in k for k,_,_ in self.draft.compare(other)))

    def test_raw_document_removes_unknown_key(self):
        self.draft.texts["runtime"] += "\nextra_example: true\n"
        self.draft.patch("runtime",{"controller.kp":22.})
        _,cfg=self.draft.build()
        self.assertTrue(self.store.validate(Path(cfg["_paths"]["runtime"]).read_text())["extra_example"])


    def test_local_save_and_duplicate_private_resource(self):
        original=self.store.read("controllers","soberano_static")
        self.draft.patch("runtime",{"controller.kp":31.})
        self.draft.save()
        self.assertEqual(self.store.read("controllers","soberano_static"),original)
        private="soberano_static_residual_runtime"
        self.assertNotIn(private,self.store.shared_names("controllers"))
        draft=ExperimentDraft(self.store,"soberano_static_residual")
        self.assertEqual(draft.names["runtime"],private)
        self.assertEqual(draft.data("runtime")["controller"]["kp"],31.)
        draft.save("copy_soberano")
        duplicate=ExperimentDraft(self.store,"copy_soberano")
        self.assertEqual(duplicate.names["runtime"],"copy_soberano_runtime")
        draft.patch("runtime",{"controller.kp":32.})
        draft.save()
        self.assertEqual(ExperimentDraft(self.store,"copy_soberano").data("runtime")["controller"]["kp"],31.)
        self.store.remove_experiment("copy_soberano")
        self.assertNotIn("copy_soberano_runtime",self.store.names("controllers"))
        self.assertIn("soberano_static",self.store.names("controllers"))

    def test_explicit_shared_save(self):
        self.draft.patch("runtime",{"controller.kp":33.})
        self.draft.save(shared=True)
        self.assertEqual(self.store.validate(self.store.read("controllers","soberano_static"))["controller"]["kp"],33.)

    def test_restore_effective_snapshot(self):
        import json
        self.draft.patch("runtime",{"controller.kp":41.})
        self.draft.patch("experiment",{"simulation.num_envs":8})
        path,cfg=self.draft.build()
        run=self.root/"outputs"/"saved"
        (run/"configs").mkdir(parents=True)
        for key,source in cfg["_paths"].items():
            shutil.copyfile(source,run/"configs"/(key+".yaml"))
        meta={k:v for k,v in cfg.items() if not k.startswith("_")}
        # Effective CLI overrides must be reflected, not the older source YAML.
        meta["simulation"]["num_envs"]=16
        (run/"experiment.json").write_text(json.dumps(meta))
        imported=ExperimentDraft.from_snapshot(self.store,run)
        imported.save("restored")
        restored=load_experiment("restored",root=self.root)
        self.assertEqual(restored["simulation"]["num_envs"],16)
        self.assertEqual(self.store.validate(Path(restored["_paths"]["runtime"]).read_text())["controller"]["kp"],41.)
        self.assertEqual(json.loads((run/"experiment.json").read_text())["simulation"]["num_envs"],16)


    def test_named_unsaved_recipe_snapshot(self):
        self.draft.patch("experiment",{"simulation.num_envs":64})
        _,cfg=self.draft.build(preview=True,recipe_name="soberano_nueva_receta")
        self.assertEqual(cfg["experiment"]["name"],"soberano_nueva_receta")
        self.assertEqual(cfg["simulation"]["num_envs"],64)
        self.assertNotIn("soberano_nueva_receta",self.store.names("experiments"))
        self.assertEqual(load_experiment("soberano_static_residual",root=self.root)["simulation"]["num_envs"],128)
        self.draft.patch("experiment",{"policy.action_scale_rad":0.2})
        with self.assertRaises(ValueError):
            self.draft.build(preview=True,recipe_name="soberano_nueva_receta")

    def test_copy_after_template_removed(self):
        self.draft.patch("runtime",{"controller.kp":31.})
        self.draft.save()
        draft=ExperimentDraft(self.store,"soberano_static_residual")
        self.store.remove_experiment("soberano_static_residual")
        draft.save("renamed_copy")
        restored=ExperimentDraft(self.store,"renamed_copy")
        self.assertEqual(restored.data("runtime")["controller"]["kp"],31.)
