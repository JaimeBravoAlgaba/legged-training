import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from legged_training.run_management import (
    default_run_name, rename_run, run_name, checkpoint_sizes,
    delete_checkpoints, run_lock, delete_run,
)


class RunManagementTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "outputs" / "soberano_20261125T143000Z"
        self.run.mkdir(parents=True)
        (self.run / "experiment.json").write_text(json.dumps({"robot": {"name": "soberano"}}))
        (self.run / "model_50.pt").write_bytes(b"old")
        (self.run / "model_100.pt").write_bytes(b"newest")
        (self.run / "notes.txt").write_text("keep")

    def test_default_and_rename(self):
        self.assertEqual(default_run_name("soberano", datetime(2026,11,25,tzinfo=timezone.utc)), "soberano_2026-11-25")
        self.assertEqual(run_name(self.run), "soberano_2026-11-25")
        rename_run(self.run, "Marcha estable q+dq", self.root)
        self.assertEqual(run_name(self.run), "Marcha estable q+dq")
        self.assertTrue((self.run / "model_100.pt").is_file())
        with self.assertRaises(ValueError):
            rename_run(self.run, "", self.root)

    def test_delete_selected_only(self):
        self.assertEqual(list(checkpoint_sizes(self.run)), ["model_100.pt", "model_50.pt"])
        self.assertEqual(delete_checkpoints(self.run, ["model_50.pt"], root=self.root), 3)
        self.assertEqual(list(checkpoint_sizes(self.run)), ["model_100.pt"])
        self.assertTrue((self.run / "notes.txt").is_file())
        self.assertTrue((self.run / "experiment.json").is_file())

    def test_reject_invalid_and_symlink(self):
        target = self.root / "outside.pt"
        target.write_bytes(b"keep")
        (self.run / "model_200.pt").symlink_to(target)
        self.assertNotIn("model_200.pt", checkpoint_sizes(self.run))
        for name in ("../outside.pt", "model_200.pt", "notes.txt", "latest"):
            with self.assertRaises(ValueError):
                delete_checkpoints(self.run, ["model_50.pt", name], root=self.root)
        self.assertTrue((self.run / "model_50.pt").is_file())
        self.assertTrue(target.is_file())

    def test_lock_prevents_deletion(self):
        with run_lock(self.run):
            with self.assertRaises(ValueError):
                delete_checkpoints(self.run, ["model_50.pt"], root=self.root)
        self.assertTrue((self.run / "model_50.pt").is_file())


    def test_delete_run_only(self):
        unrelated=self.root/"outputs"/"unrelated"
        unrelated.mkdir()
        with run_lock(self.run):
            with self.assertRaises(ValueError):
                delete_run(self.run, root=self.root)
        delete_run(self.run,root=self.root)
        self.assertFalse(self.run.exists())
        self.assertTrue(unrelated.is_dir())

    def test_simulation_output_separate(self):
        from unittest.mock import patch
        from legged_training.settings import load_experiment
        from legged_training.provenance import initialize_run
        from legged_training.studio.monitoring import existing_runs
        from legged_training.cli import parser
        from legged_training.settings import ROOT
        cfg=load_experiment("soberano_static_residual")
        with patch("legged_training.provenance.ROOT",self.root):
            simulation=initialize_run(cfg,ROOT,purpose="play")
            training=initialize_run(cfg,ROOT,purpose="train")
        self.assertEqual(simulation.parent,self.root/"outputs"/"simulations")
        self.assertIn(training.name,existing_runs(self.root))
        self.assertNotEqual(simulation.parent,training.parent)
        self.assertEqual(json.loads((simulation/"manifest.json").read_text())["purpose"],"play")
        args=parser().parse_args(["evaluate","--experiment","soberano_static_residual","--nominal-only"])
        self.assertIsNone(args.run)
        self.assertTrue(args.nominal_only)


if __name__ == "__main__":
    unittest.main()
