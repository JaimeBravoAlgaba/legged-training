import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from legged_training.run_management import (
    default_run_name, rename_run, run_name, checkpoint_sizes,
    delete_checkpoints, run_lock,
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


if __name__ == "__main__":
    unittest.main()
