"""Offline regression checks for Studio services and terminal interface."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from legged_training.settings import ROOT, load_experiment
from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.experiment_builder import ExperimentBuilder
from legged_training.studio.git_service import GitService
from legged_training.studio.environment import EnvironmentService
from legged_training.studio.jobs import JobService


class ConfigStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for group in ("robots", "controllers", "scenarios", "agents", "experiments"):
            (self.root / "configs" / group).mkdir(parents=True, exist_ok=True)
        self.store = ConfigStore(self.root)
        self.store.write("controllers", "test_static", "controller:\n  kp: 20.0  # default\n", create=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_create_duplicate_save_and_delete(self):
        self.store.duplicate("controllers", "test_static", "copy_static")
        self.assertEqual(self.store.names("controllers"), ["copy_static", "test_static"])
        self.store.write("controllers", "copy_static", "controller:\n  kp: 30\n")
        self.assertIn("30", self.store.read("controllers", "copy_static"))
        self.store.remove("controllers", "copy_static")
        self.assertEqual(self.store.names("controllers"), ["test_static"])

    def test_invalid_yaml_cannot_clobber_saved_data(self):
        with self.assertRaises(ConfigError):
            self.store.write("controllers", "test_static", "bad:\n  - [\n")
        self.assertIn("kp: 20", self.store.read("controllers", "test_static"))

    def test_path_escape_rejected(self):
        for attack in ("../private", "../../passwd", "/etc/passwd", "with space", "--help", ".hidden"):
            with self.subTest(attack=attack), self.assertRaises(ConfigError):
                self.store.path("controllers", attack)
        with self.assertRaises(ConfigError):
            self.store.path("secrets", "sample")

    def test_symlink_escaping_is_rejected(self):
        external = self.root / "elsewhere.yaml"
        external.write_text("x: y\n")
        (self.root / "configs" / "controllers" / "bad.yaml").symlink_to(external)
        with self.assertRaises(ConfigError):
            self.store.read("controllers", "bad")

    def test_round_trip_scalar_edit_keeps_unknown_fields_comments(self):
        text = self.store.read("controllers", "test_static")
        altered = self.store.patch_text(text, {"controller.kp": 35.0, "controller.kd": 2.0})
        self.assertIn("# default", altered)
        self.assertAlmostEqual(self.store.validate(altered)["controller"]["kp"], 35.0)
        self.assertAlmostEqual(self.store.validate(altered)["controller"]["kd"], 2.0)


class ExperimentBuilderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")
        self.builder = ExperimentBuilder(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_select_explicit_configs_and_override_without_touching_original(self):
        original = (self.root / "configs" / "controllers" / "static.yaml").read_text()
        path, cfg = self.builder.create(
            experiment="static_residual_flat",
            robot="illustrative", controller="static",
            scenario="flat_ground", agent="ppo",
            changes={
                "runtime": {"controller.kp": 35, "scheduler.controller_hz": 200,
                            "locomotion.swing_height": 0.075},
                "scenario": {"friction": 0.95, "vx_range": [-0.21, 0.21]},
                "experiment": {"simulation.num_envs": 4},
            },
        )
        self.assertTrue(path.is_file())
        self.assertEqual(cfg["simulation"]["num_envs"], 4)
        self.assertEqual(cfg["_robot"]["name"], "illustrative")
        self.assertEqual(cfg["scenario"]["vx_range"], [-0.21, 0.21])
        self.assertEqual(cfg["scenario"]["friction"], 0.95)
        self.assertAlmostEqual(ConfigStore.validate(
            Path(cfg["_paths"]["runtime"]).read_text())["controller"]["kp"], 35)
        self.assertEqual((self.root / "configs" / "controllers" / "static.yaml").read_text(), original)
        self.assertTrue((path.parent.parent / "selection.json").is_file())

    def test_mixed_scenario_survives_studio_snapshot(self):
        _, cfg = self.builder.create(experiment="soberano_static_residual",
                                    robot="soberano", controller="soberano_static",
                                    scenario="flat_ground_mixed", agent="ppo")
        self.assertEqual(cfg["scenario"]["command_mixture"]["stand"], .10)

    def test_bad_mode_rejected_and_staging_removed(self):
        with self.assertRaises(Exception):
            self.builder.create(experiment="static_residual_flat",
                                robot="illustrative", controller="kinematic",
                                scenario="flat_ground", agent="ppo",
                                changes={"experiment": {"policy.action_scale_rad": 999}})
        staging = self.root / "outputs" / "studio_specs"
        self.assertEqual(list(staging.glob("*/selection.json")), [])


class GitServiceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        self.repo = self.workspace / "legged-training"
        self.repo.mkdir()
        for command in (["init", "-q"], ["config", "user.email", "studio-test@example.org"],
                        ["config", "user.name", "Studio Test"]):
            subprocess.run(["git", "-C", str(self.repo), *command], check=True)
        (self.repo / "README.md").write_text("baseline\n")
        subprocess.run(["git", "-C", str(self.repo), "add", "README.md"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-qm", "initial"], check=True)
        self.git = GitService(self.workspace)

    def tearDown(self):
        self.temp.cleanup()

    def test_stage_diff_commit(self):
        (self.repo / "README.md").write_text("changed\n")
        self.assertTrue(self.git.status("legged-training"))
        self.assertIn("changed", self.git.diff("legged-training", "README.md"))
        self.git.stage("legged-training", "README.md")
        sha = self.git.commit("legged-training", "Update test readme")
        self.assertGreaterEqual(len(sha), 7)
        self.assertFalse(self.git.status("legged-training"))

    def test_escape_rejected(self):
        with self.assertRaises(ConfigError):
            self.git.stage("legged-training", "../../etc/passwd")
        with self.assertRaises(ConfigError):
            self.git.repo("other")
        with self.assertRaises(ConfigError):
            self.git.commit("legged-training", "bad")


class CheckpointComparisonTest(unittest.TestCase):
    def test_batch_spec_and_validation(self):
        from unittest.mock import Mock, patch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            run=root/"outputs"/"training"
            run.mkdir(parents=True)
            (run/"experiment.json").write_text("{}")
            for name in ("model_50.pt","model_100.pt"):
                (run/name).write_bytes(b"weights")
            service=JobService(root)
            with patch.object(service.env,"isaac_python",return_value=Path(sys.executable)), \
                 patch.object(service.env,"cpp_sources",return_value=root), \
                 patch("legged_training.studio.jobs.subprocess.Popen",return_value=Mock(pid=123456)):
                with self.assertRaises(ValueError):
                    service.compare_checkpoints(run,["../bad.pt"])
                identity=service.compare_checkpoints(run,["model_50.pt","model_100.pt"],episodes=32,nominal=True)
                spec=json.loads((service.folder/identity/"spec.json").read_text())
                self.assertEqual(spec["labels"],["Nominal","model_50.pt","model_100.pt"])
                self.assertEqual(len(spec["commands"]),3)
                for argv in spec["commands"]:
                    self.assertIn("--headless",argv)
                    self.assertEqual(argv[argv.index("--episodes")+1],"32")
                    self.assertEqual(argv[argv.index("--run")+1],str(run))
                self.assertIn("--nominal-only",spec["commands"][0])
                self.assertEqual(spec["commands"][2][-1],"model_100.pt")
                self.assertEqual(spec["env"]["LEGGED_EVALUATION_BATCH"],identity)


class WorkerTest(unittest.TestCase):
    def test_worker_cancels_and_confirms_exit(self):
        import time
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "spec.json").write_text(json.dumps({
                "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                "cwd": str(folder), "env": {},
            }))
            proc = subprocess.Popen([sys.executable, "-m", "legged_training.studio.worker", str(folder)])
            try:
                deadline = time.monotonic() + 5
                while not (folder / "child.json").exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue((folder / "child.json").exists())
                (folder / "stop_requested").touch()
                proc.wait(timeout=20)
                self.assertTrue(json.loads((folder / "exit.json").read_text())["cancelled"])
                from legged_training.studio.worker import group_alive
                self.assertFalse(group_alive(json.loads((folder / "child.json").read_text())["pgid"]))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=25)

    def test_worker_sequences_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            commands=[[sys.executable,"-c","print('FIRST')"],
                      [sys.executable,"-c","print('SECOND'); raise SystemExit(2)"],
                      [sys.executable,"-c","print('THIRD')"]]
            (folder/"spec.json").write_text(json.dumps({"argv":commands[0],"commands":commands,
                 "labels":["Nominal","model_50.pt","model_100.pt"],"cwd":str(folder),"env":{}}))
            proc=subprocess.run([sys.executable,"-m","legged_training.studio.worker",str(folder)],timeout=20)
            self.assertEqual(proc.returncode,2)
            progress=json.loads((folder/"batch.json").read_text())
            self.assertEqual(progress["completed"],1)
            self.assertEqual(progress["current"],"model_50.pt")
            self.assertNotIn("THIRD",(folder/"output.log").read_text())

    def test_worker_writes_log_and_exit_status(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "spec.json").write_text(json.dumps({
                "argv": [sys.executable, "-c", "print('STUDIO_WORKER_OK')"],
                "cwd": str(folder), "env": {},
            }))
            run = subprocess.run([sys.executable, "-m", "legged_training.studio.worker",
                                  str(folder)], check=True, timeout=20)
            self.assertEqual(run.returncode, 0)
            self.assertIn("STUDIO_WORKER_OK", (folder / "output.log").read_text())
            self.assertEqual(json.loads((folder / "exit.json").read_text())["returncode"], 0)


if __name__ == "__main__":
    unittest.main()
