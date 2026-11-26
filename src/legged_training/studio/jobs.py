"""Persistent SQLite job queue for Isaac Lab commands, detached from UI lifetime."""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from legged_training.settings import ROOT
from .environment import EnvironmentService


def _start_ticks(pid: int) -> str | None:
    try:
        # stat field 22, account for spaces in process name.
        rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].strip().split()
        return rest[19] if rest[0] != "Z" else None
    except (OSError, ValueError, IndexError):
        return None


class JobService:
    TYPES = {"assets", "smoke", "train", "finetune", "play", "evaluate", "resume", "export"}

    def __init__(self, root: Path = ROOT, environment: EnvironmentService | None = None):
        self.root = root.resolve()
        self.env = environment or EnvironmentService(root)
        self.folder = self.root / "outputs" / "studio_jobs"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = self.env.state_dir / "jobs.sqlite3"
        with self._connection() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, created TEXT NOT NULL,
                name TEXT NOT NULL, status TEXT NOT NULL, folder TEXT NOT NULL,
                argv TEXT NOT NULL, worker_pid INTEGER NOT NULL
            )""")

    def _connection(self):
        return sqlite3.connect(self.db, timeout=10)

    def _running_heavy(self) -> bool:
        return any(self.status(item["id"])["status"] in {"running", "starting", "stopping", "closing"} for item in self.list_all(limit=100))

    def start(self, kind: str, *, experiment_path: Path | None = None,
              run_path: Path | None = None, name: str = "Experiment",
              steps: int = 100, episodes: int = 3, iterations: int | None = None,
              nominal_only: bool = False, teleop: bool = False,
              livestream: bool = False, checkpoint: str = "latest",
              from_run: Path | None = None, num_envs: int = 1, force: bool = False,
              run_name: str | None = None) -> str:
        if run_name is not None:
            from legged_training.run_management import validate_run_name
            run_name = validate_run_name(run_name)
        if kind not in self.TYPES:
            raise ValueError("Unsupported job type")
        python = self.env.isaac_python()
        if python is None:
            raise ValueError("Configure the Isaac Lab Python interpreter in Installation")
        if self._running_heavy():
            raise ValueError("A GPU job is already running; stop it before launching another")
        argv = [str(python), "-m", "legged_training.cli", kind]
        if kind in {"resume", "export"} or (kind in {"evaluate", "play"} and run_path is not None):
            if run_path is None:
                raise ValueError(f"{kind} requires a saved run folder")
            run = Path(run_path).resolve()
            if not run.is_relative_to((self.root / "outputs").resolve()) or not (run / "experiment.json").is_file():
                raise ValueError("Run must be a valid existing output snapshot")
            argv += ["--run", str(run)]
            if checkpoint != "latest" and not __import__("re").fullmatch(r"model_\d+\.pt", checkpoint):
                raise ValueError("Invalid checkpoint name")
            argv += ["--checkpoint", checkpoint]
        else:
            if kind in {"evaluate", "play"} and not nominal_only:
                raise ValueError("Policy simulation requires a training run")
            if experiment_path is None:
                raise ValueError(f"{kind} requires an experiment configuration")
            exp = Path(experiment_path).resolve()
            if not exp.is_relative_to((self.root / "outputs" / "studio_specs").resolve()) or not exp.is_file():
                raise ValueError("Experiment must be a frozen Studio configuration")
            argv += ["--experiment", str(exp)]
        if kind == "finetune":
            source = Path(from_run).resolve() if from_run else None
            if source is None or not source.is_relative_to((self.root / "outputs").resolve()) or not (source / "experiment.json").is_file():
                raise ValueError("Fine-tuning requires a valid source run")
            if checkpoint != "latest" and not __import__("re").fullmatch(r"model_\d+\.pt", checkpoint):
                raise ValueError("Invalid checkpoint name")
            from legged_training.checkpoint import select_checkpoint
            select_checkpoint(source, checkpoint)
            argv += ["--from-run", str(source), "--checkpoint", checkpoint]
        if kind == "assets" and force:
            argv.append("--force")
        if kind == "smoke":
            argv += ["--num-envs", str(max(1, min(int(num_envs), 10000))), "--steps", str(max(1, min(int(steps), 10000)))]
        if kind in {"train", "finetune"} and iterations is not None:
            argv += ["--max-iterations", str(max(1, min(int(iterations), 1000000)))]
        if kind == "play":
            if nominal_only:
                argv.append("--nominal-only")
            if teleop:
                argv += ["--teleop", "keyboard"]
        if kind == "evaluate":
            argv += ["--episodes", str(max(1, min(int(episodes), 10000)))]
            if nominal_only:
                argv.append("--nominal-only")
        if kind == "resume" and iterations is not None:
            argv += ["--max-iterations", str(max(1, min(int(iterations), 1000000)))]
        job_id = uuid.uuid4().hex[:16]
        folder = self.folder / job_id
        folder.mkdir(parents=True, exist_ok=False)
        env = dict(os.environ)
        env["LEGGED_SRC"] = str(self.env.cpp_sources())
        env["PYTHONUNBUFFERED"] = "1"
        env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
        if livestream and kind == "play":
            env.update({"LIVESTREAM": "2", "ENABLE_CAMERAS": "1"})
        spec = {"argv": argv, "cwd": str(self.root), "env": {
            key: env[key] for key in ("LEGGED_SRC", "PYTHONUNBUFFERED", "PATH")
        }}
        if run_name is not None and (kind in {"train", "finetune", "smoke"} or (kind in {"play","evaluate"} and run_path is None)):
            spec["env"]["LEGGED_RUN_NAME"] = run_name
        if livestream and kind == "play":
            spec["env"].update({"LIVESTREAM": "2", "ENABLE_CAMERAS": "1"})
        (folder / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        process = subprocess.Popen(
            [sys.executable, "-m", "legged_training.studio.worker", str(folder)],
            cwd=self.root, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with self._connection() as conn:
            conn.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                job_id, kind, datetime.now(timezone.utc).isoformat(),
                name[:200], "running", str(folder), json.dumps(argv), process.pid,
            ))
        return job_id


    def compare_checkpoints(self, run: Path, names: list[str], *, episodes: int = 32, nominal: bool = True) -> str:
        """One supervised job, one Isaac process at a time, independent of browser lifetime."""
        from legged_training.run_management import checked_run, checkpoint_sizes
        run = checked_run(run, self.root)
        names = list(dict.fromkeys(names))
        if not names or any(name not in checkpoint_sizes(run) for name in names):
            raise ValueError("Selecciona checkpoints existentes")
        if not 1 <= int(episodes) <= 10000:
            raise ValueError("Número de episodios inválido")
        if self._running_heavy():
            raise ValueError("Detén primero el trabajo activo")
        python = self.env.isaac_python()
        if python is None:
            raise ValueError("Configura primero el intérprete Isaac Lab")
        identity = uuid.uuid4().hex[:16]
        folder = self.folder / identity
        folder.mkdir(parents=True, exist_ok=False)
        base = [str(python), "-m", "legged_training.cli", "evaluate", "--run", str(run),
                "--episodes", str(int(episodes)), "--headless"]
        commands = ([base + ["--nominal-only"]] if nominal else []) + [base + ["--checkpoint", name] for name in names]
        labels = (["Nominal"] if nominal else []) + names
        spec = {"argv": commands[0], "commands": commands, "labels": labels, "cwd": str(self.root),
                "env": {"LEGGED_SRC": str(self.env.cpp_sources()), "PYTHONUNBUFFERED": "1",
                        "PATH": str(python.parent) + os.pathsep + os.environ.get("PATH", ""),
                        "LIVESTREAM": "0", "LEGGED_EVALUATION_BATCH": identity}}
        (folder / "spec.json").write_text(json.dumps(spec, indent=2))
        (folder / "run.json").write_text(json.dumps({"run": str(run), "command": "compare_checkpoints"}))
        (folder / "batch.json").write_text(json.dumps({"total": len(commands), "completed": 0, "labels": labels}))
        process = subprocess.Popen([sys.executable, "-m", "legged_training.studio.worker", str(folder)],
                    cwd=self.root, start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with self._connection() as conn:
            conn.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (identity, "compare_checkpoints", datetime.now(timezone.utc).isoformat(),
                          "Comparación de checkpoints", "running", str(folder), json.dumps(commands[0]), process.pid))
        return identity

    def start_maintenance(self, action: str) -> str:
        """Run a fixed, reviewed shell action with durable logs and no sudo.

        The UI never accepts a shell command or user-provided arguments.
        """
        scripts = {
            "install": self.root / "scripts/environment/install.sh",
            "rebuild": self.root / "scripts/environment/rebuild_runtime.sh",
            "verify": self.root / "scripts/environment/verify.sh",
        }
        if action not in scripts:
            raise ValueError("Unknown maintenance action")
        if self._running_heavy():
            raise ValueError("Another job is active; finish it before changing the environment")
        script = scripts[action]
        if not script.is_file():
            raise ValueError(f"Missing maintenance script: {script}")
        python = self.env.isaac_python()
        if action in {"install", "rebuild"} and python is None:
            raise ValueError("Configure an Isaac Lab Python interpreter first")
        job_id = uuid.uuid4().hex[:16]
        folder = self.folder / job_id
        folder.mkdir(parents=True, exist_ok=False)
        argv = ["bash", str(script)]
        environment = {
            "LEGGED_SRC": str(self.env.cpp_sources()),
            "PYTHONUNBUFFERED": "1",
            "STUDIO_ISAAC_PYTHON": str(python) if python else "",
            "PATH": os.environ.get("PATH", ""),
        }
        (folder / "spec.json").write_text(json.dumps({
            "argv": argv, "cwd": str(self.root), "env": environment,
        }, indent=2) + "\n")
        process = subprocess.Popen(
            [sys.executable, "-m", "legged_training.studio.worker", str(folder)],
            cwd=self.root, start_new_session=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with self._connection() as conn:
            conn.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                job_id, f"maintenance:{action}", datetime.now(timezone.utc).isoformat(),
                f"Entorno · {action}", "starting", str(folder), json.dumps(argv), process.pid,
            ))
        return job_id

    def list_all(self, limit: int = 50) -> list[dict]:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            return [dict(x) for x in conn.execute(
                "SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (min(limit, 500),)
            )]

    def status(self, job_id: str) -> dict:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown job")
        data = dict(row)
        folder = Path(data["folder"])
        end = folder / "exit.json"
        cancelled = folder / "cancelled"
        if end.is_file():
            result = json.loads(end.read_text())
            state = "cancelled" if result.get("cancelled") else ("completed" if result.get("returncode") == 0 else "failed")
        elif cancelled.exists():
            state = "cancelled"
        else:
            worker = folder / "worker.json"
            if worker.is_file():
                marker = json.loads(worker.read_text())
                state = ("running" if marker.get("pid") == data["worker_pid"]
                         and marker.get("start_ticks") == _start_ticks(data["worker_pid"])
                         else "interrupted")
            else:
                state = "starting" if _start_ticks(data["worker_pid"]) is not None else "interrupted"
            if state in {"running", "starting"}:
                if (folder / "stop_requested").exists():
                    state = "stopping"
                elif (folder / "shutdown").exists():
                    state = "closing"
        if state != data["status"]:
            with self._connection() as conn:
                conn.execute("UPDATE jobs SET status=? WHERE id=?", (state, job_id))
        data["status"] = state
        data["logfile"] = str(folder / "output.log")
        try:
            linked = json.loads((folder / "run.json").read_text())
            run = Path(linked["run"]).resolve()
            if run.is_relative_to((self.root / "outputs").resolve()) and (run / "experiment.json").is_file():
                data["run"] = str(run)
                data["training"] = linked
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return data

    def delete_run(self, run: Path) -> None:
        if self._running_heavy():
            raise ValueError("Detén primero las ejecuciones activas de Studio")
        from legged_training.run_management import checked_run, delete_run
        import shutil
        target=checked_run(run,self.root)
        related=[]
        for rec in self.list_all(limit=500):
            item=self.status(rec["id"])
            argv=json.loads(item["argv"])
            linked=item.get("run")
            if not linked and "--run" in argv:
                linked=argv[argv.index("--run")+1]
            if linked and Path(linked).resolve()==target:
                folder=Path(item["folder"])
                if folder.is_symlink() or folder.resolve().parent!=self.folder.resolve():
                    raise ValueError("Ruta de logs no válida")
                related.append((item["id"],folder))
        delete_run(target, root=self.root)
        for identity,folder in related:
            if folder.is_dir():
                shutil.rmtree(folder)
            with self._connection() as conn:
                conn.execute("DELETE FROM jobs WHERE id=?",(identity,))

    def delete_checkpoints(self, run: Path, names: list[str]) -> int:
        # Be conservative while any managed process may be opening a snapshot.
        if self._running_heavy():
            raise ValueError("Detén primero las ejecuciones activas de Studio")
        from legged_training.run_management import delete_checkpoints
        return delete_checkpoints(run, names, root=self.root)

    def tail(self, job_id: str, *, limit: int = 16000) -> str:
        path = Path(self.status(job_id)["logfile"])
        if not path.is_file():
            return "(Waiting for process output...)"
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - min(limit, 100000)))
            return stream.read().decode("utf-8", errors="replace")

    def stop(self, job_id: str) -> None:
        item = self.status(job_id)
        if item["status"] not in {"starting", "running", "closing", "stopping"}:
            raise ValueError("Job is no longer running")
        marker = Path(item["folder"]) / "worker.json"
        if marker.exists():
            meta = json.loads(marker.read_text())
            if meta.get("pid") != item["worker_pid"] or meta.get("start_ticks") != _start_ticks(item["worker_pid"]):
                raise ValueError("Worker identity mismatch; refusing to signal")
        else:
            if _start_ticks(item["worker_pid"]) is None:
                raise ValueError("Worker no longer exists")
        folder = Path(item["folder"])
        (folder / "stop_requested").touch()
        # New workers supervise their isolated child group, escalating only
        # if graceful shutdown fails. Legacy workers have no request loop.
        if marker.exists() and meta.get("supervision", 0) < 2:
            os.killpg(item["worker_pid"], signal.SIGTERM)
