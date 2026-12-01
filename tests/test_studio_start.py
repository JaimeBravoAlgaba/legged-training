"""Check Studio's launcher without installing NiceGUI or starting a server."""
import os
import shlex
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/studio/start.sh"


class StudioStartTest(unittest.TestCase):
    def run_script(self, *args, port=None):
        env = os.environ.copy()
        env.pop("STUDIO_PORT", None)
        if port is not None:
            env["STUDIO_PORT"] = port
        return subprocess.run(["bash", str(SCRIPT), *args], env=env,
                              capture_output=True, text=True)

    def test_defaults_and_overrides(self):
        for args, env_port, expected in [
            ([], None, ["--host", "127.0.0.1", "--port", "8080"]),
            (["--host", "10.0.0.12"], None, ["--host", "10.0.0.12", "--port", "8080"]),
            (["--port", "8081"], None, ["--host", "127.0.0.1", "--port", "8081"]),
            (["--host", "10.0.0.12", "--port", "8081"], "9090",
             ["--host", "10.0.0.12", "--port", "8081"]),
            ([], "9090", ["--host", "127.0.0.1", "--port", "9090"]),
        ]:
            with self.subTest(args=args, env_port=env_port):
                result = self.run_script(*args, "--dry-run", port=env_port)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(shlex.split(result.stdout)[1:], expected)

    def test_missing_and_unknown_arguments(self):
        for args in [("--host",), ("--port", "--dry-run"), ("--unknown",)]:
            with self.subTest(args=args):
                self.assertEqual(self.run_script(*args).returncode, 2)


if __name__ == "__main__":
    unittest.main()
