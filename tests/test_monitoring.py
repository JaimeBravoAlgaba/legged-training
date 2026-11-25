"""Offline tests of Studio V2 metrics and run links."""
import os
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from legged_training.run_link import publish_run
from legged_training.studio.monitoring import LogReader, ScalarReader, checkpoints, smooth


class MonitoringTest(unittest.TestCase):
    def test_incremental_log(self):
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "out.log"
            reader = LogReader(file)
            self.assertEqual(reader.read(), "")
            file.write_bytes("first\n".encode())
            self.assertEqual(reader.read(), "first\n")
            with file.open("ab") as stream:
                stream.write(b"\xc3")
            self.assertEqual(reader.read(), "first\n")
            with file.open("ab") as stream:
                stream.write(b"\xa9\n")
            self.assertEqual(reader.read(), "first\né\n")
            file.write_text("new")
            self.assertEqual(reader.read(), "new")

    def test_checkpoint_order(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            for n in (100, 9, 20):
                (run / f"model_{n}.pt").touch()
            self.assertEqual(checkpoints(run), ["model_100.pt","model_20.pt","model_9.pt"])

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "optional Studio dependency")
    def test_csv_exports_hidden_tags_and_unbounded_points(self):
        import csv, io
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from legged_training.studio.monitoring import export_metrics_csv
        with tempfile.TemporaryDirectory() as td:
            writer = EventFileWriter(td)
            for i in range(6):
                writer.add_event(Event(wall_time=i+1, step=i, summary=Summary(value=[
                    Summary.Value(tag="Train/reward", simple_value=i),
                    Summary.Value(tag="Train/reward/time", simple_value=i*2),
                    Summary.Value(tag="Residual/rms", simple_value=i*.1)])))
            writer.close()
            self.assertLessEqual(len(ScalarReader(Path(td), capacity=2).read()["Train/reward"]), 2)
            rows = list(csv.DictReader(io.StringIO(export_metrics_csv({"test": Path(td)}).decode())))
            self.assertEqual(len(rows), 18)
            self.assertEqual({row["metric"] for row in rows}, {"Train/reward", "Train/reward/time", "Residual/rms"})

    def test_smoothing(self):
        self.assertEqual(smooth([0, 2, 4], 0.5), [0, 1, 2.5])

    def test_link(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "run.json"
            with patch.dict(os.environ, {"LEGGED_STUDIO_RUN_FILE":str(marker)}):
                publish_run(Path(td), command="train", iterations=10)
            self.assertEqual(json.loads(marker.read_text())["iterations"], 10)

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "optional Studio dependency")
    def test_tensorboard_multiple_files_and_reload(self):
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        with tempfile.TemporaryDirectory() as td:
            writer = EventFileWriter(td)
            def point(w, step, wall, val):
                w.add_event(Event(wall_time=wall, step=step, summary=Summary(
                    value=[Summary.Value(tag="Train/reward", simple_value=val)])))
                w.flush()
            point(writer, 0, 1, 2)
            reader = ScalarReader(Path(td))
            self.assertEqual(reader.read()["Train/reward"][0], (0,1,2))
            point(writer, 1, 2, 3)
            self.assertEqual(len(reader.read()["Train/reward"]), 2)
            writer.close()
            resumed = EventFileWriter(td, filename_suffix=".resume")
            point(resumed, 1, 3, 4)
            resumed.close()
            self.assertEqual(reader.read()["Train/reward"][-1], (1,3,4))


if __name__ == "__main__":
    unittest.main()
