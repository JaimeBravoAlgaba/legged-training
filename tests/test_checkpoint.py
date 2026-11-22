import tempfile
import unittest
from pathlib import Path

from legged_training.checkpoint import select_checkpoint


class CheckpointTest(unittest.TestCase):
    def test_checkpoint_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            with self.assertRaises(FileNotFoundError):
                select_checkpoint(folder)
            a = folder / "model_0.pt"
            a.write_text("a")
            self.assertEqual(select_checkpoint(folder), a)
            self.assertEqual(select_checkpoint(folder, a.name), a)


if __name__ == "__main__":
    unittest.main()
