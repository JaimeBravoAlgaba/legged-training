"""Check both Three.js import namespaces resolve to the same local modules."""
import json
import re
import unittest
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "src/legged_training/studio/static/robot_viewer"


class ViewerImportMapTest(unittest.TestCase):
    def test_three_loader_aliases(self):
        html = (VIEWER / "index.html").read_text()
        imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
        root = "/robot-preview/vendor/three/examples/jsm/"
        self.assertEqual(imports["three/examples/jsm/"], root)
        self.assertEqual(imports["three/addons/"], root)
        self.assertEqual(imports["three"], "/robot-preview/vendor/three/build/three.module.js")
        self.assertEqual(imports["urdf-loader"], "/robot-preview/vendor/urdf-loader/src/URDFLoader.js")
        self.assertLess(html.index('type="importmap"'), html.index('type="module"'))
