import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from legged_training.assets import strip_world_geometries
from legged_training.foot_frames import foot_frame


class AssetTest(unittest.TestCase):
    def test_remove_world_geometry_but_keep_robot(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "robot.xml"
            dest = Path(td) / "derived.xml"
            source.write_text("<mujoco><worldbody><geom name='ground'/><light/><body name='base'><geom mass='7'/></body></worldbody></mujoco>")
            strip_world_geometries(source, dest)
            world = ET.parse(dest).getroot().find("worldbody")
            self.assertEqual(len(world.findall("geom")), 0)
            self.assertEqual(len(world.findall("body")), 1)
            self.assertEqual(len(world.findall("body/geom")), 1)

    def test_fixed_foot_transform(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "model.urdf"
            src.write_text("<robot><joint type='fixed' name='foot_fixed'><parent link='calf'/><child link='foot'/><origin xyz='0 0 -0.2'/></joint></robot>")
            self.assertEqual(foot_frame(src, "foot", ["base", "calf"]), (1, (0., 0., -.2), "calf"))
            self.assertEqual(foot_frame(src, "foot", ["foot", "base"]), (0, (0., 0., 0.), "foot"))


if __name__ == "__main__":
    unittest.main()
