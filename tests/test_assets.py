import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from legged_training.assets import strip_world_geometries, enable_mjcf_importer
from legged_training.foot_frames import foot_frame, foot_rigid_prim_paths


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

    def test_nested_usd_foot_sensor_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            urdf = Path(td) / "robot.urdf"
            urdf.write_text(
                "<robot>"
                + "".join(
                    f"<joint name='{leg}_foot_fixed' type='fixed'>"
                    f"<parent link='{leg}_calf_link'/>"
                    f"<child link='{leg}_foot'/>"
                    "<origin xyz='0 0 -0.2'/></joint>"
                    for leg in ("FL", "FR", "RL", "RR")
                )
                + "</robot>"
            )
            # Imported MJCF body hierarchy is nested, not four direct
            # children of /Robot. It also need not match semantic order.
            base = "/World/envs/env_0/Robot/base_link/base_link"
            names = ["RR", "FL", "RL", "FR"]
            bodies = [f"{base}/{leg}_hip_link/{leg}_calf_link" for leg in names]
            selected = foot_rigid_prim_paths(
                urdf, ["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
                bodies,
            )
            self.assertEqual(selected, tuple(
                f"{base}/{leg}_hip_link/{leg}_calf_link"
                for leg in ("FL", "FR", "RL", "RR")
            ))

    def test_missing_foot_body_is_not_silent(self):
        with tempfile.TemporaryDirectory() as td:
            urdf = Path(td) / "robot.urdf"
            urdf.write_text("<robot><joint name='fixed' type='fixed'>"
                            "<parent link='calf'/><child link='foot'/>"
                            "</joint></robot>")
            with self.assertRaisesRegex(ValueError, "parent body missing"):
                foot_rigid_prim_paths(urdf, ["foot"], ["/World/Robot/base"])

    def test_headless_importer_activation(self):
        class Manager:
            enabled = False
            count = 0
            def is_extension_enabled(self, name):
                self.name = name
                return self.enabled
            def set_extension_enabled_immediate(self, name, enabled):
                self.enabled = enabled
                self.count += 1
        manager = Manager()
        enable_mjcf_importer(manager)
        enable_mjcf_importer(manager)
        self.assertEqual(manager.name, "isaacsim.asset.importer.mjcf")
        self.assertTrue(manager.enabled)
        self.assertEqual(manager.count, 1)

    def test_missing_importer_fails_explicitly(self):
        class BrokenManager:
            def is_extension_enabled(self, name):
                return False
            def set_extension_enabled_immediate(self, name, enabled):
                pass
        with self.assertRaisesRegex(RuntimeError, "Could not enable"):
            enable_mjcf_importer(BrokenManager())


if __name__ == "__main__":
    unittest.main()
