"""Multi-robot configuration and physical URDF proxy tests (offline)."""
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from legged_training.cli import parser
from legged_training.robot_sources import make_collision_proxy_urdf, urdf_model_mass
from legged_training.settings import SettingsError, load_experiment, load_yaml


class MultiRobotTest(unittest.TestCase):
    def test_soberano_experiment_uses_its_own_mass_profile(self):
        cfg = load_experiment("soberano_static_residual")
        self.assertEqual(cfg["robot"]["name"], "soberano")
        self.assertEqual(cfg["controller"]["mode"], "static")
        self.assertEqual(cfg["_robot"]["asset_format"], "urdf")
        self.assertTrue(cfg["_paths"]["runtime"].endswith("soberano_static.yaml"))

    def test_soberano_geometry_and_controller_height_agree(self):
        for mode in ("static", "kinematic"):
            cfg = load_experiment("soberano_static_residual", controller=mode)
            robot = cfg["_robot"]
            runtime = load_yaml(cfg["_paths"]["runtime"])["locomotion"]
            self.assertEqual(robot["urdf"], "robots/soberano/urdf/soberano_v0.urdf")
            self.assertNotIn("xacro", robot)
            self.assertAlmostEqual(robot["foot_radius_m"], 0.022)
            self.assertAlmostEqual(runtime["ground_z_O"], robot["foot_radius_m"])
            self.assertAlmostEqual(runtime["base_height"] + runtime["ground_z_O"],
                                   robot["base_height_m"])
            self.assertAlmostEqual(runtime["stance_controller"]["mass_kg"], 15.300816)
            self.assertEqual(robot["initial_joint_angles"],
                             {"hip": 0.0, "thigh": 0.9, "calf": -1.5})

    def test_robot_override_selects_soberano_controller(self):
        cfg = load_experiment("static_residual_flat", robot="soberano")
        self.assertEqual(cfg["_robot"]["name"], "soberano")
        self.assertTrue(cfg["_paths"]["runtime"].endswith("soberano_static.yaml"))
        self.assertIn("soberano_static", cfg["experiment"]["name"])

    def test_kinematic_mode_override_has_matching_native_runtime(self):
        for robot in ("illustrative", "soberano"):
            cfg = load_experiment("static_residual_flat", robot=robot, controller="kinematic")
            self.assertEqual(cfg["controller"]["mode"], "kinematic")
            self.assertTrue(cfg["_paths"]["runtime"].endswith("kinematic.yaml"))

    def test_bad_robot_fails_before_simulation(self):
        with self.assertRaises(SettingsError):
            load_experiment("static_residual_flat", robot="not_a_robot")

    def test_controller_file_mismatch_is_rejected(self):
        with self.assertRaisesRegex(SettingsError, "does not match"):
            load_experiment("static_residual_flat", controller="kinematic", controller_config="static")

    def test_play_accepts_experiment_without_checkpoint(self):
        args = parser().parse_args(["play", "--robot", "soberano", "--controller", "static",
                                    "--nominal-only", "--teleop", "keyboard"])
        self.assertIsNone(args.run)
        self.assertEqual(args.robot, "soberano")
        self.assertEqual(args.controller, "static")
        old = parser().parse_args(["play", "--run", "outputs/a", "--nominal-only"])
        self.assertEqual(str(old.run), "outputs/a")

    def test_collision_proxy_preserves_original_inertias_and_collisions(self):
        xml = """<robot name="test">
          <link name="base">
            <inertial><mass value="6.921"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
            <visual><geometry><mesh filename="package://abc/model.dae"/></geometry></visual>
            <collision><origin xyz="0 0 0.1"/><geometry><box size="0.1 0.2 0.3"/></geometry></collision>
          </link>
        </robot>"""
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "robot.urdf"
            dst = Path(temp) / "proxy.urdf"
            src.write_text(xml)
            make_collision_proxy_urdf(src, dst)
            self.assertAlmostEqual(urdf_model_mass(src), 6.921)
            self.assertAlmostEqual(urdf_model_mass(dst), 6.921)
            root = ET.parse(dst).getroot()
            self.assertIsNone(root.find(".//visual/geometry/mesh"))
            self.assertIsNotNone(root.find(".//visual/geometry/box"))
            self.assertIsNotNone(root.find(".//collision/geometry/box"))
            self.assertEqual(root.find(".//inertial/mass").get("value"), "6.921")
            self.assertEqual(root.find(".//visual/origin").get("xyz"), "0 0 0.1")


if __name__ == "__main__":
    unittest.main()
