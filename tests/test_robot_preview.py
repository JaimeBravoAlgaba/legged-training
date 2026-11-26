"""Offline preview resolution and asset confinement checks."""
import json
import tempfile
import shutil
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from legged_training.studio.robot_preview import PreviewService, preview_signature

URDF = """<robot name="fixture">
<link name="base"><inertial><mass value="2.5"/></inertial>
<visual><origin xyz="0 0 .1"/><geometry><mesh filename="package://fixture/meshes/body.obj" scale="2 1 1"/></geometry></visual>
<collision><origin xyz="0 0 .2"/><geometry><box size=".4 .2 .1"/></geometry></collision></link>
<link name="leg"><inertial><mass value=".5"/></inertial>
<visual><geometry><cylinder radius=".05" length=".2"/></geometry></visual></link>
<joint name="FL_thigh_joint" type="revolute"><parent link="base"/><child link="leg"/>
<axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="10"/></joint></robot>"""

class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.repo=self.root/"sources"/"description"
        (self.repo/"meshes").mkdir(parents=True)
        (self.repo/"urdf").mkdir()
        (self.repo/"urdf"/"robot.urdf").write_text(URDF)
        self.mesh=self.repo/"meshes"/"body.obj"
        self.mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        self.spec={"name":"fixture","description_repo":"description","urdf":"urdf/robot.urdf",
                   "mesh_packages":{"fixture":"."},"initial_joint_angles":{"thigh":.6}}
        self.configs=self.root/"configs"/"robots"
        self.configs.mkdir(parents=True)
        self.write()
        self.service=PreviewService(self.root,self.root/"sources")

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        (self.configs/"fixture.yaml").write_text(json.dumps(self.spec))

    def test_visual_collision_pose_and_mass(self):
        data=self.service.prepare("fixture")
        self.assertEqual(data["mass"],3)
        self.assertEqual(data["joints"],{"FL_thigh_joint":.6})
        visual=ET.fromstring(data["visual"]).find("./link/visual")
        self.assertEqual(visual.find("origin").get("xyz"),"0 0 .1")
        self.assertEqual(visual.find("./geometry/mesh").get("scale"),"2 1 1")
        collision=ET.fromstring(data["collisions"]).find("./link/visual")
        self.assertEqual(collision.find("origin").get("xyz"),"0 0 .2")
        token=data["asset_base"].split("/")[-2]
        self.assertEqual(self.service.asset(token,"meshes/body.obj"),self.mesh)
        with self.assertRaises(OSError):
            self.service.asset(token,"urdf/robot.urdf")

    def test_missing_mesh_and_safe_fallback(self):
        self.mesh.unlink()
        data=self.service.prepare("fixture")
        self.assertTrue(data["missing"])
        self.assertIsNotNone(ET.fromstring(data["visual"]).find("./link/visual/geometry/box"))

    def test_symlink_and_path_escape(self):
        outside=self.root/"secret.obj"
        outside.write_text("secret")
        self.mesh.unlink()
        self.mesh.symlink_to(outside)
        data=self.service.prepare("fixture")
        self.assertTrue(data["missing"])
        token=data["asset_base"].split("/")[-2]
        with self.assertRaises(OSError):
            self.service.asset(token,"meshes/body.obj")
        self.spec["urdf"]="../../secret.obj"
        self.write()
        with self.assertRaises(ValueError):
            self.service.prepare("fixture")

    @unittest.skipUnless(shutil.which("xacro"),"Xacro executable not installed")
    def test_canonical_xacro(self):
        # The real Xacro helper expects a quadruped with 12 actuated joints.
        directory=self.repo/"xacro"
        directory.mkdir()
        body=['<robot name="fixture" xmlns:xacro="http://www.ros.org/wiki/xacro">','<link name="base"/>']
        for i in range(12):
            body.append(f'<link name="link{i}"><visual><geometry><box size=".1 .1 .1"/></geometry></visual></link>')
            parent="base" if i==0 else f"link{i-1}"
            body.append(f'<joint name="joint{i}" type="revolute"><parent link="{parent}"/><child link="link{i}"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="1" velocity="1"/></joint>')
        body.append("</robot>")
        (directory/"robot.xacro").write_text("".join(body))
        self.spec.update(xacro="xacro/robot.xacro",xacro_package="fixture",preview_joint_angles={"joint0":.7})
        self.write()
        data=self.service.prepare("fixture")
        self.assertEqual(len(data["joints"]),12)
        self.assertEqual(data["joints"]["joint0"],.7)

    def test_relative_mesh_and_revision(self):
        urdf=self.repo/"urdf"/"robot.urdf"
        urdf.write_text(URDF.replace("package://fixture/meshes/body.obj","../meshes/body.obj"))
        first=self.service.prepare("fixture")
        self.assertFalse(first["missing"])
        self.mesh.write_text("v 0 0 0\n")
        self.assertNotEqual(first["asset_base"],self.service.prepare("fixture")["asset_base"])
        self.assertEqual(preview_signature(self.spec),preview_signature({**self.spec,"effort_limit_nm":20}))

if __name__=="__main__":
    unittest.main()
