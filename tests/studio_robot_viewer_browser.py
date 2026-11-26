"""Chromium WebGL smoke test with a local articulated fixture, no Isaac or CAD."""
import json
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from legged_training.settings import ROOT
from legged_training.studio.environment import EnvironmentService

sources=EnvironmentService().cpp_sources()
repo=sources/"studio-viewer-fixture"
repo.mkdir(parents=True,exist_ok=False)
configs=ROOT/"configs"/"robots"
names=("viewer_fixture","viewer_missing")
urdf="""<robot name="viewer">
<link name="base"><inertial><mass value="2"/><origin xyz="0 0 0"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial>
<visual><geometry><box size=".4 .2 .1"/></geometry><material name="blue"><color rgba=".2 .4 .8 1"/></material></visual>
<collision><geometry><box size=".42 .21 .11"/></geometry></collision></link>
<link name="leg"><visual><origin xyz="0 0 -.1"/><geometry><cylinder radius=".025" length=".2"/></geometry></visual></link>
<joint name="FL_thigh_joint" type="revolute"><origin xyz=".15 0 0"/><parent link="base"/><child link="leg"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="10" velocity="10"/></joint></robot>"""
try:
    (repo/"robot.urdf").write_text(urdf)
    (repo/"missing.urdf").write_text(urdf.replace('<box size=".4 .2 .1"/>','<mesh filename="missing.dae"/>'))
    for name,filename in zip(names,("robot.urdf","missing.urdf")):
        (configs/(name+".yaml")).write_text(json.dumps({"name":name,"description_repo":repo.name,
            "urdf":filename,"initial_joint_angles":{"thigh":.6}}))
    with sync_playwright() as p:
        browser=p.chromium.launch(args=["--use-gl=angle","--use-angle=swiftshader","--enable-unsafe-swiftshader"])
        page=browser.new_page(viewport={"width":1920,"height":1080})
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.goto("http://127.0.0.1:8765/robots?name=viewer_fixture")
        frame=page.frame_locator(".studio-robot-frame")
        expect(frame.locator("#status")).to_have_attribute("data-state","ready",timeout=30000)
        expect(frame.locator("#metadata")).to_contain_text("viewer_fixture")
        expect(frame.locator("canvas")).to_be_visible()
        assert page.locator(".studio-robot-viewer").bounding_box()["x"]>page.locator(".studio-robots-editor").bounding_box()["x"]
        for mode in ("collisions","overlay","visual"):
            button=frame.locator(f'[data-mode="{mode}"]')
            button.click()
            expect(button).to_have_attribute("aria-pressed","true")
        for view in ("front","side","top","iso"):
            frame.locator(f'[data-view="{view}"]').click()
        page.get_by_role("button",name="viewer_missing.yaml",exact=True).click()
        expect(frame.locator("#status")).to_have_attribute("data-state","ready",timeout=30000)
        expect(frame.locator("#metadata")).to_contain_text("viewer_missing")
        expect(frame.locator("#warnings")).to_be_visible()
        frame.locator("#warnings summary").click()
        expect(frame.locator("#warning-list")).to_contain_text("missing.dae")
        page.set_viewport_size({"width":1000,"height":800})
        expect(frame.locator("canvas")).to_be_visible()
        assert not errors,errors
        browser.close()
finally:
    for name in names:(configs/(name+".yaml")).unlink(missing_ok=True)
    shutil.rmtree(repo)
