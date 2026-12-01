"""Offline Studio timing smoke test with real synthetic SQLite bag."""
import tempfile
from pathlib import Path
from uuid import uuid4

from playwright.sync_api import sync_playwright, expect
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore
from legged_training.timing import FIELDS, Profiles
from test_timing import fixture

store = get_typestore(Stores.ROS2_HUMBLE)
msgtype = "std_msgs/msg/Float64MultiArray"
types = store.types
record = fixture()
profile = "browser_" + uuid4().hex
profiles = Profiles()
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)/"bag"
    with Writer(path,version=9) as writer:
        conn = writer.add_connection("/debug/timing",msgtype,typestore=store)
        for i,row in enumerate(record.values):
            dim = types["std_msgs/msg/MultiArrayDimension"](",".join(FIELDS),66,66)
            msg = types[msgtype](types["std_msgs/msg/MultiArrayLayout"]([dim],0),row)
            writer.write(conn,int(record.receipt_ns[i])+1,store.serialize_cdr(msg,msgtype))
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width":1440,"height":900})
            page.goto("http://127.0.0.1:8765/robots?name=soberano")
            expect(page.locator(".studio-robot-frame")).to_be_visible()
            page.get_by_role("button",name="Timing",exact=True).click()
            expect(page.get_by_text("Caracterización temporal · soberano")).to_be_visible()
            page.locator(".q-field").filter(has_text="Ruta en el servidor").locator("input").fill(str(path))
            page.get_by_role("button",name="Abrir",exact=True).click()
            expect(page.get_by_text("66 campos · 5 muestras",exact=False)).to_be_visible(timeout=20000)
            expect(page.get_by_text("period_mean_ms",exact=True)).to_be_visible(timeout=20000)
            page.get_by_role("button",name="Estimador",exact=True).click()
            expect(page.get_by_role("button",name="estimator_input_age_ms",exact=True)).to_be_visible()
            page.get_by_role("button",name="Ciclo siguiente").click()
            expect(page.locator(".q-field").filter(has_text="Índice del ciclo").locator("input")).to_have_value("1")
            page.locator(".q-field").filter(has_text="ID del perfil").locator("input").fill(profile)
            page.get_by_role("button",name="Guardar perfil",exact=True).click()
            expect(page.get_by_text("Perfil guardado",exact=True).last).to_be_visible(timeout=20000)
            meta, saved = profiles.load(profile)
            assert meta["summary"]["samples"] == 5
            assert meta["robot"] == "soberano"
            page.get_by_role("button",name="illustrative.yaml",exact=True).click()
            expect(page.get_by_text("Caracterización temporal · illustrative")).to_be_visible()
            page.locator(".q-field").filter(has_text="Perfil guardado").click()
            expect(page.get_by_role("option",name=profile,exact=True)).to_have_count(0)
            page.keyboard.press("Escape")
            page.get_by_role("button",name="soberano.yaml",exact=True).click()
            expect(page.get_by_text("Caracterización temporal · soberano")).to_be_visible()
            page.get_by_role("button",name="Descripción",exact=True).click()
            expect(page.locator(".studio-robot-frame")).to_be_visible()
            assert len(saved.receipt_ns) == 5
            browser.close()
    finally:
        if profile in profiles.list():
            profiles.delete(profile)
