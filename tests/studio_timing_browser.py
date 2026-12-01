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
            expect(page.locator(".studio-dock-panel")).to_have_count(3)
            expect(page.locator(".studio-page-title")).not_to_be_visible()
            expect(page.locator(".studio-timing-interval [role=slider]")).to_have_count(2)
            expect(page.locator(".studio-dock-split")).to_have_count(2)
            expect(page.locator(".studio-timing-graph svg path[marker-end]")).to_have_count(7)
            page.get_by_role("button",name="Importar rosbag",exact=True).click()
            page.locator(".q-field").filter(has_text="Ruta en el servidor").locator("input").fill(str(path))
            page.get_by_role("button",name="Abrir",exact=True).click()
            expect(page.get_by_text("66 campos · 5 muestras",exact=False)).to_be_visible(timeout=20000)
            # Keyboard moves both independent range handles; each confirmation
            # updates the numeric bounds and recalculates the selected samples.
            handles=page.locator(".studio-timing-interval [role=slider]")
            handles.first.focus()
            handles.first.press("ArrowRight")
            # Move by 25% of the full 40 ms axis using the actual track.
            track=page.locator(".studio-timing-interval .q-slider__track-container")
            bounds=track.bounding_box()
            page.mouse.move(bounds["x"],bounds["y"]+bounds["height"]/2)
            page.mouse.down()
            page.mouse.move(bounds["x"]+bounds["width"]*.25,bounds["y"]+bounds["height"]/2,steps=6)
            page.mouse.up()
            expect(page.get_by_text("66 campos · 4 muestras",exact=False)).to_be_visible(timeout=20000)
            # Numeric values are another precise way to set the same range.
            field=page.locator(".studio-timing-start input")
            field.fill("0")
            field.press("Enter")
            expect(page.get_by_text("66 campos · 5 muestras",exact=False)).to_be_visible(timeout=20000)
            field=page.locator(".studio-timing-end input")
            field.fill("0.03")
            field.press("Enter")
            expect(page.get_by_text("66 campos · 4 muestras",exact=False)).to_be_visible(timeout=20000)
            field.fill("0.04")
            field.press("Enter")
            expect(page.get_by_text("66 campos · 5 muestras",exact=False)).to_be_visible(timeout=20000)
            page.locator('[data-graph-key="estimator"]').click()
            expect(page.locator('[data-dock-key="metrics"]').get_by_text("Estimador",exact=True)).to_be_visible()
            expect(page.locator('[data-graph-key="estimator"]')).to_have_attribute("aria-pressed","true")
            page.locator('[data-graph-key="joints"] text').first.click()
            expect(page.locator('[data-dock-key="metrics"]').get_by_text("Estado articular",exact=True)).to_be_visible()
            page.get_by_role("button",name="Ciclo siguiente").click()
            expect(page.locator(".q-field").filter(has_text="Índice del ciclo").locator("input")).to_have_value("1")
            expect(page.get_by_text("2/5 ·",exact=False)).to_be_visible()
            graph=page.locator(".studio-timing-graph svg")
            before=graph.get_attribute("viewBox")
            graph.hover()
            page.mouse.wheel(0,-200)
            expect(graph).not_to_have_attribute("viewBox",before)
            page.get_by_role("button",name="Encuadrar grafo").click()
            expect(graph).to_have_attribute("viewBox",before)
            # Resize and hide/restore a panel without removing the graph.
            divider=page.locator('.studio-dock-split[data-path=""]')
            bounds=divider.bounding_box()
            panel=page.locator('[data-dock-key="metrics"]')
            width=panel.bounding_box()["width"]
            page.mouse.move(bounds["x"]+bounds["width"]/2,bounds["y"]+bounds["height"]/2)
            page.mouse.down()
            page.mouse.move(bounds["x"]-60,bounds["y"]+bounds["height"]/2,steps=6)
            page.mouse.up()
            page.wait_for_function(f'document.querySelector(\'[data-dock-key="metrics"]\').offsetWidth > {width+25}')
            panel.locator(".studio-dock-header button").click()
            expect(panel).not_to_be_visible()
            page.get_by_role("button",name="Paneles").click()
            page.get_by_text("Mostrar Métricas",exact=True).click()
            expect(panel).to_be_visible()
            page.get_by_role("button",name="Guardar",exact=True).click()
            page.locator(".q-dialog .q-field input").fill(profile)
            page.locator(".q-dialog").get_by_role("button",name="Guardar",exact=True).click()
            expect(page.get_by_text("Perfil guardado",exact=True).last).to_be_visible(timeout=20000)
            meta, saved = profiles.load(profile)
            assert meta["summary"]["samples"] == 5
            assert meta["robot"] == "soberano"
            page.locator(".q-field").filter(has_text="Robot").click()
            page.get_by_text("illustrative",exact=True).last.click()
            expect(page.locator(".studio-dock-panel")).to_have_count(3)
            expect(page.get_by_text("Sin grabación",exact=True).first).to_be_visible()
            page.locator(".q-field").filter(has_text="Robot").click()
            page.get_by_text("soberano",exact=True).last.click()
            expect(page.locator(".studio-timing-profile")).to_be_visible()
            page.locator(".studio-timing-profile").click()
            page.get_by_role("option",name=profile,exact=True).click()
            expect(page.get_by_text("66 campos · 5 muestras",exact=False)).to_be_visible(timeout=20000)
            page.get_by_role("button",name="Descripción",exact=True).click()
            expect(page.locator(".studio-robot-frame")).to_be_visible()
            assert len(saved.receipt_ns) == 5
            browser.close()
    finally:
        if profile in profiles.list():
            profiles.delete(profile)
