"""Real Chromium smoke test for the dock and export, no Isaac required."""
import csv
import io
import json
from pathlib import Path

from playwright.sync_api import sync_playwright, expect
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from legged_training.settings import ROOT

run = ROOT / "outputs" / "studio_browser_test"
run.mkdir(parents=True, exist_ok=True)
(run / "experiment.json").write_text(json.dumps({
    "robot": {"name": "soberano"}, "controller": {"mode": "static"},
    "scenario": {"name": "flat_ground_mixed"},
    "simulation": {"num_envs": 1},
}))
writer = EventFileWriter(str(run))
for i in range(3):
    writer.add_event(Event(step=i, wall_time=i+1, summary=Summary(value=[
        Summary.Value(tag="Train/mean_reward", simple_value=i),
        Summary.Value(tag="Train/mean_reward/time", simple_value=i*2),
        Summary.Value(tag="Residual/rms", simple_value=i*.1)])))
writer.close()

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, accept_downloads=True)
    page.goto("http://127.0.0.1:8765/runs")
    expect(page.locator(".studio-dock-panel")).to_have_count(5)
    page.wait_for_function("window.leggedDock && document.querySelector('[data-dock-key=metrics]').style.order === '2'")
    expect(page.get_by_text("2 métricas disponibles").first).to_be_visible(timeout=20000)
    metrics = page.locator('[data-dock-key="metrics"]')
    terminal = page.locator('[data-dock-key="console"]')
    assert terminal.bounding_box()["x"] > metrics.bounding_box()["x"]
    terminal.locator('[data-dock-step="-1"]').click()
    expect(terminal).to_have_attribute("style", __import__("re").compile(r"--dock-span:\s*4"))
    page.get_by_role("button", name="Añadir panel de métricas").click()
    expect(page.locator(".studio-dock-panel")).to_have_count(6)
    extra = page.locator('[data-dock-key="metrics-1"]')
    extra.locator(".studio-dock-handle").drag_to(metrics.locator(".studio-dock-header"), target_position={"x":20,"y":10})
    page.wait_for_function("JSON.parse(localStorage.getItem('legged-studio-dock-v1')).order?.indexOf('metrics-1') < JSON.parse(localStorage.getItem('legged-studio-dock-v1')).order?.indexOf('metrics')")
    with page.expect_download() as download:
        page.get_by_role("button", name="Exportar CSV completo").click()
    rows = list(csv.DictReader(io.StringIO(Path(download.value.path()).read_text())))
    assert len(rows) == 9, rows
    assert {row["metric"] for row in rows} == {"Train/mean_reward", "Train/mean_reward/time", "Residual/rms"}
    page.reload()
    expect(page.locator(".studio-dock-panel")).to_have_count(6, timeout=15000)
    expect(page.locator('[data-dock-key="console"]')).to_have_attribute("style", __import__("re").compile(r"--dock-span:\s*4"))
    browser.close()
