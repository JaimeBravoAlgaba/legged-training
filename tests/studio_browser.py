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
from legged_training.studio.jobs import JobService
from datetime import datetime, timezone

run = ROOT / "outputs" / "studio_browser_test"
run.mkdir(parents=True, exist_ok=True)
(run / "experiment.json").write_text(json.dumps({
    "robot": {"name": "soberano"}, "controller": {"mode": "static"},
    "scenario": {"name": "flat_ground_mixed"},
    "simulation": {"num_envs": 1},
}))
(run / "model_50.pt").write_bytes(b"old checkpoint")
(run / "model_100.pt").write_bytes(b"latest checkpoint")
writer = EventFileWriter(str(run))
for i in range(3):
    writer.add_event(Event(step=i, wall_time=i+1, summary=Summary(value=[
        Summary.Value(tag="Train/mean_reward", simple_value=i),
        Summary.Value(tag="Train/mean_reward/time", simple_value=i*2),
        Summary.Value(tag="Residual/rms", simple_value=i*.1),
        Summary.Value(tag="Train/mean_episode_length", simple_value=i+100),
        Summary.Value(tag="Loss/value_function", simple_value=i*.2),
        Summary.Value(tag="Loss/surrogate", simple_value=i*.3)])))
writer.close()
# A finished managed training run exposes real progress data without Isaac.
jobs = JobService()
identity = "studio-browser-progress"
folder = jobs.folder / identity
folder.mkdir(exist_ok=True)
(folder / "run.json").write_text(json.dumps({"run":str(run),"iterations":10,"start_iteration":0}))
(folder / "exit.json").write_text(json.dumps({"returncode":0,"cancelled":True}))
with jobs._connection() as conn:
    conn.execute("INSERT OR REPLACE INTO jobs (id,kind,created,name,status,folder,argv,worker_pid) VALUES (?,?,?,?,?,?,?,?)",
                 (identity,"train",datetime.now(timezone.utc).isoformat(),"Browser test","cancelled",str(folder),"[]",0))

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://127.0.0.1:8765/runs")
    expect(page.locator(".studio-dock-panel")).to_have_count(3)
    expect(page.locator(".studio-dock-split")).to_have_count(2, timeout=20000)
    expect(page.get_by_text("5 métricas disponibles").first).to_be_visible(timeout=20000)
    expect(page.locator(".studio-page-actions").get_by_role("button",name="Exportar CSV completo")).to_be_visible()
    expect(page.locator(".studio-run-iterations")).to_have_text("3 / 10 iteraciones",timeout=20000)
    expect(page.locator(".studio-run-percent")).to_have_text("30.0%")
    track=page.locator(".studio-run-progress-track")
    assert track.bounding_box()["width"]>=230
    assert track.bounding_box()["height"]>=8
    assert page.locator(".studio-run-status").bounding_box()["height"]>=70
    title_box=page.locator(".studio-page-title").bounding_box()
    actions_box=page.locator(".studio-page-actions").bounding_box()
    assert actions_box["x"]>title_box["x"] and abs(actions_box["y"]-title_box["y"])<45
    assert track.bounding_box()["y"]+track.bounding_box()["height"] < page.locator(".studio-dock").bounding_box()["y"]
    metrics = page.locator('[data-dock-key="metrics"]')
    terminal = page.locator('[data-dock-key="console"]')
    assert terminal.bounding_box()["x"] > metrics.bounding_box()["x"]
    expect(metrics.locator(".studio-chart-card")).to_have_count(4)
    expect(metrics.locator(".studio-metrics-select .q-chip")).to_have_count(0)
    expect(metrics.locator(".studio-metrics-select")).to_contain_text("Métricas · 4")
    assert metrics.locator(".studio-metrics-toolbar").bounding_box()["height"]<85
    smooth_input=metrics.locator(".studio-smoothing-input input")
    expect(smooth_input).to_have_value("0.60")
    metrics.get_by_role("button",name="Aumentar suavizado").click()
    expect(smooth_input).to_have_value("0.65")
    metrics.get_by_role("button",name="Reducir suavizado").click()
    expect(smooth_input).to_have_value("0.60")
    metrics.locator('[data-metric="Loss/surrogate"] .studio-chart-remove').click()
    expect(metrics.locator(".studio-chart-card")).to_have_count(3)
    expect(metrics.locator(".studio-metrics-select")).to_contain_text("Métricas · 3")
    metrics.locator(".studio-metrics-select").click()
    expect(page.locator(".studio-metric-active")).to_have_count(3)
    page.get_by_text("Loss/surrogate",exact=True).click()
    page.keyboard.press("Escape")
    expect(metrics.locator(".studio-chart-card")).to_have_count(4)
    first = metrics.locator('[data-metric="Train/mean_reward"]')
    second = metrics.locator('[data-metric="Train/mean_episode_length"]')
    # Ensure the plot is responsive and its legend does not consume the axes.
    page.wait_for_function("""() => {
        const p=document.querySelector('[data-metric="Train/mean_reward"] .js-plotly-plot');
        return p?._fullLayout?._size?.w > p.clientWidth * .65 && p._fullLayout.showlegend === false;
    }""", timeout=20000)
    src = first.locator(".studio-chart-handle").bounding_box()
    dst = second.locator(".studio-chart-handle").bounding_box()
    page.mouse.move(src["x"]+src["width"]/2, src["y"]+src["height"]/2)
    page.mouse.down()
    page.mouse.move(dst["x"]+dst["width"]/2, dst["y"]+dst["height"]/2, steps=10)
    page.mouse.up()
    page.wait_for_function("""() => {
        const a=document.querySelector('[data-metric="Train/mean_reward"]');
        const b=document.querySelector('[data-metric="Train/mean_episode_length"]');
        return Number(a.style.order)>Number(b.style.order);
    }""")
    first.locator(".studio-chart-width").click()
    expect(first).to_have_attribute("data-wide", "true")
    first.locator(".studio-chart-width").click()
    expect(first).to_have_attribute("data-wide", "false")
    # Move the divider between metrics and terminal. Both panes resize.
    divider = page.locator('.studio-dock-split[data-path="b"]')
    b = divider.bounding_box()
    before = metrics.bounding_box()["width"]
    page.mouse.move(b["x"] + b["width"]/2, b["y"] + b["height"]/2)
    page.mouse.down()
    page.mouse.move(b["x"] - 100, b["y"] + b["height"]/2, steps=10)
    page.mouse.up()
    page.wait_for_function(f"document.querySelector('[data-dock-key=metrics]').offsetWidth < {before-50}")
    # Resize the whole viewport: root fits, saved ratio remains the same.
    page.set_viewport_size({"width": 1440, "height": 900})
    page.wait_for_timeout(300)
    root = page.locator(".studio-dock").bounding_box()
    assert root["x"] + root["width"] <= 1441
    assert root["y"] + root["height"] <= 901
    page.get_by_role("button", name="Añadir panel de métricas").click()
    expect(page.locator(".studio-dock-panel")).to_have_count(4)
    expect(page.locator(".studio-dock-split")).to_have_count(3)
    extra = page.locator('[data-dock-key="metrics-1"]')
    src = extra.locator(".studio-dock-handle").bounding_box()
    dst = terminal.bounding_box()
    page.mouse.move(src["x"] + src["width"]/2, src["y"] + src["height"]/2)
    page.mouse.down()
    page.mouse.move(dst["x"] + dst["width"]/2, dst["y"] + 35, steps=12)
    expect(page.locator(".studio-dock-preview")).to_be_visible()
    page.mouse.up()
    page.wait_for_function("document.querySelector('[data-dock-key=metrics-1]').offsetTop < document.querySelector('[data-dock-key=console]').offsetTop")
    with page.expect_download() as download:
        page.get_by_role("button", name="Exportar CSV completo").click()
    rows = list(csv.DictReader(io.StringIO(Path(download.value.path()).read_text())))
    assert len(rows) == 18, rows
    assert {row["metric"] for row in rows} == {"Train/mean_reward", "Train/mean_reward/time", "Residual/rms", "Train/mean_episode_length", "Loss/value_function", "Loss/surrogate"}
    saved = page.evaluate("JSON.parse(localStorage.getItem('legged-studio-dock-v2')).tree")
    page.reload()
    expect(page.locator(".studio-dock-panel")).to_have_count(4, timeout=20000)
    expect(page.locator(".studio-dock-split")).to_have_count(3)
    assert page.evaluate("JSON.parse(localStorage.getItem('legged-studio-dock-v2')).tree") == saved
    page.wait_for_function("""() => {
        const a=document.querySelector('[data-metric="Train/mean_reward"]');
        const b=document.querySelector('[data-metric="Train/mean_episode_length"]');
        return a && b && Number(a.style.order)>Number(b.style.order);
    }""", timeout=20000)
    expect(page.locator('[data-dock-key="status"]')).to_have_count(0)
    page.locator(".studio-run-rename").click()
    page.get_by_label("Nombre", exact=True).fill("Prueba residual q y dq")
    page.get_by_role("button", name="Guardar nombre", exact=True).click()
    expect(page.locator(".studio-run-chooser input")).to_have_value("Prueba residual q y dq")
    expect(page.locator('[data-dock-key="history"]')).to_have_count(0)
    expect(page.locator(".studio-run-chooser")).to_be_visible()
    expect(page.get_by_role("button",name="Simular checkpoint",exact=True)).to_have_count(0)
    page.get_by_role("button",name="Antiguos",exact=True).click()
    expect(page.get_by_text("1 seleccionados",exact=False)).to_be_visible()
    page.get_by_role("button",name="Evaluar headless",exact=True).click()
    expect(page.get_by_text("Comparar checkpoints en headless",exact=True)).to_be_visible()
    expect(page.get_by_label("Episodios por política")).to_have_value("32")
    page.get_by_role("button",name="Cancelar",exact=True).click()
    page.get_by_role("button", name="Eliminar seleccionados").click()
    page.get_by_role("button", name="Eliminar definitivamente").click()
    expect(page.get_by_text("Eliminados 1 checkpoints", exact=False)).to_be_visible()
    assert not (run / "model_50.pt").exists()
    assert (run / "model_100.pt").is_file()
    assert (run / "experiment.json").is_file()
    assert json.loads((run / "studio_name.json").read_text())["name"] == "Prueba residual q y dq"
    (run/"evaluations").mkdir(exist_ok=True)
    for index,nominal in enumerate((True,False)):
        (run/"evaluations"/f"test_{index}.json").write_text(json.dumps({
            "comparison_id":"test_batch","nominal_only":nominal,
            "checkpoint":None if nominal else str(run/"model_100.pt"),
            "mean_step_reward":0.1+index,"completion_fraction":1.0,
            "episodes_finished":32,"metrics":{"vx_abs_error":0.1-index*0.05},
        }))
    page.get_by_role("button",name="Resultados de evaluación",exact=True).click()
    expect(page.get_by_role("columnheader",name="Nominal",exact=True)).to_be_visible()
    expect(page.get_by_role("columnheader",name="model_100.pt",exact=True)).to_be_visible()
    expect(page.get_by_text("vx_abs_error",exact=True)).to_be_visible()
    page.get_by_role("button",name="Cerrar",exact=True).click()
    page.locator(".studio-page-actions").get_by_role("button",name="Comparar runs",exact=True).click()
    expect(page.get_by_text("Comparar métricas entre ejecuciones",exact=True)).to_be_visible()
    page.get_by_role("button",name="Cerrar",exact=True).click()
    assert not errors, errors
    browser.close()
