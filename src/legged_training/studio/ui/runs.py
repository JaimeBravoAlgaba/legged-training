"""Persistent execution browser and real-time log viewer."""
from __future__ import annotations

from nicegui import ui

from legged_training.studio.jobs import JobService
from legged_training.studio.ui.layout import shell, notify_error, panel_heading


@ui.page("/runs")
def runs():
    shell("/runs", "Ejecuciones",
          "Supervisa trabajos independientes del navegador y revisa los logs y estados persistentes.")
    jobs = JobService()
    state = {"id": None}
    with ui.row().classes("w-full items-start gap-4").style("flex-wrap:wrap"):
        with ui.card().classes("studio-panel").style("width:370px;max-width:100%"):
            with ui.row().classes("w-full items-center justify-between"):
                panel_heading("Historial", "Entrenamientos, tests y simulaciones")
                ui.button(icon="refresh", on_click=lambda: browser.refresh()).props("flat round dense")
            @ui.refreshable
            def browser():
                records = jobs.list_all()
                if not records:
                    ui.label("No hay ejecuciones. Crea una desde Experimentos.").classes("studio-muted")
                for rec in records:
                    item = jobs.status(rec["id"])
                    with ui.row().classes("items-center w-full justify-between gap-2"):
                        with ui.column().classes("gap-0").style("max-width:260px"):
                            ui.label(item["name"]).classes("text-caption")
                            ui.label(f"{item['id']}  ·  {item['kind']}").classes("studio-muted text-caption")
                        ui.button(icon="chevron_right", on_click=lambda id=item["id"]: select(id)).props("flat round dense")
            browser()
        with ui.card().classes("studio-panel flex-1").style("min-width:320px"):
            @ui.refreshable
            def detail():
                if state["id"] is None:
                    ui.label("Selecciona una ejecución para ver su estado y los logs.").classes("studio-muted")
                    return
                try:
                    item = jobs.status(state["id"])
                except Exception as exc:
                    notify_error(exc)
                    return
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    panel_heading(item["name"], f"{item['kind']} · {item['id']}")
                    ui.badge(item["status"].upper(), color=(
                        "positive" if item["status"] == "completed" else
                        "negative" if item["status"] in {"failed", "interrupted"} else
                        "warning" if item["status"] == "cancelled" else "primary"
                    ))
                ui.label("Creado: " + item["created"]).classes("studio-muted text-caption")
                if item["status"] in {"starting", "running"}:
                    with ui.dialog() as confirm, ui.card().classes("studio-panel"):
                        ui.label("¿Detener este trabajo y su simulación?").classes("text-subtitle1")
                        ui.label("Se enviará SIGTERM al grupo de procesos de Isaac Lab.")
                        with ui.row():
                            ui.button("Cancelar", on_click=confirm.close).props("flat")
                            def stop():
                                try:
                                    jobs.stop(item["id"])
                                    confirm.close()
                                    detail.refresh()
                                    browser.refresh()
                                    ui.notify("Solicitud de parada enviada", type="warning")
                                except Exception as exc:
                                    notify_error(exc)
                            ui.button("Detener trabajo", on_click=stop, color="negative")
                    ui.button("Detener", icon="stop", on_click=confirm.open, color="negative").props("outline")
                ui.separator().style("background:#333c4b")
                ui.label("Salida del proceso").classes("studio-section")
                ui.code(jobs.tail(item["id"], limit=8000), language="text").classes(
                    "w-full text-caption"
                ).style("max-height:470px;overflow:auto;white-space:pre-wrap")
                ui.label("Los trabajos continúan ejecutándose al cerrar el navegador.").classes("studio-muted text-caption")
            detail()

    def select(identifier: str):
        state["id"] = identifier
        detail.refresh()

    def refresh():
        browser.refresh()
        if state["id"] is not None:
            detail.refresh()

    ui.timer(3.0, refresh)
