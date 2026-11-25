"""Shared non-training job history and bounded live console."""
from __future__ import annotations

import asyncio
from pathlib import Path
from nicegui import ui
from legged_training.run_management import run_name
from legged_training.studio.monitoring import clean_console
from legged_training.studio.ui.layout import panel_heading, notify_error

ACTIVE = {"running", "starting", "stopping", "closing"}
STATUS = {
    "running": ("En ejecución", "primary"), "starting": ("Iniciando", "info"),
    "closing": ("Cerrando", "orange-8"), "stopping": ("Deteniendo", "orange-8"),
    "completed": ("Completado", "positive"), "failed": ("Error", "negative"),
    "cancelled": ("Detenido", "grey-7"), "interrupted": ("Interrumpido", "negative"),
}


def job_monitor(jobs, accepts, *, selected="", title="Historial de simulaciones"):
    with ui.card().classes("studio-panel w-full gap-2"):
        panel_heading(title, "Trabajos supervisados · no modifica la configuración del entrenamiento")
        chooser = ui.select({}, label="Trabajo").props("outlined dense use-input").classes("w-full")
        with ui.row().classes("w-full items-center"):
            badge = ui.badge("Sin selección", color="grey-8")
            details = ui.label("").classes("studio-muted text-caption")
            ui.space()
            def stop():
                try:
                    jobs.stop(chooser.value)
                except Exception as exc:
                    notify_error(exc)
            stop_button = ui.button("Detener", icon="stop", color="negative", on_click=stop).props("outline dense")
            stop_button.set_enabled(False)
        output = ui.label("").style("white-space:pre-wrap;overflow-wrap:anywhere;font:12px monospace;background:#0d1118;padding:12px;border-radius:6px;height:300px;overflow:auto;width:100%")
        follow = ui.switch("Seguir salida", value=True)
        with ui.expansion("Resultado de la prueba").classes("w-full") as result_panel:
            result = ui.code("",language="json").classes("w-full")
        result_panel.set_visibility(False)
        busy = False

        async def tick():
            nonlocal busy
            if busy:
                return
            busy = True
            try:
                current_value=chooser.value
                def read():
                    records = [rec for rec in jobs.list_all(limit=500) if accepts(rec["kind"])]
                    options = {rec["id"]: f"{rec['name']} · {rec['kind']} · {rec['id'][:6]}" for rec in records}
                    value = current_value if current_value in options else selected if selected in options else next(iter(options), None)
                    if not value:
                        return options, None, None, ""
                    item = jobs.status(value)
                    return options, value, item, clean_console(jobs.tail(value, limit=60000))
                options, value, item, text = await asyncio.to_thread(read)
                if chooser.options != options or chooser.value != value:
                    chooser.set_options(options, value=value)
                if item:
                    status, color = STATUS.get(item["status"], (item["status"], "grey-7"))
                    badge.text = status
                    badge.props(f"color={color}")
                    details.text = item["name"] + " · " + item["kind"]
                    try:
                        base=Path(item["run"]).resolve()
                        file=(base/item["training"]["result_file"]).resolve()
                        if not file.is_relative_to(base) or not file.is_file():raise ValueError("Invalid result")
                        result.content=file.read_text()
                        result_panel.set_visibility(True)
                    except (OSError,KeyError,ValueError,TypeError):
                        result_panel.set_visibility(False)
                    stop_button.set_enabled(item["status"] in ACTIVE)
                    if output.text != text:
                        output.text = text
                        if follow.value:
                            ui.run_javascript(f'const e=document.getElementById("c{output.id}");if(e)e.scrollTop=e.scrollHeight;')
                else:
                    badge.text = "Sin selección"
                    badge.props("color=grey-8")
                    details.text = ""
                    output.text = "Todavía no hay trabajos."
                    result_panel.set_visibility(False)
                    stop_button.set_enabled(False)
            except Exception as exc:
                details.text = str(exc)
            finally:
                busy = False

        ui.timer(2, tick)
        ui.timer(.1, tick, once=True)
    return chooser
