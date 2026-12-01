"""Offline timing analysis page."""
from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from nicegui import ui, run

from ...timing import GROUPS, FIELDS, STAGES, Profiles, analyze, export_csv, read_bag
from .layout import panel_heading, notify_error
from .timing_diagram import pipeline_diagram


def fmt(value):
    return "—" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)


@ui.page("/timing")
def timing_page():
    ui.navigate.to("/robots?tab=timing")


def timing_panel(robot_name):
    profiles = Profiles()
    state = {"record": None, "selected": None, "data": None, "busy": False, "compare": None, "compare_stats": None, "inspection": {}}
    with ui.column().classes("w-full gap-3"):
        ui.label(f"Caracterización temporal · {robot_name}").classes("studio-section")
        with ui.card().classes("studio-panel w-full"):
            panel_heading("Perfiles temporales", f"Perfiles asociados a {robot_name}")
            with ui.row().classes("w-full items-center"):
                name = ui.input("ID del perfil").props("outlined dense")
                save_button = ui.button("Guardar perfil", icon="save")
                export_button = ui.button("CSV", icon="download")
            with ui.row().classes("w-full items-center"):
                saved = ui.select(profiles.for_robot(robot_name), label="Perfil guardado").classes("min-w-64")
                open_button = ui.button("Abrir perfil")
                compare = ui.select(profiles.for_robot(robot_name), label="Comparar con", clearable=True).classes("min-w-64")
                delete_button = ui.button("Eliminar", color="negative")
            with ui.row().classes("w-full items-center"):
                display_name = ui.input("Nombre visible").props("outlined dense")
                rename_button = ui.button("Actualizar nombre")
            with ui.row().classes("w-full items-center"):
                unassigned = ui.select(profiles.for_robot(None), label="Perfil sin robot", clearable=True).classes("min-w-64")
                adopt_button = ui.button("Asociar a " + robot_name)
            compare_box = ui.column().classes("w-full")

        with ui.card().classes("studio-panel w-full"):
            panel_heading("Importar rosbag", "Directorio ROS 2, SQLite3, MCAP o ZIP. Sin conexión al robot.")
            with ui.row().classes("w-full items-center"):
                path = ui.input("Ruta en el servidor").props("outlined dense").classes("flex-grow")
                load_button = ui.button("Abrir", icon="folder_open")
            status = ui.label("Sin grabación").classes("studio-muted")
            progress = ui.linear_progress(value=0).props("indeterminate")
            progress.set_visibility(False)
            upload = ui.upload(label="Subir .zip, .db3 o .mcap", auto_upload=True,
                               max_file_size=4*1024**3).props('accept=".zip,.db3,.mcap"').classes("w-full")
        with ui.card().classes("studio-panel w-full"):
            panel_heading("Intervalo y frecuencia objetivo")
            with ui.row().classes("w-full items-center"):
                start = ui.number("Desde (s)", value=0, min=0).props("outlined dense")
                end = ui.number("Hasta (s)", value=0, min=0).props("outlined dense")
                target = ui.number("Hz objetivo (opcional)", min=0).props("outlined dense")
                apply_button = ui.button("Analizar")
            summary = ui.row().classes("w-full gap-4")
        with ui.card().classes("studio-panel w-full"):
            panel_heading("Pipeline temporal", "Selecciona un módulo o una conexión para consultar sus mediciones.")
            with ui.row().classes("w-full items-center"):
                diagram_mode = ui.select(["Estadístico", "Por ciclo"], value="Estadístico", label="Vista")
                previous = ui.button(icon="chevron_left").props('flat dense aria-label="Ciclo anterior"')
                cycle = ui.number("Índice del ciclo", min=0, value=0, precision=0)
                following = ui.button(icon="chevron_right").props('flat dense aria-label="Ciclo siguiente"')
            graph = ui.column().classes("w-full")
            detail = ui.column().classes("w-full")
        with ui.card().classes("studio-panel w-full"):
            panel_heading("Cronograma del ciclo", "Mismo índice que el diagrama de bloques · tiempos desde inicio de ciclo")
            gantt = ui.plotly(go.Figure()).classes("w-full").style("height:260px")
        with ui.card().classes("studio-panel w-full"):
            panel_heading("Variables", "Duraciones anidadas no aditivas. Los campos ausentes no son cero.")
            category = ui.select(list(GROUPS), value="Ciclo", label="Categoría").props("outlined dense")
            stats_box = ui.column().classes("w-full")
            with ui.expansion("Frecuencias de actualización y latencias host").classes("w-full"):
                update_table = ui.column().classes("w-full")
            with ui.row().classes("items-center w-full"):
                metric = ui.select(FIELDS, value="period_ms", label="Variable", with_input=True).classes("min-w-64")
                kind = ui.select(["Serie temporal", "Histograma"], value="Serie temporal", label="Gráfica")
            chart = ui.plotly(go.Figure()).classes("w-full").style("height:350px")

    def refresh_profiles():
        options = profiles.for_robot(robot_name)
        saved.set_options(options, value=saved.value if saved.value in options else None)
        compare.set_options(options, value=compare.value if compare.value in options else None)
        unassigned.set_options(profiles.for_robot(None), value=None)

    def busy(value):
        state["busy"] = value
        progress.set_visibility(value)
        for widget in (load_button, upload, apply_button, save_button, open_button, export_button, delete_button, rename_button, adopt_button, saved, compare, unassigned):
            widget.set_enabled(not value)

    def show_stats():
        stats_box.clear()
        if state["data"] is None:
            return
        variables = state["data"]["variables"]
        keys = ["n", "missing", "mean", "std", "p50", "p95", "p99", "min", "max"]
        rows = [{"field": k, **{x: fmt(variables[k][x]) for x in keys}} for k in GROUPS[category.value]]
        with stats_box:
            ui.table(columns=[{"name":"field","label":"Variable","field":"field","align":"left"}] +
                     [{"name":k,"label":k,"field":k} for k in keys], rows=rows,
                     row_key="field").classes("w-full").props("dense flat")

    def show_plot():
        record = state["selected"]
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", margin=dict(l=45,r=20,t=20,b=40))
        if record is not None:
            key = metric.value
            for label, item in (("Actual", record), ("Comparación", state["compare"])):
                if item is None:
                    continue
                values = item.column(key)
                if kind.value == "Histograma":
                    counts, edges = np.histogram(values[np.isfinite(values)], bins=60)
                    fig.add_bar(x=(edges[:-1]+edges[1:])/2, y=counts, name=label, opacity=.65)
                else:
                    # Keep browser payload bounded; preserve min/max per bucket.
                    step = max(1, int(np.ceil(len(values)/3000)))
                    ids = []
                    for i in range(0, len(values), step):
                        part = values[i:i+step]
                        valid = np.flatnonzero(np.isfinite(part))
                        if len(valid):
                            ids.extend(sorted(set([i+valid[np.argmin(part[valid])], i+valid[np.argmax(part[valid])]])))
                        else:
                            ids.append(i)
                    fig.add_scatter(x=item.time[ids], y=values[ids], mode="lines", name=label, connectgaps=False)
            fig.update_layout(barmode="overlay", xaxis_title="s" if kind.value=="Serie temporal" else key)
        chart.update_figure(fig)

    def cycle_index():
        record = state["selected"]
        return min(max(0, int(cycle.value or 0)), len(record.receipt_ns)-1) if record is not None else 0

    def change_cycle(delta):
        record = state["selected"]
        if record is not None:
            cycle.value = min(max(0, cycle_index()+delta), len(record.receipt_ns)-1)

    def select_measurement(key):
        metric.value = key
        for group, keys in GROUPS.items():
            if key in keys:
                category.value = group
                break
        show_plot()

    def show_pipeline():
        graph.clear()
        record = state["selected"]
        with graph:
            pipeline_diagram(state["data"], record, cycle_index(), diagram_mode.value == "Por ciclo",
                             select_measurement, detail, state["inspection"])
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", margin=dict(l=45,r=20,t=20,b=40),
                          barmode="overlay", xaxis_title="ms desde inicio de ciclo")
        if record is not None:
            i = cycle_index()
            for stage in STAGES:
                begin = record.column(stage+"_start_ms")[i]
                duration = record.column("policy_compute_ms" if stage=="policy" else stage+"_ms")[i]
                if np.isfinite(begin) and np.isfinite(duration) and duration >= 0:
                    fig.add_bar(y=[stage], x=[duration], base=[begin], orientation="h", name=stage)
            if not fig.data:
                fig.add_annotation(text="Sin inicios y duraciones disponibles en este ciclo", showarrow=False)
        gantt.update_figure(fig)
        cycle.set_enabled(record is not None)
        previous.set_enabled(record is not None and cycle_index() > 0)
        following.set_enabled(record is not None and cycle_index() < len(record.receipt_ns)-1)

    def render(update_pipeline=True):
        data = state["data"]
        summary.clear()
        update_table.clear()
        compare_box.clear()
        with summary:
            for key, value in data["summary"].items():
                with ui.column().classes("gap-0"):
                    ui.label(key).classes("studio-muted text-caption")
                    ui.label(fmt(value)).classes("text-subtitle1")
        with update_table:
            ui.label("Frecuencias de actualización y proxy de latencia host").classes("studio-muted")
            for key, value in data["updates"].items():
                ui.label(f'{key}: {fmt(value["frequency_hz"])} Hz · {value["count"]} actualizaciones')
            for key, value in data["host_chain_proxy_ms"].items():
                ui.label(f'{key.upper()} · P50 {fmt(value["p50"])} ms · P99 {fmt(value["p99"])} ms')
        if state["compare"] is not None:
            with compare_box:
                other = state["compare_stats"]["variables"]
                rows = [{"field":k, "current":fmt(data["variables"][k]["p99"]), "other":fmt(other[k]["p99"])}
                        for k in GROUPS[category.value]]
                ui.table(columns=[{"name":k,"field":k,"label":label} for k,label in
                                  (("field","Variable"),("current","P99 actual"),("other","P99 comparación"))],
                         rows=rows,row_key="field").classes("w-full").props("dense flat")
        show_stats()
        show_plot()
        if update_pipeline:
            show_pipeline()

    async def apply():
        if state["record"] is None:
            return
        try:
            record = state["record"]
            selected = await run.io_bound(record.select, float(start.value or 0), end.value)
            data = await run.io_bound(analyze, selected, target.value or None)
            state.update(selected=selected, data=data)
            cycle.props(f"max={len(selected.receipt_ns)-1}")
            if cycle_index() != cycle.value:
                cycle.value = cycle_index()
            render()
        except Exception as exc:
            notify_error(exc)

    async def set_record(record):
        state["record"] = record
        state["inspection"].clear()
        start.value, end.value = 0, float(record.time[-1])
        cycle.value = 0
        cycle.props(f"max={len(record.receipt_ns)-1}")
        status.set_text(f"{record.source} · {record.width} campos · {len(record.receipt_ns)} muestras")
        await apply()

    async def load(source, source_label=None):
        if state["busy"]:
            return
        busy(True)
        status.set_text("Leyendo /debug/timing…")
        try:
            loop = asyncio.get_running_loop()
            def report(count):
                loop.call_soon_threadsafe(lambda: status.set_text(f"{count:,} muestras leídas"))
            record = await run.io_bound(read_bag, source, report)
            if source_label:
                record.source = source_label
            await set_record(record)
        except Exception as exc:
            status.set_text("Error de importación")
            notify_error(exc)
        finally:
            busy(False)

    async def uploaded(event):
        try:
            with tempfile.TemporaryDirectory(prefix="legged-upload-") as directory:
                modern = getattr(event, "file", None)
                filename = Path(modern.name if modern is not None else event.name).name
                if Path(filename).suffix.lower() not in (".zip", ".db3", ".mcap"):
                    raise ValueError("Formato de rosbag no admitido")
                destination = Path(directory) / filename
                if modern is not None:
                    await modern.save(destination)
                else:
                    def copy():
                        with destination.open("wb") as stream:
                            shutil.copyfileobj(event.content, stream)
                    await run.io_bound(copy)
                await load(destination, "upload:" + filename)
        except Exception as exc:
            notify_error(exc)
        finally:
            upload.reset()

    async def save():
        if state["record"] is None:
            return
        busy(True)
        try:
            await run.io_bound(lambda: profiles.save(name.value, state["record"], start=float(start.value or 0),
                                                      end=end.value, robot=robot_name, target_hz=target.value or None))
            refresh_profiles()
            saved.value = name.value
            ui.notify("Perfil guardado", type="positive")
        except Exception as exc:
            notify_error(exc)
        finally:
            busy(False)

    async def open_profile():
        if not saved.value:
            return
        busy(True)
        try:
            if saved.value not in profiles.for_robot(robot_name):
                raise ValueError("El perfil no pertenece al robot seleccionado")
            meta, record = await run.io_bound(profiles.load, saved.value)
            name.value = saved.value
            display_name.value = meta["name"]
            target.value = meta["summary"]["target_hz"]
            await set_record(record)
        except Exception as exc:
            notify_error(exc)
        finally:
            busy(False)

    async def comparison():
        try:
            if compare.value and compare.value not in profiles.for_robot(robot_name):
                raise ValueError("El perfil no pertenece al robot seleccionado")
            state["compare"] = (await run.io_bound(profiles.load, compare.value))[1] if compare.value else None
            state["compare_stats"] = await run.io_bound(analyze, state["compare"]) if state["compare"] is not None else None
            if state["data"] is not None:
                render()
        except Exception as exc:
            notify_error(exc)

    async def export():
        if state["selected"] is None:
            return
        try:
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "timing.csv"
                await run.io_bound(export_csv, state["selected"], destination)
                ui.download(destination.read_bytes(), "timing.csv")
        except Exception as exc:
            notify_error(exc)

    def rename():
        try:
            if saved.value in profiles.for_robot(robot_name):
                profiles.rename(saved.value, display_name.value, robot_name)
                refresh_profiles()
                ui.notify("Perfil actualizado")
        except Exception as exc:
            notify_error(exc)

    async def delete():
        if saved.value not in profiles.for_robot(robot_name):
            return
        key = saved.value
        with ui.dialog() as dialog, ui.card():
            ui.label(f"¿Eliminar {key}?")
            with ui.row():
                ui.button("Cancelar", on_click=lambda: dialog.submit(False))
                ui.button("Eliminar", color="negative", on_click=lambda: dialog.submit(True))
        if await dialog:
            try:
                profiles.delete(key)
                refresh_profiles()
                await comparison()
            except Exception as exc:
                notify_error(exc)

    def adopt():
        try:
            if unassigned.value:
                key = unassigned.value
                profiles.assign(key, robot_name)
                refresh_profiles()
                saved.value = key
                ui.notify("Perfil asociado", type="positive")
        except Exception as exc:
            notify_error(exc)

    async def open_path():
        await load(path.value)

    load_button.on_click(open_path)
    upload.on_upload(uploaded)
    apply_button.on_click(apply)
    category.on_value_change(lambda: render(update_pipeline=False) if state["data"] else None)
    for control in (metric, kind):
        control.on_value_change(lambda: show_plot())
    for control in (diagram_mode, cycle):
        control.on_value_change(lambda: show_pipeline())
    previous.on_click(lambda: change_cycle(-1))
    following.on_click(lambda: change_cycle(1))
    save_button.on_click(save)
    open_button.on_click(open_profile)
    compare.on_value_change(comparison)
    export_button.on_click(export)
    rename_button.on_click(rename)
    delete_button.on_click(delete)
    adopt_button.on_click(adopt)
    show_pipeline()
