"""Unified job and run browser with incremental logs and live scalar plots."""
from __future__ import annotations

import asyncio
import difflib
from datetime import datetime, timezone
import json
from urllib.parse import urlencode
from pathlib import Path

from nicegui import ui
import plotly.graph_objects as go

from legged_training.studio.jobs import JobService
from legged_training.run_management import run_name, rename_run, checkpoint_sizes
from legged_training.studio.monitoring import ScalarReader, LogReader, clean_console, training_runs, checkpoints, smooth, hardware, export_metrics_csv
from legged_training.studio.ui.dock import install_dock, dock_panel
from legged_training.studio.ui.charts import install_chart_layout, chart_card, RUN_COLORS
from legged_training.studio.ui.layout import shell, notify_error


@ui.page("/runs")
def runs(job: str = "", run: str = ""):
    actions = shell("/runs", "Ejecuciones", "Monitorización, resultados, checkpoints y comparación.", page_actions=True)
    jobs = JobService()
    records = {}
    saved = {}
    readers = {}
    log_state = {"reader": None, "key": None}
    current = {"run": None, "series": {}, "item": None, "result_signature": None}
    busy = False
    metric_panels = {}
    install_dock()
    install_chart_layout()
    ui.add_head_html("""
<style>
.studio-main.studio-page-heading{padding:8px 0 4px!important;gap:8px 16px!important;flex-wrap:wrap}
.studio-main .studio-page-title{font-size:18px}
.nicegui-content:has(.studio-dock){padding:8px!important;gap:8px!important}
.studio-heading-copy{min-width:0;flex:1 1 245px}
.studio-page-actions{flex:0 1 auto;max-width:100%;flex-wrap:wrap}
.studio-run-status{
 display:grid;grid-template-columns:minmax(210px,1fr) minmax(230px,1.3fr) minmax(190px,.85fr);
 align-items:center;gap:10px 20px;min-height:70px;width:100%;box-sizing:border-box;
 padding:10px 14px;background:#181f2a;border:1px solid #303947;border-radius:8px
}
.studio-run-status>*{min-width:0;max-width:100%}
.studio-run-title{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:0 1 auto}
.studio-run-identity .q-badge,.studio-run-identity .q-btn{flex-shrink:0}
.studio-run-progress{min-width:0;width:100%;gap:5px}
.studio-run-progress-track{width:100%;height:8px!important;flex-shrink:0;border-radius:5px;overflow:hidden}
.studio-run-percent{font-variant-numeric:tabular-nums;font-weight:600;color:#c2ceff}
.studio-run-machine{font-variant-numeric:tabular-nums;white-space:normal;overflow-wrap:anywhere;text-align:right;line-height:1.45}
.studio-run-telemetry{align-items:flex-end;justify-content:center}
@media(max-width:1200px){
 .studio-run-status{grid-template-columns:minmax(190px,1fr) minmax(230px,1.3fr)}
 .studio-run-telemetry{grid-column:1/-1;flex-direction:row;align-items:center;justify-content:space-between}
 .studio-run-machine{text-align:left}
}
@media(max-width:700px){
 .studio-run-status{grid-template-columns:minmax(0,1fr)}
 .studio-run-telemetry{grid-column:auto;flex-wrap:wrap}
 .studio-page-actions{justify-content:flex-start!important}
}
</style>
""")
    with actions:
        ui.button("Añadir panel de métricas", icon="add_chart", on_click=lambda: add_metrics()).props("outline dense")
        ui.button("Exportar CSV completo", icon="download", on_click=lambda: export_csv()).props("outline dense")
        ui.button("Comparar YAML", icon="compare_arrows", on_click=lambda: config_diff()).props("flat dense")
        ui.button("Restablecer distribución", icon="dashboard_customize", on_click=lambda: ui.run_javascript("window.leggedDock.reset()")).props("flat dense").tooltip("Arrastra las cabeceras para mover paneles y los separadores para redimensionarlos")

    # Fixed identity/status strip; progress has its own readable track.
    with ui.element("div").classes("studio-run-status"):
        with ui.column().classes("studio-run-identity gap-1"):
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                title = ui.label("Selecciona una ejecución").classes("studio-run-title text-weight-medium text-body2")
                rename_button = ui.button(icon="edit", on_click=lambda: rename_dialog()).props("flat dense round size=sm")
                rename_button.classes("studio-run-rename").tooltip("Renombrar ejecución")
                rename_button.set_visibility(False)
                status_badge = ui.badge("Sin selección", color="grey-8").props("rounded").classes("text-caption")
            summary = ui.label("").classes("studio-muted text-caption")
        with ui.column().classes("studio-run-progress"):
            with ui.row().classes("w-full items-center justify-between no-wrap gap-2"):
                progress_label = ui.label("Sin datos de progreso").classes("studio-muted text-caption studio-run-iterations")
                percentage = ui.label("").classes("studio-run-percent text-caption")
            progress = ui.linear_progress(value=0, show_value=False).props("rounded size=8px").classes("studio-run-progress-track")
            progress.set_visibility(False)
        with ui.column().classes("studio-run-telemetry gap-1"):
            machine = ui.label("").classes("studio-muted text-caption studio-run-machine")
            with ui.row().classes("items-center gap-2"):
                timing = ui.label("").classes("studio-muted text-caption")
                with ui.dialog() as confirmation, ui.card():
                    ui.label("¿Solicitar el cierre de Isaac y su grupo de procesos? Los checkpoints ya guardados se conservan.")
                    def stop():
                        try:
                            item = current["item"]
                            if item:
                                jobs.stop(item["id"])
                            confirmation.close()
                        except Exception as exc:
                            notify_error(exc)
                    ui.button("Cancelar", on_click=confirmation.close).props("flat")
                    ui.button("Detener", color="negative", on_click=stop)
                stop_button = ui.button("Detener", icon="stop", color="negative", on_click=confirmation.open).props("outline dense size=sm")
                stop_button.set_visibility(False)

    with ui.element("div").classes("studio-dock") as grid:
        ui.element("div").classes("studio-dock-layer")
        with dock_panel("history", "Historial"), ui.card().classes("studio-panel w-full"):
            query = ui.input("Buscar").props("outlined dense clearable").classes("w-full")
            chooser = ui.select({}, label="Ejecución").props("outlined dense").classes("w-full")
            comparisons = ui.select([], multiple=True, label="Comparar runs").props("outlined dense use-chips").classes("w-full")
            ui.button("Actualizar historial", icon="refresh", on_click=lambda: refresh_history()).props("flat")
        with dock_panel("console", "Consola de Isaac Lab"), ui.card().classes("studio-panel studio-dock-console-card w-full"):
            with ui.row().classes("w-full items-center"):
                follow = ui.switch("Seguir salida", value=True)
                pause = ui.switch("Pausar visor", value=False)
                search = ui.input("Buscar en ventana").props("outlined dense clearable")
                severity = ui.select(["Todos", "Error", "Warning", "Info"], value="Todos", label="Filtrar").props("outlined dense")
                wrap = ui.switch("Ajustar líneas")
                def earlier():
                    reader = log_state["reader"]
                    if reader:
                        reader.reset(reader.window * 2)
                        follow.value = False
                ui.button("Cargar anteriores", on_click=earlier).props("flat")
                def download():
                    reader = log_state["reader"]
                    if reader and reader.path.is_file():
                        ui.download(str(reader.path))
                ui.button("Descargar log", icon="download", on_click=download).props("flat")
            console = ui.element("div").classes("studio-dock-console")
            with console:
                log_text = ui.label("").style("white-space:pre;font:12px monospace;display:block")
            wrap.on_value_change(lambda _: log_text.style("white-space:pre-wrap;overflow-wrap:anywhere" if wrap.value else "white-space:pre;overflow-wrap:normal"))
            def bottom():
                ui.run_javascript(f'const e=document.getElementById("c{console.id}"); if(e) e.scrollTop=e.scrollHeight;')
            ui.button("Ir al final", icon="vertical_align_bottom", on_click=lambda: (setattr(follow, "value", True), bottom())).props("flat")
            def expand_console():
                with ui.dialog().props("maximized") as dialog, ui.card().classes("w-full h-full"):
                    ui.button("Cerrar", on_click=dialog.close)
                    expanded = ui.label(log_text.text).classes("w-full").style("white-space:pre;font:12px monospace;overflow:auto;height:85vh")
                    timer = ui.timer(1, lambda: setattr(expanded, "text", log_text.text))
                    dialog.on("hide", lambda: timer.deactivate())
                dialog.open()
            ui.button("Ampliar consola", icon="open_in_full", on_click=expand_console).props("flat")
        with dock_panel("results", "Resultados y checkpoints"), ui.card().classes("studio-panel w-full"):
            result_box = ui.column().classes("w-full")
            cp = ui.select(["latest"], value="latest", label="Checkpoint").props("outlined dense").classes("w-full")
            checkpoint_info = ui.label("").classes("studio-muted text-caption")
            manage_cp = ui.button("Gestionar checkpoints", icon="delete_outline", on_click=lambda: checkpoint_dialog()).props("outline dense").classes("w-full")
            manage_cp.set_enabled(False)
            iterations = ui.number("Iteraciones adicionales", value=100, min=1, max=1000000, format="%.0f").props("outlined dense")
            def action(kind):
                try:
                    path=current["run"]
                    if not path:
                        raise ValueError("No hay snapshot asociado")
                    available=checkpoints(path)
                    if not available:
                        raise ValueError("No hay checkpoint PPO disponible")
                    if kind=="resume" and cp.value not in ("latest",available[0]):
                        raise ValueError("Reanudar requiere el último checkpoint para no sobrescribir el historial. Usa fine-tuning para partir de uno anterior.")
                    identity=jobs.start(kind,run_path=path,name=f"{run_name(path)} · {kind}",checkpoint=cp.value or "latest",iterations=int(iterations.value or 100))
                    refresh_history()
                    key=next((k for k,v in records.items() if v["id"]==identity), "run:"+path.name)
                    if key in chooser.options:chooser.value=key
                except Exception as exc:notify_error(exc)

            def open_sim(operation, source):
                path=current["run"]
                if not path:
                    ui.notify("Selecciona una ejecución",type="warning");return
                ui.navigate.to("/simulation?"+urlencode({"run":path.name,"checkpoint":cp.value or "latest","operation":operation,"source":source}))

            with ui.row().classes("w-full"):
                ui.button("Simular checkpoint",icon="play_arrow",on_click=lambda:open_sim("play","policy")).props("outline")
                ui.button("Simular nominal",on_click=lambda:open_sim("play","snapshot")).props("outline")
                ui.button("Evaluar checkpoint",on_click=lambda:open_sim("evaluate","policy")).props("outline")
                ui.button("Evaluar nominal",on_click=lambda:open_sim("evaluate","snapshot")).props("outline")
                with ui.dialog() as resume_confirm, ui.card():
                    ui.label("¿Continuar el entrenamiento original desde el último checkpoint?")
                    ui.button("Cancelar", on_click=resume_confirm.close).props("flat")
                    ui.button("Reanudar", on_click=lambda: (resume_confirm.close(), action("resume")))
                ui.button("Reanudar PPO", on_click=resume_confirm.open).props("outline")
                ui.button("Exportar ONNX", on_click=lambda: action("export")).props("outline")
                ui.button("Crear experimento desde run",icon="science",on_click=lambda:import_dialog(False)).props("outline")
                ui.button("Fine-tuning desde checkpoint",icon="fork_right",on_click=lambda:import_dialog(True)).props("outline")
                ui.button("Eliminar ejecución",icon="delete_forever",color="negative",on_click=lambda:delete_run_dialog()).props("flat")

    def import_dialog(finetune):
        path=current["run"]
        if not path:
            return
        selected=cp.value or "latest"
        if finetune and not checkpoints(path):
            ui.notify("No hay checkpoint PPO disponible",type="warning");return
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:520px"):
            ui.label("Crear experimento desde snapshot").classes("text-h6")
            ui.label("Copia los parámetros efectivos. No modifica el run ni los recursos compartidos.").classes("studio-muted text-caption")
            name=ui.input("Nombre del experimento",value="").props("outlined dense").classes("w-full")
            def create():
                try:
                    from legged_training.studio.config_store import ConfigStore
                    from legged_training.studio.drafts import ExperimentDraft
                    draft=ExperimentDraft.from_snapshot(ConfigStore(),path)
                    target_name=str(name.value or "").strip()
                    if not target_name:raise ValueError("Introduce el nombre del nuevo experimento")
                    target=draft.save(target_name)
                    dialog.close()
                    params={"experiment":target}
                    if finetune:params.update(from_run=path.name,checkpoint=selected)
                    ui.navigate.to("/experiments?"+urlencode(params))
                except Exception as exc:notify_error(exc)
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Crear y editar",on_click=create)
        dialog.open()

    def delete_run_dialog():
        path=current["run"]
        if not path:return
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:520px"):
            ui.label(f"Eliminar definitivamente {run_name(path)}").classes("text-h6")
            ui.label("Se eliminarán los checkpoints, métricas, snapshots, logs asociados, evaluaciones y exportaciones de este run. Los experimentos y recursos compartidos se conservan.").classes("text-negative")
            confirm=ui.checkbox("Entiendo que esta operación no se puede deshacer")
            def remove():
                try:
                    jobs.delete_run(path)
                    dialog.close()
                    current.update(run=None,result_signature=None)
                    refresh_history()
                    ui.notify("Ejecución eliminada",type="positive")
                except Exception as exc:notify_error(exc)
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            button=ui.button("Eliminar definitivamente",color="negative",on_click=remove)
            button.set_enabled(False)
            confirm.on_value_change(lambda e:button.set_enabled(bool(e.value)))
        dialog.open()

    def rename_dialog():
        run = current["run"]
        if not run:
            return
        with ui.dialog() as dialog, ui.card().classes("w-96"):
            ui.label("Renombrar ejecución").classes("text-weight-medium")
            ui.label("El identificador interno y los archivos no cambian.").classes("studio-muted text-caption")
            field = ui.input("Nombre", value=run_name(run)).props("outlined dense maxlength=100").classes("w-full")
            def save():
                try:
                    name = rename_run(run, field.value, jobs.root)
                    if current["run"] == run:
                        title.text = name
                    dialog.close()
                    refresh_history()
                    ui.notify("Nombre actualizado", type="positive")
                except Exception as exc:
                    notify_error(exc)
            with ui.row().classes("w-full justify-end"):
                ui.button("Cancelar", on_click=dialog.close).props("flat")
                ui.button("Guardar nombre", on_click=save)
            field.on("keydown.enter", save)
        dialog.open()

    def update_checkpoints(run):
        sizes = checkpoint_sizes(run) if run else {}
        options = ["latest", *sizes]
        if list(cp.options) != options:
            cp.set_options(options, value=cp.value if cp.value in options else "latest")
        checkpoint_info.text = f"{len(sizes)} checkpoints · {sum(sizes.values()) / 1e6:.1f} MB"
        manage_cp.set_enabled(bool(sizes))
        return sizes

    def checkpoint_dialog():
        run = current["run"]
        if not run:
            return
        try:
            sizes = checkpoint_sizes(run)
            if not sizes:
                raise ValueError("No hay checkpoints disponibles")
            latest = next(iter(sizes))
            with ui.dialog() as dialog, ui.card().classes("w-full").style("max-width:660px"):
                ui.label("Gestionar checkpoints").classes("text-h6")
                ui.label(run_name(run)).classes("text-weight-medium")
                ui.label("Selecciona solo los archivos que quieras eliminar. No se borran métricas, YAML, evaluaciones ni exportaciones ONNX.").classes("studio-muted text-caption")
                ui.label(f"{len(sizes)} archivos · {sum(sizes.values())/1e6:.1f} MB").classes("text-caption")
                options = {name: f"{name} · {size/1e6:.2f} MB" + (" · último" if name==latest else "") for name,size in sizes.items()}
                selected = ui.select(options, multiple=True, value=[], label="Checkpoints a eliminar").props("outlined dense use-chips use-input").classes("w-full")
                selection_info = ui.label("0 archivos · 0 MB").classes("studio-muted text-caption")
                def refresh_selection(_=None):
                    keys = selected.value or []
                    selection_info.text = f"{len(keys)} archivos · {sum(sizes[k] for k in keys)/1e6:.2f} MB a liberar"
                    if latest in keys:
                        selection_info.text += " · incluye el último checkpoint"
                    confirm.set_enabled(bool(keys))
                with ui.row().classes("w-full gap-1"):
                    ui.button("Seleccionar antiguos", on_click=lambda: setattr(selected, "value", [k for k in sizes if k != latest])).props("outline dense")
                    ui.button("Limpiar selección", on_click=lambda: setattr(selected, "value", [])).props("flat dense")
                def request_delete():
                    chosen = list(selected.value or [])
                    if not chosen:
                        return
                    with ui.dialog() as confirm_dialog, ui.card().classes("w-full").style("max-width:520px"):
                        ui.label(f"¿Eliminar definitivamente {len(chosen)} checkpoints?").classes("text-weight-medium")
                        ui.label(f"Se liberarán {sum(sizes[k] for k in chosen)/1e6:.2f} MB.")
                        ui.label(", ".join(chosen)).classes("text-caption").style("overflow-wrap:anywhere;max-height:130px;overflow:auto")
                        if latest in chosen:
                            ui.label("Estás eliminando el checkpoint más reciente.").classes("text-warning")
                        if len(chosen)==len(sizes):
                            ui.label("El run quedará sin pesos PPO; no podrás reanudarlo ni reproducir su política.").classes("text-negative")
                        def delete():
                            try:
                                freed = jobs.delete_checkpoints(run, chosen)
                                confirm_dialog.close()
                                dialog.close()
                                if current["run"] == run:
                                    update_checkpoints(run)
                                ui.notify(f"Eliminados {len(chosen)} checkpoints · {freed/1e6:.2f} MB", type="positive")
                            except Exception as exc:
                                notify_error(exc)
                        with ui.row().classes("w-full justify-end"):
                            ui.button("Cancelar", on_click=confirm_dialog.close).props("flat")
                            ui.button("Eliminar definitivamente", color="negative", on_click=delete)
                    confirm_dialog.open()
                with ui.row().classes("w-full justify-end"):
                    ui.button("Cerrar", on_click=dialog.close).props("flat")
                    confirm = ui.button("Eliminar seleccionados", icon="delete", color="negative", on_click=request_delete)
                    confirm.set_enabled(False)
                selected.on_value_change(refresh_selection)
            dialog.open()
        except Exception as exc:
            notify_error(exc)

    def create_metrics(key, *, primary=False):
        with grid:
            with dock_panel(key, "Métricas de entrenamiento" if primary else "Métricas adicionales",
                            remove=None if primary else lambda: remove_metrics(key)) as panel:
                with ui.card().classes("studio-panel studio-dock-metrics-card w-full"):
                    tags = ui.select([], multiple=True, label="Métricas").props("outlined dense use-chips use-input").classes("w-full")
                    with ui.row().classes("w-full items-center"):
                        axis = ui.select({"iteration":"Iteraciones", "time":"Tiempo (min)", "transitions":"Transiciones"},
                                         value="iteration", label="Eje X").props("outlined dense")
                        logarithmic = ui.switch("Escala log")
                    ui.label("Suavizado exponencial").classes("studio-muted text-caption")
                    smoothing = ui.slider(min=0, max=0.95, step=0.05, value=0.6).props("label")
                    notice = ui.label("Esperando eventos TensorBoard...").classes("studio-muted")
                    legend = ui.row().classes("studio-chart-key")
                    charts = ui.element("div").classes("studio-chart-grid")
        metric_panels[key] = dict(panel=panel, tags=tags, axis=axis, logarithmic=logarithmic,
                                  smoothing=smoothing, notice=notice, chart_box=charts, figures={}, cards={}, legend=legend,
                                  primary=primary, desired=None, updating=False)
        for widget in (tags, axis, logarithmic, smoothing):
            widget.on_value_change(lambda _, k=key, is_tags=widget is tags: panel_changed(k, is_tags))
        update_panel(metric_panels[key], current.get("available", []), [])
        return panel

    def panel_changed(key, is_tags):
        panel = metric_panels.get(key)
        if not panel or panel["updating"]:
            return
        if is_tags:
            panel["desired"] = list(panel["tags"].value or [])
        draw_panel(panel)
        data = {"tags": panel["desired"], "axis": panel["axis"].value,
                "log": panel["logarithmic"].value, "smoothing": panel["smoothing"].value}
        ui.run_javascript("window.leggedDock.settings(" + json.dumps(key) + "," + json.dumps(data) + ")")

    def save_extras():
        extra = [k for k in metric_panels if k != "metrics"]
        ui.run_javascript("window.leggedDock.extras(" + json.dumps(extra) + ")")

    def add_metrics():
        if len(metric_panels) >= 9:
            ui.notify("Máximo de 8 paneles adicionales", type="warning")
            return
        index = 1
        while f"metrics-{index}" in metric_panels:
            index += 1
        create_metrics(f"metrics-{index}")
        save_extras()

    def remove_metrics(key):
        panel = metric_panels.pop(key, None)
        if panel:
            panel["panel"].delete()
            ui.run_javascript("window.leggedDock.forget(" + json.dumps(key) + ")")
            save_extras()

    async def restore_dock():
        try:
            data = await ui.run_javascript("return window.leggedDock.init()")
            for key in (data or {}).get("extras", [])[:8]:
                if isinstance(key, str) and key.startswith("metrics-") and key[8:].isdigit() and key not in metric_panels:
                    create_metrics(key)
            for key, config in (data or {}).get("settings", {}).items():
                if key not in metric_panels or not isinstance(config, dict):
                    continue
                panel = metric_panels[key]
                panel["updating"] = True
                try:
                    if isinstance(config.get("tags"), list):
                        panel["desired"] = [tag for tag in config["tags"] if isinstance(tag, str)]
                    if config.get("axis") in ("iteration", "time", "transitions"):
                        panel["axis"].value = config["axis"]
                    panel["logarithmic"].value = bool(config.get("log", False))
                    panel["smoothing"].value = max(0., min(.95, float(config.get("smoothing", .6))))
                finally:
                    panel["updating"] = False
                update_panel(panel, current.get("available", []), [])
        except Exception:
            pass

    async def export_csv():
        try:
            selected_run = run_for(records.get(chooser.value))
            targets = {selected_run.name: selected_run} if selected_run else {}
            targets.update({name: saved[name] for name in comparisons.value or [] if name in saved})
            if not targets:
                ui.notify("Selecciona una ejecución", type="warning")
                return
            payload = await asyncio.to_thread(export_metrics_csv, targets)
            ui.download(payload, "metrics_all.csv")
        except Exception as exc:
            notify_error(exc)

    def config_diff():
        names = list(current["series"])
        if len(names) < 2:
            ui.notify("Selecciona al menos dos runs", type="warning")
            return
        first, second = (saved.get(name) for name in names[:2])
        if not first or not second:
            return
        blocks = []
        for filename in ("experiment.yaml","robot.yaml","runtime.yaml","scenario.yaml","agent.yaml"):
            pa, pb = first / "configs" / filename, second / "configs" / filename
            if pa.is_file() and pb.is_file():
                blocks.extend(difflib.unified_diff(pa.read_text().splitlines(), pb.read_text().splitlines(),
                                                fromfile=first.name+"/"+filename, tofile=second.name+"/"+filename, lineterm=""))
        with ui.dialog() as dialog, ui.card().classes("w-full").style("max-width:1000px"):
            ui.label("Diferencias de los dos primeros runs seleccionados")
            ui.code("\n".join(blocks) or "Sin diferencias", language="diff").classes("w-full").style("max-height:70vh;overflow:auto")
            ui.button("Cerrar", on_click=dialog.close)
        dialog.open()

    def refresh_history():
        nonlocal saved, records
        saved = training_runs(jobs)
        old_item=records.get(chooser.value)
        records = {}
        job_keys={}
        active={"running","starting","stopping","closing"}
        for rec in jobs.list_all(limit=500):
            try:
                if rec["kind"] not in {"train","finetune","resume","export"}:
                    continue
                item=jobs.status(rec["id"])
                marker=Path(item["folder"])/"run.json"
                if marker.is_file() and not item.get("run"):
                    continue
                path=Path(item["run"]) if item.get("run") else None
                if path is None:
                    argv=json.loads(item["argv"])
                    if "--run" in argv:
                        path=Path(argv[argv.index("--run")+1]).resolve()
                        if path.name not in saved or saved[path.name]!=path:
                            continue
                        item["run"]=str(path)
                key="run:"+path.name if path and path.name in saved else "job:"+item["id"]
                job_keys[item["id"]]=key
                previous=records.get(key)
                # A live operation takes priority; otherwise show latest
                # training state rather than replacing it with an export result.
                if previous is None or (previous["status"] not in active and
                    (item["status"] in active or (previous["kind"]=="export" and item["kind"]!="export"))):
                    records[key]=item
            except (OSError, ValueError, KeyError, IndexError):
                continue
        aliases={name:run_name(path) for name,path in saved.items()}
        labels={name:alias if list(aliases.values()).count(alias)==1 else f"{alias} · {name}"
                for name,alias in aliases.items()}
        options={}
        for key,item in sorted(records.items(), key=lambda pair:pair[1]["status"] not in active):
            if key.startswith("run:") and key[4:] in labels:
                options[key]=labels[key[4:]]
            else:
                options[key]=f"{item['name']} · {item['kind']} · {item['id'][:6]}"
        options.update({f"run:{name}":labels[name] for name in saved if f"run:{name}" not in options})
        needle=str(query.value or "").lower()
        previous=chooser.value
        if old_item and previous not in options:
            previous=job_keys.get(old_item["id"],previous)
        options={k:v for k,v in options.items() if needle in v.lower() or k==previous}
        preferred=job_keys.get(job) or ("run:"+run if run else None)
        default=preferred if preferred in options else next(iter(options),None)
        value=previous if previous in options else default
        if chooser.options!=options or chooser.value!=value:
            chooser.set_options(options,value=value)
        selected=[name for name in comparisons.value or [] if name in saved]
        if comparisons.options!=labels:
            comparisons.set_options(labels,value=selected)

    def run_for(item):
        if item and item.get("run"):
            return Path(item["run"])
        if item:
            # Existing-run jobs have explicit --run even before the marker exists.
            argv = json.loads(item["argv"])
            if "--run" in argv:
                path = Path(argv[argv.index("--run")+1]).resolve()
                if path in saved.values():
                    return path
        if chooser.value and chooser.value.startswith("run:"):
            return saved.get(chooser.value[4:])
        return None

    def render_results(run):
        result_box.clear()
        with result_box:
            if not run:
                ui.label("Todavía no hay snapshot.").classes("studio-muted")
                return
            try:
                meta = json.loads((run / "experiment.json").read_text())
                ui.label(f"{meta['robot']['name']} · {meta['controller']['mode']} · {meta['scenario']['name']}")
                ui.label("Experimento de origen: "+str(meta.get("experiment",{}).get("name","Desconocido"))).classes("studio-muted text-caption")
                with ui.expansion("Configuración efectiva").classes("w-full"):
                    ui.code(json.dumps(meta, indent=2), language="json").classes("w-full")
                import json as _json
                evaluations = {}
                for name in ("evaluation_nominal.json", "evaluation_policy.json"):
                    path = run / name
                    if path.is_file():
                        with ui.expansion(name).classes("w-full"):
                            ui.code(path.read_text(), language="json").classes("w-full")
                        if name.startswith("evaluation"):
                            evaluations[name] = _json.loads(path.read_text()).get("metrics", {})
                if evaluations:
                    fig = go.Figure()
                    for name, metrics in evaluations.items():
                        fig.add_bar(name=name, x=list(metrics), y=list(metrics.values()))
                    fig.update_layout(template="plotly_dark", barmode="group", height=350)
                    ui.plotly(fig).classes("w-full")
                    ui.label("Las métricas tienen unidades diferentes; compara cada métrica entre políticas.").classes("studio-muted text-caption")
                with ui.expansion("Historial de evaluaciones").classes("w-full"):
                    for path in sorted((run / "evaluations").glob("*.json"), reverse=True):
                        with ui.expansion(path.stem).classes("w-full"):
                            ui.code(path.read_text(), language="json").classes("w-full")
            except (OSError, ValueError, KeyError) as exc:
                ui.label(str(exc))

    def read_all(runs):
        output = {}
        warnings = []
        for name, path in runs.items():
            if path not in readers:
                readers[path] = ScalarReader(path)
            reader = readers[path]
            output[name] = reader.read()
            warnings.extend(reader.errors)
        for path in list(readers):
            if path not in runs.values():
                readers.pop(path)
        return output, warnings

    def update_panel(panel, available, warnings):
        tags = panel["tags"]
        desired = panel["desired"]
        if desired is None and available:
            preferred = [tag for tag in ("Train/mean_reward","Train/mean_episode_length","Loss/value_function","Loss/surrogate") if tag in available]
            desired = (preferred or available[:4]) if panel["primary"] else []
            panel["desired"] = desired
        selected = [tag for tag in desired or [] if tag in available]
        if list(tags.options) != available or list(tags.value or []) != selected:
            panel["updating"] = True
            try:
                tags.set_options(available, value=selected)
            finally:
                panel["updating"] = False
        panel["notice"].text = (" · ".join(warnings) if warnings else
            (f"{len(available)} métricas disponibles" if available else "Esperando eventos TensorBoard..."))
        draw_panel(panel)

    def draw_panel(panel):
        tags, axis, smoothing = panel["tags"], panel["axis"], panel["smoothing"]
        logarithmic, chart_box, figures = panel["logarithmic"], panel["chart_box"], panel["figures"]
        selected = list(tags.value or [])
        signature = (tuple(selected), axis.value, smoothing.value, logarithmic.value,
                     tuple((name, run_name(saved[name]) if name in saved else name, tag, len(points), points[-1] if points else None)
                           for name, series in current["series"].items() for tag in selected
                           for points in (series.get(tag, []),)))
        if panel.get("signature") == signature:
            return
        cards = panel["cards"]
        # Keep existing Plotly elements (and their zoom) when adding/removing a metric.
        for tag in list(figures):
            if tag not in selected:
                cards.pop(tag).delete()
                figures.pop(tag)
        with chart_box:
            for tag in selected:
                if tag not in figures:
                    cards[tag], figures[tag] = chart_card(tag, go.Figure())
        run_names = list(current["series"])
        display_names = {name: run_name(saved[name]) if name in saved else name for name in run_names}
        legend_signature = (tuple(display_names.items()), bool(smoothing.value))
        if panel.get("legend_signature") != legend_signature:
            panel["legend"].clear()
            with panel["legend"]:
                if len(run_names) > 1:
                    for index, name in enumerate(run_names):
                        with ui.row().classes("studio-chart-key-item items-center no-wrap"):
                            ui.element("span").classes("studio-chart-key-dot").style(f"background:{RUN_COLORS[index % len(RUN_COLORS)]}")
                            display = display_names[name]
                            ui.label(f"R{index+1}: {display[:24]}{'…' if len(display)>24 else ''}").classes("text-caption")
                            ui.tooltip(f"{display} · {name}")
                if run_names and smoothing.value:
                    ui.label("Trazo tenue: original · sólido: suavizado").classes("studio-muted text-caption")
            panel["legend_signature"] = legend_signature
        for tag in selected:
            fig = go.Figure()
            for index, (name, series) in enumerate(current["series"].items()):
                points = series.get(tag, [])
                if not points:
                    continue
                origin = min(p[1] for p in points)
                if axis.value == "transitions":
                    import yaml
                    path = saved.get(name)
                    try:
                        meta = json.loads((path / "experiment.json").read_text())
                        agent_cfg = yaml.safe_load((path / "configs" / "agent.yaml").read_text())
                        stride = int(meta["simulation"]["num_envs"]) * int(agent_cfg["num_steps_per_env"])
                    except (OSError, KeyError, TypeError, ValueError):
                        continue
                    if tag.endswith("/time"):
                        continue
                    x = [(p[0]+1)*stride for p in points]
                else:
                    x = [p[0] if axis.value=="iteration" else (p[1]-origin)/60 for p in points]
                y = [p[2] for p in points]
                color = RUN_COLORS[index % len(RUN_COLORS)]
                label = f"R{index+1}" if len(run_names) > 1 else "Original"
                hover = "%{meta}<br>x: %{x}<br>Valor: %{y:.5g}<extra>%{fullData.name}</extra>"
                fig.add_scatter(x=x, y=y, mode="lines", name=label, meta=display_names[name],
                                opacity=0.28 if smoothing.value else 1,
                                line=dict(color=color, width=1.2 if smoothing.value else 1.8),
                                hovertemplate=hover)
                if smoothing.value:
                    fig.add_scatter(x=x, y=smooth(y, float(smoothing.value)), mode="lines",
                                    name=(f"R{index+1} · suavizado" if len(run_names)>1 else "Suavizado"),
                                    meta=display_names[name], line=dict(color=color,width=2), hovertemplate=hover)
            fig.update_layout(template="plotly_dark", autosize=True, showlegend=False,
                              uirevision=tag+axis.value, font=dict(size=11),
                              paper_bgcolor="#181f2a", plot_bgcolor="#181f2a",
                              margin=dict(l=44,r=9,t=10,b=30),
                              xaxis=dict(automargin=True, nticks=6, title=None),
                              yaxis=dict(automargin=True, nticks=5,
                                         type="log" if logarithmic.value else "linear"),
                              hoverlabel=dict(font_size=11))
            figures[tag].update_figure(fig)
        panel["signature"] = signature

    async def tick():
        nonlocal busy
        if busy:
            return
        busy = True
        try:
            refresh_history()
            item = records.get(chooser.value)
            run = run_for(item)
            current["item"] = item
            title.text = run_name(run) if run else (item["name"] if item else "Selecciona una ejecución")
            rename_button.set_visibility(bool(run))
            state = item["status"] if item else ("historical" if run else "none")
            badges = {"running":("En ejecución","primary"), "starting":("Iniciando","info"),
                      "closing":("Cerrando","orange-8"), "stopping":("Deteniendo","orange-8"),
                      "completed":("Completado","positive"), "failed":("Error","negative"),
                      "cancelled":("Detenido","grey-7"), "interrupted":("Interrumpido","negative"),
                      "historical":("Histórico","grey-7"), "none":("Sin selección","grey-8")}
            label,color = badges.get(state,(state,"grey-7"))
            status_badge.text = label
            status_badge.props(f"color={color}")
            summary.text = item["kind"] if item else ""
            stop_button.set_visibility(bool(item and item["status"] in {"running","starting","closing"}))
            signature = (str(run), tuple((p.name,p.stat().st_mtime_ns) for p in
                         sorted(run.glob("*.json")))) if run else None
            if signature != current["result_signature"]:
                current["run"] = run
                current["result_signature"] = signature
                render_results(run)
            update_checkpoints(run)
            if item and item["id"] != log_state["key"]:
                log_state.update(reader=LogReader(Path(item["logfile"])), key=item["id"])
                log_text.text = ""
            elif not item:
                log_state.update(reader=None, key=None)
                log_text.text = "Sin consola gestionada para este run."
            reader = log_state["reader"]
            if reader and not pause.value:
                at_bottom = await ui.run_javascript(f'const e=document.getElementById("c{console.id}"); return !e || e.scrollHeight-e.scrollTop-e.clientHeight<25;')
                text = clean_console(reader.read())
                if search.value:
                    text = "\n".join(line for line in text.splitlines() if str(search.value).lower() in line.lower())
                if severity.value != "Todos":
                    terms = {"Error": ("error", "exception", "traceback", "fatal"), "Warning": ("warn",), "Info": ("info",)}[severity.value]
                    text = "\n".join(line for line in text.splitlines() if any(term in line.lower() for term in terms))
                if text != log_text.text:
                    log_text.text = text
                    if follow.value and at_bottom:
                        bottom()
                    elif not at_bottom:
                        follow.value = False
            targets = {run.name: run} if run else {}
            targets.update({name:saved[name] for name in comparisons.value or [] if name in saved})
            series, warnings = await asyncio.to_thread(read_all, targets)
            current["series"] = series
            available = sorted({tag for metrics in series.values() for tag in metrics})
            available = [tag for tag in available if not tag.endswith("/time")]
            current["targets"] = targets
            current["available"] = available
            for panel in list(metric_panels.values()):
                update_panel(panel, available, warnings)
            training = item.get("training", {}) if item else {}
            primary = series.get(run.name, {}) if run else {}
            latest = max((points[-1][0] for tag, points in primary.items() if points and not tag.endswith("/time")), default=None)
            total = training.get("iterations")
            start = training.get("start_iteration", 0)
            progress.set_visibility(bool(total and latest is not None))
            progress_label.text = "Sin datos de progreso"
            percentage.text = ""
            timing.text = ""
            reward = primary.get("Train/mean_reward", [])
            if reward:
                summary.text = " · ".join(filter(None, (summary.text, f"Reward {reward[-1][2]:.4f}")))
            if total and latest is not None:
                done = max(0, min(total, latest-start+1))
                progress.value = done / total
                progress_label.text = f"{done:,} / {total:,} iteraciones"
                percentage.text = f"{100*done/total:.1f}%"
                if item and done > 0 and item["status"] in {"running", "starting", "stopping", "closing"}:
                    elapsed = max(0, (datetime.now(timezone.utc)-datetime.fromisoformat(item["created"])).total_seconds())
                    remaining = elapsed * (total-done) / done
                    timing.text = f"{elapsed/60:.1f} min · ETA {remaining/60:.1f} min"
            machine.text = " · ".join(f"{key}: {value}" for key,value in (await asyncio.to_thread(hardware)).items())
        except Exception as exc:
            for panel in metric_panels.values():
                panel["notice"].text = str(exc)
        finally:
            busy = False

    query.on_value_change(lambda _: refresh_history())
    create_metrics("metrics", primary=True)
    ui.timer(0.2, restore_dock, once=True)
    refresh_history()
    ui.timer(3.0, tick)
    ui.timer(0.1, tick, once=True)
