"""Unified job and run browser with incremental logs and live scalar plots."""
from __future__ import annotations

import asyncio
import difflib
import math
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
    checkpoint_state = {"run": None, "sizes": {}, "selected": set(), "boxes": {}}
    batch_state = {"item": None}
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
.studio-run-chooser{min-width:0;flex:1 1 0}
.studio-run-chooser .q-field__native{font-size:13px;overflow:hidden;white-space:nowrap}
.studio-checkpoint-row{border-bottom:1px solid #303947;min-height:35px;flex-shrink:0}
.studio-checkpoint-name{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
.studio-checkpoints-card{gap:8px!important;flex-wrap:nowrap!important}
.studio-checkpoints-card>*{flex-shrink:0;max-width:100%}
.studio-checkpoint-list{max-height:55%;min-height:80px;overflow:auto;flex-shrink:1!important;flex-wrap:nowrap!important}
.studio-checkpoint-size{font-size:11px;white-space:nowrap}
.studio-metrics-toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:5px 10px;width:100%;min-width:0;flex-shrink:0}
.studio-metrics-select{flex:0 1 175px;min-width:125px;max-width:100%}
.studio-metrics-toolbar .q-field--dense .q-field__control{height:34px;min-height:34px}
.studio-metrics-toolbar .q-field__native,.studio-metrics-toolbar .q-field__input{font-size:12px}
.studio-metrics-tools{display:flex;align-items:center;justify-content:flex-end;flex:1 1 auto;flex-wrap:wrap;gap:5px 10px;min-width:0}
.studio-metrics-axis{width:125px;max-width:100%}
.studio-metrics-smoothing{gap:2px!important;flex-wrap:nowrap!important}
.studio-metrics-smoothing .q-btn{min-height:27px;min-width:25px;padding:2px}
.studio-metrics-smoothing .q-field{width:64px;min-width:0}
.studio-metrics-smoothing input{text-align:center;font-variant-numeric:tabular-nums}
.studio-metrics-smoothing input::-webkit-inner-spin-button,.studio-metrics-smoothing input::-webkit-outer-spin-button{-webkit-appearance:none;margin:0}
.studio-metrics-smoothing input[type=number]{appearance:textfield;-moz-appearance:textfield}
.studio-metric-active{background:#39466e!important;color:#c5d0ff!important}
.studio-metrics-note{font-size:11px;line-height:1.35;overflow-wrap:anywhere}
.studio-dock-metrics-card{gap:6px!important}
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
        ui.button("Comparar runs",icon="compare",on_click=lambda:comparison_dialog.open()).props("outline dense")
        with ui.dialog() as comparison_dialog,ui.card().classes("w-full").style("max-width:600px"):
            ui.label("Comparar métricas entre ejecuciones").classes("text-h6")
            comparisons=ui.select({},multiple=True,label="Comparar runs",with_input=True).props("outlined dense use-chips").classes("w-full")
            ui.button("Cerrar",on_click=comparison_dialog.close).props("flat")
        ui.button("Comparar YAML", icon="compare_arrows", on_click=lambda: config_diff()).props("flat dense")
        ui.button("Restablecer distribución", icon="dashboard_customize", on_click=lambda: ui.run_javascript("window.leggedDock.reset()")).props("flat dense").tooltip("Arrastra las cabeceras para mover paneles y los separadores para redimensionarlos")

    # Fixed identity/status strip; progress has its own readable track.
    with ui.element("div").classes("studio-run-status"):
        with ui.column().classes("studio-run-identity gap-1"):
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                chooser = ui.select({},label="Ejecución",with_input=True).props("outlined dense hide-bottom-space").classes("studio-run-chooser")
                rename_button = ui.button(icon="edit", on_click=lambda: rename_dialog()).props("flat dense round size=sm")
                rename_button.classes("studio-run-rename").tooltip("Renombrar ejecución")
                rename_button.set_visibility(False)
                with ui.button(icon="more_vert").props("flat dense round size=sm").classes("studio-run-menu") as run_menu:
                    with ui.menu():
                        ui.menu_item("Configuración efectiva",on_click=lambda:snapshot_dialog())
                        ui.menu_item("Reanudar PPO",on_click=lambda:resume_dialog())
                        ui.menu_item("Crear experimento desde run",on_click=lambda:import_dialog(False))
                        ui.menu_item("Eliminar ejecución",on_click=lambda:delete_run_dialog())
                run_menu.set_visibility(False)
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
                    ui.label("¿Detener el trabajo activo? Se conservarán los checkpoints y las evaluaciones ya guardadas.")
                    def stop():
                        try:
                            item = batch_state["item"] if batch_state["item"] and batch_state["item"]["status"] in ACTIVE else current["item"]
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
        with dock_panel("console", "Consola de Isaac Lab"), ui.card().classes("studio-panel studio-dock-console-card w-full"):
            with ui.row().classes("w-full items-center"):
                console_source=ui.select({"auto":"Automática","training":"Entrenamiento","evaluation":"Evaluación"},value="auto",label="Consola").props("outlined dense").classes("w-full")
                console_source.set_visibility(False)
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
        with dock_panel("results", "Checkpoints"), ui.card().classes("studio-panel studio-checkpoints-card w-full"):
            checkpoint_info = ui.label("").classes("studio-muted text-caption")
            with ui.row().classes("w-full items-center gap-1"):
                ui.button("Antiguos",on_click=lambda:select_checkpoints(True)).props("flat dense size=sm").tooltip("Seleccionar todos salvo el último")
                ui.button("Limpiar",on_click=lambda:select_checkpoints(False)).props("flat dense size=sm")
            checkpoint_list=ui.column().classes("studio-checkpoint-list w-full gap-0")
            selection_info=ui.label("0 seleccionados").classes("studio-muted text-caption")
            with ui.row().classes("w-full gap-1 items-center"):
                evaluate_button=ui.button("Evaluar headless",icon="assessment",on_click=lambda:evaluate_dialog()).props("dense").classes("flex-1")
                delete_button=ui.button(icon="delete_outline",color="negative",on_click=lambda:checkpoint_dialog()).props('outline dense aria-label="Eliminar seleccionados"').tooltip("Eliminar seleccionados")
            evaluate_button.set_enabled(False)
            delete_button.set_enabled(False)
            ui.separator()
            batch_label=ui.label("Sin comparaciones").classes("studio-muted text-caption")
            batch_progress=ui.linear_progress(value=0,show_value=False).props("rounded size=6px").classes("w-full")
            batch_progress.set_visibility(False)
            ui.button("Resultados de evaluación",icon="table_chart",on_click=lambda:results_dialog()).props("flat dense").classes("w-full")

    ACTIVE={"running","starting","stopping","closing"}

    def launch_action(kind,path,checkpoint="latest",iterations=100):
        try:
            if not path or not checkpoints(path):
                raise ValueError("No hay checkpoint PPO disponible")
            identity=jobs.start(kind,run_path=path,name=f"{run_name(path)} · {kind}",checkpoint=checkpoint,iterations=iterations)
            refresh_history()
            ui.notify(f"{kind} iniciado",type="positive")
        except Exception as exc:notify_error(exc)

    def resume_dialog():
        path=current["run"]
        if not path:return
        with ui.dialog() as dialog,ui.card():
            ui.label("Reanudar desde el último checkpoint").classes("text-h6")
            iterations=ui.number("Iteraciones adicionales",value=100,min=1,max=1000000,format="%.0f").props("outlined dense")
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Reanudar",on_click=lambda:(dialog.close(),launch_action("resume",path,iterations=int(iterations.value or 100))))
        dialog.open()

    def snapshot_dialog():
        path=current["run"]
        if not path:return
        try:
            meta=json.loads((path/"experiment.json").read_text())
            with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:900px"):
                ui.label("Configuración efectiva · "+run_name(path)).classes("text-h6")
                ui.code(json.dumps(meta,indent=2,ensure_ascii=False),language="json").classes("w-full").style("max-height:65vh;overflow:auto")
                ui.button("Cerrar",on_click=dialog.close)
            dialog.open()
        except Exception as exc:notify_error(exc)

    def evaluate_dialog():
        path=current["run"]
        chosen=[name for name in checkpoint_state["sizes"] if name in checkpoint_state["selected"]]
        if not path or not chosen:return
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:520px"):
            ui.label("Comparar checkpoints en headless").classes("text-h6")
            ui.label(", ".join(chosen)).classes("text-caption").style("overflow-wrap:anywhere")
            episodes=ui.number("Episodios por política",value=32,min=1,max=10000,format="%.0f").props("outlined dense")
            nominal=ui.checkbox("Incluir controlador nominal (baseline)",value=True)
            ui.label("Mismo snapshot, semilla y escenario. Los episodios solicitados son un mínimo; los entornos paralelos pueden superar esa cifra. Las terminaciones pueden cambiar la secuencia de comandos.").classes("studio-muted text-caption")
            def launch():
                try:
                    identity=jobs.compare_checkpoints(path,chosen,episodes=int(episodes.value or 32),nominal=bool(nominal.value))
                    batch_state["item"]=jobs.status(identity)
                    dialog.close()
                    ui.notify("Comparación iniciada",type="positive")
                except Exception as exc:notify_error(exc)
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Evaluar",icon="play_arrow",on_click=launch)
        dialog.open()

    def comparison_jobs(path):
        if not path:return []
        result=[]
        for rec in jobs.list_all(limit=500):
            if rec["kind"]!="compare_checkpoints":continue
            try:
                item=jobs.status(rec["id"])
                if item.get("run")==str(path):result.append(item)
            except (OSError,ValueError,KeyError):continue
        return result

    def results_dialog():
        path=current["run"]
        if not path:return
        groups={}
        for file in sorted((path/"evaluations").glob("*.json"),reverse=True):
            try:
                data=json.loads(file.read_text())
                identity=data.get("comparison_id") or file.stem
                groups.setdefault(identity,[]).append(data)
            except (OSError,ValueError):continue
        if not groups:
            for filename in ("evaluation_nominal.json","evaluation_policy.json"):
                try:
                    data=json.loads((path/filename).read_text())
                    groups.setdefault("Últimos resultados (histórico)",[]).append(data)
                except (OSError,ValueError):continue
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:1050px"):
            ui.label("Resultados de evaluación").classes("text-h6")
            if not groups:ui.label("Todavía no hay evaluaciones guardadas.").classes("studio-muted")
            else:
                options={key:f"{key} · {len(values)} evaluaciones" for key,values in groups.items()}
                ui.label("Los lotes interrumpidos pueden contener resultados parciales.").classes("studio-muted text-caption")
                choice=ui.select(options,value=next(iter(options)),label="Comparación").props("outlined dense").classes("w-full")
                table_box=ui.column().classes("w-full").style("overflow:auto;max-height:60vh")
                def render():
                    table_box.clear()
                    values=sorted(groups[choice.value],key=lambda v:(not v.get("nominal_only"),str(v.get("checkpoint"))))
                    columns=[{"name":"metric","label":"Métrica","field":"metric","align":"left"}]
                    for i,value in enumerate(values):
                        label="Nominal" if value.get("nominal_only") else Path(value.get("checkpoint") or "Desconocido").name
                        columns.append({"name":str(i),"field":str(i),"label":label,"align":"right"})
                    metrics=sorted({key for value in values for key in value.get("metrics",{})})
                    rows=[]
                    for key in ["mean_step_reward","completion_fraction","episodes_finished",*metrics]:
                        row={"metric":key}
                        for i,value in enumerate(values):
                            val=value.get(key,value.get("metrics",{}).get(key))
                            row[str(i)]=f"{val:.4g}" if isinstance(val,(int,float)) else "—"
                        rows.append(row)
                    with table_box:
                        ui.table(columns=columns,rows=rows,row_key="metric",pagination=0).classes("w-full").props("dense flat")
                choice.on_value_change(lambda _:render())
                render()
            ui.button("Cerrar",on_click=dialog.close)
        dialog.open()

    def import_dialog(finetune, selected="latest"):
        path=current["run"]
        if not path:
            return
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

    def update_selection():
        names=checkpoint_state["selected"]
        sizes=checkpoint_state["sizes"]
        selection_info.text=f"{len(names)} seleccionados · {sum(sizes[n] for n in names)/1e6:.2f} MB"
        evaluate_button.set_enabled(bool(names))
        delete_button.set_enabled(bool(names))

    def select_checkpoints(older):
        sizes=checkpoint_state["sizes"]
        checkpoint_state["selected"]=set(list(sizes)[1:]) if older else set()
        for name,box in checkpoint_state["boxes"].items():
            box.value=name in checkpoint_state["selected"]
        update_selection()

    def update_checkpoints(run):
        sizes=checkpoint_sizes(run) if run else {}
        if checkpoint_state["run"]==run and checkpoint_state["sizes"]==sizes:
            return sizes
        if checkpoint_state["run"]!=run:checkpoint_state["selected"].clear()
        checkpoint_state.update(run=run,sizes=sizes,boxes={})
        checkpoint_state["selected"].intersection_update(sizes)
        checkpoint_info.text=f"{len(sizes)} checkpoints · {sum(sizes.values())/1e6:.1f} MB"
        checkpoint_list.clear()
        with checkpoint_list:
            if not sizes:ui.label("No hay checkpoints").classes("studio-muted text-caption")
            for index,(name,size) in enumerate(sizes.items()):
                with ui.row().classes("studio-checkpoint-row w-full items-center no-wrap gap-1"):
                    box=ui.checkbox(value=name in checkpoint_state["selected"]).props("dense")
                    checkpoint_state["boxes"][name]=box
                    def change(e,n=name):
                        if n not in checkpoint_state["sizes"]:return
                        if e.value:checkpoint_state["selected"].add(n)
                        else:checkpoint_state["selected"].discard(n)
                        update_selection()
                    box.on_value_change(change)
                    ui.label(name).classes("studio-checkpoint-name").tooltip(name)
                    if index==0:ui.icon("star",size="13px").classes("studio-muted").tooltip("Último checkpoint")
                    ui.label(f"{size/1e6:.2f} MB").classes("studio-muted studio-checkpoint-size")
                    with ui.button(icon="more_vert").props("flat dense round size=sm"):
                        with ui.menu():
                            ui.menu_item("Exportar ONNX",on_click=lambda n=name,p=run:launch_action("export",p,n))
                            ui.menu_item("Fine-tuning desde checkpoint",on_click=lambda n=name:import_dialog(True,n))
        update_selection()
        return sizes

    def checkpoint_dialog():
        path=current["run"]
        sizes=checkpoint_state["sizes"]
        chosen=list(checkpoint_state["selected"])
        if not path or not chosen:return
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:520px"):
            ui.label(f"¿Eliminar definitivamente {len(chosen)} checkpoints?").classes("text-h6")
            ui.label(f"Se liberarán {sum(sizes[n] for n in chosen)/1e6:.2f} MB.")
            ui.label(", ".join(chosen)).classes("text-caption").style("overflow-wrap:anywhere;max-height:130px;overflow:auto")
            if next(iter(sizes)) in chosen:ui.label("Incluye el último checkpoint.").classes("text-warning")
            if len(chosen)==len(sizes):ui.label("El run quedará sin pesos PPO.").classes("text-negative")
            def delete():
                try:
                    freed=jobs.delete_checkpoints(path,chosen)
                    dialog.close()
                    if current["run"]==path:update_checkpoints(path)
                    ui.notify(f"Eliminados {len(chosen)} checkpoints · {freed/1e6:.2f} MB",type="positive")
                except Exception as exc:notify_error(exc)
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Eliminar definitivamente",color="negative",on_click=delete)
        dialog.open()

    def create_metrics(key, *, primary=False):
        with grid:
            with dock_panel(key, "Métricas de entrenamiento" if primary else "Métricas adicionales",
                            remove=None if primary else lambda: remove_metrics(key)) as panel:
                with ui.card().classes("studio-panel studio-dock-metrics-card w-full"):
                    with ui.row().classes("studio-metrics-toolbar"):
                        tags = ui.select([], multiple=True, with_input=True).props('outlined dense options-dense hide-bottom-space display-value="Métricas · 0"').classes("studio-metrics-select")
                        tags.add_slot("option", """
                            <q-item v-bind="props.itemProps" :class="{'studio-metric-active': props.selected}">
                                <q-item-section>{{ props.opt.label }}</q-item-section>
                                <q-item-section side v-if="props.selected">
                                    <q-icon name="check" color="primary" />
                                </q-item-section>
                            </q-item>
                        """)
                        tags.tooltip("Seleccionar las métricas visibles")
                        with ui.row().classes("studio-metrics-tools"):
                            axis = ui.select({"iteration":"Iteraciones", "time":"Tiempo (min)", "transitions":"Transiciones"},
                                             value="iteration", label="Eje X").props("outlined dense hide-bottom-space").classes("studio-metrics-axis")
                            logarithmic = ui.switch("Log").props("dense").tooltip("Escala logarítmica en Y")
                            with ui.row().classes("studio-metrics-smoothing items-center"):
                                ui.label("Suavizado").classes("studio-muted text-caption").tooltip("Suavizado exponencial: 0 = desactivado")
                                ui.button(icon="remove",on_click=lambda:step_smoothing(key,-.05)).props('flat dense size=sm aria-label="Reducir suavizado"')
                                smoothing = ui.number(value=.6,min=0,max=.95,step=.05,format="%.2f").props('outlined dense hide-bottom-space aria-label="Suavizado exponencial"').classes("studio-smoothing-input")
                                ui.button(icon="add",on_click=lambda:step_smoothing(key,.05)).props('flat dense size=sm aria-label="Aumentar suavizado"')
                    notice = ui.label("Esperando eventos TensorBoard...").classes("studio-muted studio-metrics-note")
                    legend = ui.row().classes("studio-chart-key")
                    charts = ui.element("div").classes("studio-chart-grid")
        metric_panels[key] = dict(panel=panel, tags=tags, axis=axis, logarithmic=logarithmic,
                                  smoothing=smoothing, notice=notice, chart_box=charts, figures={}, cards={}, legend=legend,
                                  primary=primary, desired=None, updating=False, smooth_value=.6)
        for widget in (tags, axis, logarithmic):
            widget.on_value_change(lambda _, k=key, is_tags=widget is tags: panel_changed(k, is_tags))
        smoothing.on_value_change(lambda _, k=key: smoothing_changed(k))
        smoothing.on("blur",lambda _, k=key: finish_smoothing(k))
        update_panel(metric_panels[key], current.get("available", []), [])
        return panel

    def step_smoothing(key, delta):
        panel = metric_panels.get(key)
        if panel:
            panel["smoothing"].value = round(max(0.,min(.95,panel["smooth_value"]+delta)),2)

    def smoothing_changed(key):
        panel=metric_panels.get(key)
        if not panel or panel["updating"]:
            return
        value=panel["smoothing"].value
        if value is None or not math.isfinite(float(value)) or not 0<=float(value)<=.95:
            return
        panel["smooth_value"]=float(value)
        panel_changed(key,False)

    def finish_smoothing(key):
        panel=metric_panels.get(key)
        if panel:
            panel["smoothing"].value=panel["smooth_value"]

    def remove_metric(panel, tag):
        panel["tags"].value=[name for name in panel["tags"].value or [] if name!=tag]

    def panel_changed(key, is_tags):
        panel = metric_panels.get(key)
        if not panel or panel["updating"]:
            return
        if is_tags:
            unavailable=[tag for tag in panel["desired"] or [] if tag not in current.get("available",[])]
            panel["desired"] = list(panel["tags"].value or []) + unavailable
        panel["tags"].props(f'display-value="Métricas · {len(panel["tags"].value or [])}"')
        draw_panel(panel)
        data = {"tags": panel["desired"], "axis": panel["axis"].value,
                "log": panel["logarithmic"].value, "smoothing": panel["smooth_value"]}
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
                    panel["smooth_value"] = max(0., min(.95, float(config.get("smoothing", .6))))
                    panel["smoothing"].value = panel["smooth_value"]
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
        previous=chooser.value
        if old_item and previous not in options:
            previous=job_keys.get(old_item["id"],previous)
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
        tags.props(f'display-value="Métricas · {len(selected)}"')
        panel["notice"].text = (" · ".join(warnings) if warnings else
            (f"{len(available)} métricas disponibles" if available else "Esperando eventos TensorBoard..."))
        draw_panel(panel)

    def draw_panel(panel):
        tags, axis, smoothing = panel["tags"], panel["axis"], panel["smooth_value"]
        logarithmic, chart_box, figures = panel["logarithmic"], panel["chart_box"], panel["figures"]
        selected = list(tags.value or [])
        signature = (tuple(selected), axis.value, smoothing, logarithmic.value,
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
                    cards[tag], figures[tag] = chart_card(tag, go.Figure(), on_remove=lambda t=tag:remove_metric(panel,t))
        run_names = list(current["series"])
        display_names = {name: run_name(saved[name]) if name in saved else name for name in run_names}
        legend_signature = (tuple(display_names.items()), bool(smoothing))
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
                if len(run_names)>1 and smoothing:
                    ui.label("Original / suavizado").classes("studio-muted text-caption")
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
                                opacity=0.28 if smoothing else 1,
                                line=dict(color=color, width=1.2 if smoothing else 1.8),
                                hovertemplate=hover)
                if smoothing:
                    fig.add_scatter(x=x, y=smooth(y, float(smoothing)), mode="lines",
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
            run_menu.set_visibility(bool(run))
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
            batches=comparison_jobs(run)
            batch=batches[0] if batches else None
            batch_state["item"]=batch
            batch_active=bool(batch and batch["status"] in ACTIVE)
            console_item=batch if batch else item
            if batch:
                try:
                    info=json.loads((Path(batch["folder"])/"batch.json").read_text())
                    count,total_batch=info["completed"],info["total"]
                    batch_status=badges.get(batch["status"],(batch["status"],"grey-7"))[0]
                    batch_label.text=f"Evaluación {count}/{total_batch} · "+(info.get("current",batch_status) if batch_active else batch_status)
                    batch_progress.value=count/max(1,total_batch)
                    batch_progress.set_visibility(True)
                except (OSError,ValueError,KeyError):pass
            else:
                batch_label.text="Sin comparaciones"
                batch_progress.set_visibility(False)
            console_source.set_visibility(bool(batch and item))
            if console_source.value=="training" and item:
                console_item=item
            elif console_source.value=="evaluation" and batch:
                console_item=batch
            else:
                console_item=batch if batch_active else item or batch
            stop_button.set_visibility(batch_active or bool(item and item["status"] in ACTIVE))
            stop_button.text="Detener evaluación" if batch_active else "Detener"
            signature = (str(run), tuple((p.name,p.stat().st_mtime_ns) for p in
                         sorted(run.glob("*.json")))) if run else None
            current["run"] = run
            current["result_signature"] = signature
            update_checkpoints(run)
            if console_item and console_item["id"] != log_state["key"]:
                log_state.update(reader=LogReader(Path(console_item["logfile"])), key=console_item["id"])
                log_text.text = ""
            elif not console_item:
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

    create_metrics("metrics", primary=True)
    ui.timer(0.2, restore_dock, once=True)
    refresh_history()
    ui.timer(3.0, tick)
    ui.timer(0.1, tick, once=True)
