"""Saved runs, checkpoint inspection and nominal/policy evaluation dashboard."""
from __future__ import annotations

import json
from pathlib import Path

from nicegui import ui

from legged_training.settings import ROOT
from legged_training.studio.jobs import JobService
from legged_training.studio.ui.layout import shell, panel_heading, notify_error


def existing_runs(root: Path = ROOT) -> dict[str, Path]:
    outputs = root / "outputs"
    if not outputs.is_dir():
        return {}
    return {
        folder.name: folder
        for folder in sorted(outputs.iterdir(), reverse=True)
        if folder.is_dir() and (folder / "experiment.json").is_file()
        and not folder.is_symlink()
    }


@ui.page("/results")
def results():
    shell("/results", "Resultados y checkpoints",
          "Recupera ejecuciones, compara evaluaciones y reanuda entrenamientos registrados.")
    jobs = JobService()
    options = existing_runs()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Seleccionar ejecución guardada")
        if not options:
            ui.label("No hay runs guardados en outputs/. Inicia un smoke o entrenamiento.").classes("studio-muted")
            return
        chooser = ui.select(list(options), value=next(iter(options)),
                            label="Run / experimento").props("outlined dense").classes("w-full")
        @ui.refreshable
        def inspect():
            run = options[chooser.value]
            meta = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
            robot = meta.get("robot", {}).get("name", "unknown")
            ctrl = meta.get("controller", {}).get("mode", "unknown")
            ui.label(f"Robot: {robot} · Controlador: {ctrl}").classes("studio-muted")
            checkpoints = sorted(run.glob("model_*.pt"))
            ui.label(f"Checkpoints disponibles: {len(checkpoints)}").classes("studio-muted")
            if checkpoints:
                ui.label(f"Último por nombre: {checkpoints[-1].name}").classes("studio-muted text-caption")
            with ui.row().classes("w-full gap-4 items-start").style("flex-wrap:wrap"):
                nominal = run / "evaluation_nominal.json"
                policy = run / "evaluation_policy.json"
                smoke = run / "smoke.json"
                figures = {}
                for label, file in (("Nominal", nominal), ("Política", policy), ("Smoke", smoke)):
                    if file.is_file():
                        try:
                            figures[label] = json.loads(file.read_text(encoding="utf-8"))
                        except (ValueError, OSError):
                            pass
                with ui.card().classes("studio-panel").style("flex:1 1 300px;min-width:280px"):
                    panel_heading("Métricas guardadas")
                    if not figures:
                        ui.label("Todavía no hay métricas de evaluación para esta ejecución.").classes("studio-muted")
                    for label, record in figures.items():
                        ui.label(label).classes("text-subtitle2")
                        metrics = record.get("metrics", record)
                        for key, value in metrics.items():
                            if isinstance(value, (float, int)) and not isinstance(value, bool):
                                with ui.row().classes("w-full justify-between items-center"):
                                    ui.label(key).classes("studio-muted text-caption")
                                    ui.label(f"{value:.4f}").classes("text-caption")
                if "Nominal" in figures or "Política" in figures:
                    import plotly.graph_objects as go
                    keys = ["vx_abs_error", "vy_abs_error", "wz_abs_error",
                            "tilt_rms_rad", "height_abs_error_m"]
                    fig = go.Figure()
                    for label in ("Nominal", "Política"):
                        if label in figures:
                            metrics = figures[label].get("metrics", {})
                            fig.add_trace(go.Bar(
                                name=label, x=keys,
                                y=[metrics.get(key, 0) for key in keys],
                            ))
                    fig.update_layout(
                        barmode="group", template="plotly_dark",
                        margin=dict(l=30, r=20, t=20, b=85),
                        paper_bgcolor="#181f2a", plot_bgcolor="#181f2a",
                        legend=dict(orientation="h"), height=340,
                    )
                    ui.plotly(fig).classes("w-full")
        chooser.on_value_change(lambda _: inspect.refresh())
        inspect()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Acciones sobre el run", "La evaluación usa el checkpoint y configuración guardados.")
        episodes = ui.number("Episodios de evaluación", value=4, min=1, max=10000, format="%.0f").props("outlined dense")
        iterations = ui.number("Iteraciones para reanudar", value=100, min=1, max=100000, format="%.0f").props("outlined dense")
        with ui.row().classes("gap-2"):
            def launch(kind: str, nominal_only: bool = False):
                try:
                    run = options[chooser.value]
                    if kind in {"resume", "evaluate"} and not nominal_only and not list(run.glob("model_*.pt")):
                        raise ValueError("No hay checkpoint PPO: utiliza evaluación nominal o entrena primero")
                    identity = jobs.start(
                        kind, run_path=run, name=f"{chooser.value} · {kind}",
                        episodes=int(episodes.value), iterations=int(iterations.value),
                        nominal_only=nominal_only,
                    )
                    ui.notify(f"Trabajo iniciado: {identity}", type="positive")
                    ui.navigate.to("/runs")
                except Exception as exc:
                    notify_error(exc)
            ui.button("Evaluar nominal", icon="fact_check", on_click=lambda: launch("evaluate", True)).props("outline")
            ui.button("Evaluar PPO", icon="science", on_click=lambda: launch("evaluate")).props("outline")
            with ui.dialog() as confirmation, ui.card().classes("studio-panel"):
                ui.label("¿Reanudar el entrenamiento PPO?")
                ui.label("Se utilizará el último checkpoint de este run y se añadirán las iteraciones indicadas.")
                with ui.row():
                    ui.button("Cancelar", on_click=confirmation.close).props("flat")
                    ui.button("Reanudar", on_click=lambda: launch("resume"))
            ui.button("Reanudar PPO", icon="restart_alt", on_click=confirmation.open)
        ui.label("Los resultados de nuevos tests se escribirán en la carpeta de este run.").classes("studio-muted text-caption")
