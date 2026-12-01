"""Clickable, measurement-backed pipeline diagram. No invented timing data."""
from nicegui import ui
import numpy as np

BLOCKS = (
    ("Lectura HAL", "read_ms", None, ("read_start_ms", "motor_poll_ms")),
    ("Estimador", "estimator_ms", "estimator", ("estimator_start_ms", "estimator_input_age_ms")),
    ("Locomoción", "locomotion_ms", "locomotion", ("locomotion_start_ms", "locomotion_state_age_ms", "mpc_solve_ms", "ik_ms")),
    ("Controlador articular", "controller_ms", "controller", ("controller_start_ms", "controller_state_age_ms", "controller_nominal_age_ms", "controller_residual_age_ms")),
    ("Escritura HAL", "write_ms", None, ("write_start_ms", "feedback_to_stage_ms")),
)
EDGES = (
    ("Medidas", "estimator_input_age_ms"),
    ("Estado estimado", "locomotion_state_age_ms"),
    ("Referencia nominal", "controller_nominal_age_ms"),
    ("Comando", None),
)
POLICY = ("Política residual RL", "policy_compute_ms", "policy", ("policy_start_ms", "policy_observation_age_ms"))


def number(value, unit=""):
    return "N/D" if value is None or not np.isfinite(value) else f"{value:.3g}{unit}"


def pipeline_diagram(data, record, index, single, select, detail, inspection):
    variables = data["variables"] if data else {}
    updates = data["updates"] if data else {}
    samples = data["summary"]["samples"] if data else 0

    def value(key):
        if not key or record is None:
            return None
        if single:
            return float(record.column(key)[index])
        return variables[key]["p50"]

    def update_for(stage):
        if not stage:
            return None, None
        key = stage+"_updated" if stage+"_updated" in updates else stage+"_ran"
        if key not in updates or variables.get(key, {}).get("n", 0) == 0:
            return None, None
        return key, updates[key]

    def render_detail():
        detail.clear()
        if not inspection:
            return
        label, keys, stage = inspection["selection"]
        with detail:
            ui.label(label).classes("studio-section")
            if record is None:
                ui.label("Importa un rosbag o abre un perfil.").classes("studio-muted")
                return
            flag, update = update_for(stage)
            if update:
                ui.label("Actualización · " + number(update["frequency_hz"], " Hz") +
                         " · jitter " + number(update["interval_ms"]["std"], " ms") +
                         " · " + number(100*update["count"]/samples, "% de ciclos registrados") +
                         (" · intento (esquema antiguo)" if flag.endswith("_ran") and stage != "policy" else ""))
            with ui.row().classes("w-full gap-2"):
                for key in keys:
                    if key is not None:
                        with ui.button(key, on_click=lambda key=key: select(key)).props("outline dense no-caps").classes("text-caption"):
                            ui.tooltip("Abrir serie temporal / histograma")
                        ui.label(number(value(key), " ms")).classes("self-center")
    def inspect(label, keys, stage=None):
        inspection["selection"] = (label, keys, stage)
        render_detail()
        if keys and keys[0]:
            select(keys[0])

    def block(spec):
        label, key, stage, extra = spec
        with ui.card().classes("studio-panel gap-1 items-center").style("min-width:145px;width:145px;padding:8px"):
            ui.button(label, on_click=lambda: inspect(label, (key,*extra), stage)).props("flat dense no-caps").classes("w-full").style("white-space:normal")
            if single:
                ui.label("Ejecución " + number(value(key), " ms")).classes("text-caption")
            else:
                ui.label("P50 " + number(value(key), " ms")).classes("text-caption")
                ui.label("P99 " + number(variables.get(key, {}).get("p99"), " ms")).classes("text-caption studio-muted")
                ui.label("Media " + number(variables.get(key, {}).get("mean"), " ms")).classes("text-caption studio-muted")
            flag, update = update_for(stage)
            if stage:
                if single:
                    observed = record.column(flag)[index] if record is not None and flag else np.nan
                    ui.label("Actualización: " + ("sí" if observed == 1 else "no" if observed == 0 else "N/D")).classes("text-caption studio-muted")
                else:
                    ui.label("Frecuencia " + number(update["frequency_hz"] if update else None, " Hz")).classes("text-caption studio-muted")
                    ui.label("Jitter " + number(update["interval_ms"]["std"] if update else None, " ms")).classes("text-caption studio-muted")
                    ui.label(number(100*update["count"]/samples if update else None, "%") + " actualizaciones").classes("text-caption studio-muted")
            if not single and not stage:
                ui.label("Sin contador de actualización").classes("text-caption studio-muted")

    def edge(label, key):
        with ui.column().classes("items-center justify-center gap-0").style("min-width:91px;max-width:110px"):
            if key:
                ui.button(label, on_click=lambda: inspect(label, (key,))).props("flat dense no-caps").classes("text-caption").style("white-space:normal")
                ui.label(("Edad " if single else "Edad P50 ") + number(value(key), " ms")).classes("text-caption studio-muted")
            else:
                ui.label(label).classes("text-caption studio-muted")
                ui.label("Edad N/D").classes("text-caption studio-muted")
            ui.icon("arrow_forward", size="24px").classes("studio-muted")

    ui.label("Duraciones de ejecución en bloques · antigüedad de entrada en conexiones (no son latencias de transporte)").classes("studio-muted text-caption")
    with ui.element("div").classes("w-full").style("overflow-x:auto"):
        with ui.row().classes("items-center no-wrap gap-1").style("min-width:max-content;padding:6px 0"):
            for i, spec in enumerate(BLOCKS):
                block(spec)
                if i < len(EDGES):
                    edge(*EDGES[i])
        with ui.row().classes("items-center no-wrap gap-2").style("min-width:max-content;padding:6px 0"):
            ui.label("Lectura HAL").classes("studio-tag")
            edge("Estado articular", "controller_state_age_ms")
            ui.label("Controlador articular").classes("studio-tag")
            ui.separator().props("vertical")
            edge("Observaciones RL", "policy_observation_age_ms")
            block(POLICY)
            edge("Referencia residual", "controller_residual_age_ms")
            ui.label("Controlador articular").classes("studio-tag")
    ui.label("Rama residual esquemática; no se conoce su planificación ni la entrega física de comandos si no están instrumentadas. N/D = no disponible.").classes("studio-muted text-caption")
    render_detail()
