"""Fixed directed graph: topology and measurements; rendering lives in local SVG JS."""
from pathlib import Path
import numpy as np
from nicegui import ui

NODES = {
    "read": ("Lectura HAL", "read_ms", ("read_start_ms", "motor_poll_ms")),
    "estimator": ("Estimador", "estimator_ms", ("estimator_start_ms", "estimator_input_age_ms")),
    "locomotion": ("Locomoción", "locomotion_ms", ("locomotion_start_ms", "locomotion_state_age_ms", "mpc_solve_ms", "ik_ms")),
    "controller": ("Controlador articular", "controller_ms", ("controller_start_ms", "controller_state_age_ms", "controller_nominal_age_ms", "controller_residual_age_ms")),
    "write": ("Escritura HAL", "write_ms", ("write_start_ms", "feedback_to_stage_ms")),
    "policy": ("Política residual RL", "policy_compute_ms", ("policy_start_ms", "policy_observation_age_ms")),
}
EDGES = {
    "measurements": ("Medidas", "estimator_input_age_ms"),
    "state": ("Estado estimado", "locomotion_state_age_ms"),
    "nominal": ("Referencia nominal", "controller_nominal_age_ms"),
    "command": ("Comando HAL", None),
    "joints": ("Estado articular", "controller_state_age_ms"),
    "observations": ("Observaciones RL", "policy_observation_age_ms"),
    "residual": ("Referencia residual", "controller_residual_age_ms"),
}

def install_graph():
    js = Path(__file__).resolve().parents[1] / "static" / "timing_graph.js"
    ui.add_head_html("<script>" + js.read_text(encoding="utf-8") + "</script>")

def fmt(value, unit=""):
    return "N/D" if value is None or not np.isfinite(value) else f"{value:.4g}{unit}"

def update_key(data, stage):
    updates = data["updates"]
    key = stage + "_updated" if stage + "_updated" in updates else stage + "_ran"
    return key if key in updates and data["variables"][key]["n"] else None

def graph_values(data, record, index, single, selected):
    def val(key, stat="p50"):
        if not key or record is None:
            return None
        return float(record.column(key)[index]) if single else data["variables"][key][stat]
    result = {}
    for key, (title, metric, _) in NODES.items():
        flag = update_key(data, key) if data else None
        if single:
            ran = record.column(key+"_ran")[index] if record is not None and key in ("estimator", "locomotion", "controller", "policy") else np.nan
            updated = record.column(flag)[index] if record is not None and flag else np.nan
            status = "No ejecutado" if ran == 0 else "Actualizado" if updated == 1 and flag.endswith("_updated") else "Ejecutado" if ran == 1 else "N/D"
            result[key] = [fmt(val(metric), " ms"), status, ""]
        else:
            hz = data["updates"][flag]["frequency_hz"] if flag else None
            result[key] = [fmt(hz," Hz") if flag else "Hz N/D",
                           "P50 " + fmt(val(metric)," ms"), "P99 " + fmt(val(metric,"p99")," ms")]
    for key, (_, metric) in EDGES.items():
        result[key] = [("Edad " if single else "Edad P50 ") + fmt(val(metric)," ms")]
    return {"values": result, "selected": selected}
