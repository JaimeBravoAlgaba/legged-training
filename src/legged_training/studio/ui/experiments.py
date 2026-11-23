"""Visual experiment composer: named robot/controller/scenario/agent + transient parameter overrides."""
from __future__ import annotations

import json

from nicegui import ui

from legged_training.studio.config_store import ConfigStore
from legged_training.studio.experiment_builder import ExperimentBuilder
from legged_training.studio.jobs import JobService
from legged_training.studio.ui.layout import shell, panel_heading, notify_error


@ui.page("/experiments")
def experiments():
    shell("/experiments", "Nuevo experimento",
          "Selecciona componentes, ajusta parámetros y lanza un trabajo reproducible.")
    store = ConfigStore()
    builder = ExperimentBuilder()
    jobs = JobService()
    with ui.row().classes("w-full gap-4 items-start").style("flex-wrap:wrap"):
        with ui.card().classes("studio-panel").style("flex:1 1 325px;min-width:280px"):
            panel_heading("1 · Componentes", "Los archivos originales no se modifican")
            experiment = ui.select(store.names("experiments"), label="Plantilla de experimento",
                                   value="static_residual_flat").props("outlined dense").classes("w-full")
            robot = ui.select(store.names("robots"), label="Robot", value="illustrative").props(
                "outlined dense"
            ).classes("w-full")
            controller = ui.select(store.names("controllers"), label="YAML de controlador",
                                   value="static").props("outlined dense").classes("w-full")
            scenario = ui.select(store.names("scenarios"), label="YAML del entorno",
                                 value="flat_ground").props("outlined dense").classes("w-full")
            agent = ui.select(store.names("agents"), label="Agente RL",
                              value="ppo").props("outlined dense").classes("w-full")
            def select_robot(e):
                selected = f"{e.value}_static"
                if selected in store.names("controllers"):
                    controller.value = selected
                    controller.update()
                elif "static" in store.names("controllers"):
                    controller.value = "static"
                    controller.update()
            robot.on_value_change(select_robot)
            ui.label("Las selecciones se congelarán en una copia independiente al ejecutar.").classes(
                "studio-muted text-caption"
            )
        with ui.card().classes("studio-panel").style("flex:1 1 325px;min-width:280px"):
            panel_heading("2 · Simulación", "Frecuencias, entorno y recursos")
            with ui.row().classes("w-full gap-3"):
                physics = ui.number("Física (Hz)", value=200, min=20, max=2000, step=50).props(
                    "outlined dense"
                ).classes("flex-1")
                policy = ui.number("Política (Hz)", value=50, min=1, max=1000, step=10).props(
                    "outlined dense"
                ).classes("flex-1")
            num_envs = ui.number("Entornos paralelos", value=32, min=1, max=10000, step=1,
                                 format="%.0f").props("outlined dense").classes("w-full")
            friction = ui.number("Fricción del terreno", value=0.8, min=0.01, max=5, step=0.1).props(
                "outlined dense"
            ).classes("w-full")
            episode = ui.number("Duración de episodio (s)", value=15, min=1, max=3600, step=1).props(
                "outlined dense"
            ).classes("w-full")
            with ui.expansion("Límites de órdenes", icon="speed").classes("w-full"):
                vx = ui.number("Velocidad longitudinal máxima (m/s)", value=0.15, min=0, max=5, step=0.05).props("outlined dense")
                vy = ui.number("Velocidad lateral máxima (m/s)", value=0.08, min=0, max=5, step=0.02).props("outlined dense")
                wz = ui.number("Velocidad de giro máxima (rad/s)", value=0.25, min=0, max=6, step=0.05).props("outlined dense")
        with ui.card().classes("studio-panel").style("flex:1 1 325px;min-width:280px"):
            panel_heading("3 · Control y PPO", "Los cambios solo se aplicarán a este trabajo")
            kp = ui.number("Kp articular", value=20, min=0, max=500, step=5).props("outlined dense").classes("w-full")
            kd = ui.number("Kd articular", value=1, min=0, max=50, step=0.5).props("outlined dense").classes("w-full")
            swing = ui.number("Altura swing (m)", value=0.06, min=0, max=0.5, step=0.01).props("outlined dense").classes("w-full")
            period = ui.number("Periodo de marcha (s)", value=0.6, min=0.1, max=5, step=0.05).props("outlined dense").classes("w-full")
            duty = ui.number("Duty factor", value=0.75, min=0.01, max=0.99, step=0.05).props("outlined dense").classes("w-full")
            iterations = ui.number("Iteraciones PPO", value=1000, min=1, max=1000000,
                                   format="%.0f").props("outlined dense").classes("w-full")
            steps = ui.number("Pasos de smoke", value=100, min=1, max=10000,
                              format="%.0f").props("outlined dense").classes("w-full")
    with ui.card().classes("studio-panel w-full"):
        panel_heading("4 · Revisar y lanzar", "Validamos los YAML y el scheduler antes de iniciar Isaac Sim")
        mode = ui.select(
            {"smoke": "Smoke test", "assets": "Preparar USD", "play": "Simulación interactiva",
             "train": "Entrenar PPO"},
            value="smoke", label="Operación",
        ).props("outlined dense").style("width:260px;max-width:100%")
        livestream = ui.switch("WebRTC remoto (para simulación interactiva)", value=False)
        validation = ui.label("Configura y pulsa Validar").classes("studio-muted")
        preview = ui.code("", language="json").classes("w-full").style(
            "display:none;max-height:350px;overflow:auto;"
        )

        def _positive(item, title):
            if item.value is None or not (float(item.value) > 0):
                raise ValueError(f"{title} debe ser positivo")
            return float(item.value)

        def prepare():
            ph = _positive(physics, "Frecuencia física")
            pf = _positive(policy, "Frecuencia de política")
            if abs(ph / pf - round(ph / pf)) > 1e-8:
                raise ValueError("La frecuencia física debe ser múltiplo entero de la política")
            if float(num_envs.value or 0) < 1:
                raise ValueError("El número de entornos debe ser positivo")
            speed_x = _positive(vx, "Velocidad longitudinal")
            speed_y = _positive(vy, "Velocidad lateral")
            speed_z = _positive(wz, "Velocidad de giro")
            changes = {
                "experiment": {
                    "simulation.num_envs": int(num_envs.value),
                    "simulation.physics_hz": ph,
                    "simulation.episode_length_s": _positive(episode, "Episodio"),
                    "policy.frequency_hz": pf,
                    "agent.max_iterations": int(iterations.value),
                },
                "runtime": {
                    "scheduler.controller_hz": ph,
                    "scheduler.residual_hz": pf,
                    "controller.kp": float(kp.value),
                    "controller.kd": float(kd.value),
                    "locomotion.swing_height": float(swing.value),
                    "locomotion.period": _positive(period, "Periodo"),
                    "locomotion.duty": float(duty.value),
                },
                "scenario": {
                    "friction": _positive(friction, "Fricción"),
                    "vx_range": [-speed_x, speed_x],
                    "vy_range": [-speed_y, speed_y],
                    "wz_range": [-speed_z, speed_z],
                },
            }
            return builder.create(experiment=experiment.value, robot=robot.value,
                                  controller=controller.value, scenario=scenario.value,
                                  agent=agent.value, changes=changes)

        def validate():
            try:
                spec, cfg = prepare()
                validation.text = f"✓ Válido · {cfg['robot']['name']} / {cfg['controller']['mode']} · {spec.parent.parent.name}"
                validation.style("color:#40c39b")
                preview.content = json.dumps({
                    "experiment": cfg["experiment"]["name"],
                    "robot": cfg["robot"]["name"],
                    "controller_file": cfg["_paths"]["runtime"],
                    "robot_file": cfg["_paths"]["robot"],
                    "scenario_file": cfg["_paths"]["scenario"],
                    "agent_file": cfg["_paths"]["agent"],
                    "simulation": cfg["simulation"],
                    "policy": cfg["policy"],
                    "agent": cfg["agent"],
                    "effective_scenario": cfg["scenario"],
                }, indent=2, ensure_ascii=False)
                preview.style("display:block;max-height:350px;overflow:auto;")
                ui.notify("Validación de configuración correcta", type="positive")
            except Exception as exc:
                validation.text = "Configuración inválida"
                validation.style("color:#e06b78")
                notify_error(exc)

        def launch():
            try:
                spec, cfg = prepare()  # fresh snapshot: no stale editor values
                kind = mode.value
                if kind == "play" and int(num_envs.value) != 1:
                    # play enforces one robot and the CLI changes to one;
                    # the frozen experiment remains an immutable snapshot.
                    pass
                job_id = jobs.start(
                    kind, experiment_path=spec,
                    name=f"{cfg['robot']['name']} · {cfg['controller']['mode']} · {kind}",
                    steps=int(steps.value), iterations=int(iterations.value),
                    nominal_only=kind == "play", teleop=kind == "play",
                    livestream=bool(livestream.value),
                )
                ui.notify(f"Trabajo iniciado: {job_id}", type="positive")
                ui.navigate.to("/runs")
            except Exception as exc:
                notify_error(exc)

        with ui.row().classes("items-center gap-3"):
            ui.button("Validar configuración", icon="fact_check", on_click=validate).props("outline")
            ui.button("Iniciar trabajo", icon="play_arrow", on_click=launch).props("unelevated")
        ui.label("El inicio vuelve a validar y congela los valores actuales; los originales permanecen intactos.").classes(
            "studio-muted text-caption"
        )
