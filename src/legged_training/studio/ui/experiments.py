"""Select YAML components and explicitly override only launch options."""
from __future__ import annotations

import json

from nicegui import ui

from legged_training.studio.config_store import ConfigStore
from legged_training.studio.experiment_builder import ExperimentBuilder
from legged_training.studio.jobs import JobService
from legged_training.studio.ui.catalog import configuration_editor
from legged_training.studio.ui.layout import shell, panel_heading, notify_error


@ui.page("/experiments")
def experiments():
    shell("/experiments", "Experimentos", "Configura y ejecuta experimentos reproducibles.")
    with ui.tabs().classes("w-full") as tabs:
        launch_tab = ui.tab("Lanzar", icon="play_arrow")
        config_tab = ui.tab("Experimentos YAML", icon="description")
        agent_tab = ui.tab("Agentes RL", icon="psychology")
    with ui.tab_panels(tabs, value=launch_tab).classes("w-full"):
        with ui.tab_panel(launch_tab):
            launcher()
        with ui.tab_panel(config_tab):
            configuration_editor("experiments")
        with ui.tab_panel(agent_tab):
            configuration_editor("agents")


def launcher():
    store, builder, jobs = ConfigStore(), ExperimentBuilder(), JobService()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Componentes", "Selecciona los YAML existentes. Los originales no se modifican.")
        def selector(group, label):
            names = store.names(group)
            return ui.select(names, value=names[0] if names else None, label=label).props("outlined dense").classes("w-full")
        with ui.grid(columns=2).classes("w-full gap-3"):
            experiment = selector("experiments", "Experimento")
            robot = selector("robots", "Robot")
            controller = selector("controllers", "Controlador")
            scenario = selector("scenarios", "Escenario")
            agent = selector("agents", "Agente RL")
            mode = ui.select({"smoke":"Smoke test", "assets":"Preparar USD", "play":"Simulación nominal", "train":"Entrenar PPO"},
                             value="train", label="Operación").props("outlined dense").classes("w-full")
        with ui.row().classes("w-full items-center gap-3"):
            num_envs = ui.number("Entornos (override)", min=1, max=10000, format="%.0f").props("outlined dense")
            iterations = ui.number("Iteraciones (override)", min=1, max=1000000, format="%.0f").props("outlined dense")
            steps = ui.number("Pasos smoke", value=300, min=1, max=10000, format="%.0f").props("outlined dense")
            headless = ui.select({"yaml":"Según YAML", "headless":"Headless", "gui":"Gráfico"}, value="yaml",
                                 label="Visualización").props("outlined dense")
            livestream = ui.switch("WebRTC (play)", value=False)
        defaults = ui.label("").classes("studio-muted")
        def set_if_available(widget, value):
            if value in widget.options:
                widget.value = value
        def template_changed(_=None):
            if not experiment.value:
                return
            data = store.validate(store.read("experiments", experiment.value))
            set_if_available(robot, data.get("robot", {}).get("name"))
            set_if_available(controller, data.get("controller", {}).get("config"))
            set_if_available(scenario, data.get("scenario", {}).get("config", data.get("scenario", {}).get("name")))
            set_if_available(agent, data.get("agent", {}).get("config"))
            num_envs.value = None
            iterations.value = None
            defaults.text = f"YAML: {data.get('simulation', {}).get('num_envs', '?')} entornos · {data.get('agent', {}).get('max_iterations', '?')} iteraciones. Campos vacíos conservan el YAML."
        experiment.on_value_change(template_changed)
        template_changed()
        def reload_options():
            for group, widget in (("experiments", experiment), ("robots", robot), ("controllers", controller),
                                  ("scenarios", scenario), ("agents", agent)):
                names = store.names(group)
                widget.set_options(names, value=widget.value if widget.value in names else (names[0] if names else None))
            template_changed()
        ui.button("Actualizar catálogo", icon="refresh", on_click=reload_options).props("flat")
        def configure_mode(_=None):
            num_envs.set_visibility(mode.value == "train")
            iterations.set_visibility(mode.value == "train")
            steps.set_visibility(mode.value == "smoke")
            headless.set_visibility(mode.value == "train")
            livestream.set_visibility(mode.value == "play")
        mode.on_value_change(configure_mode)
        configure_mode()
        preview = ui.code("", language="json").classes("w-full").style("max-height:400px;overflow:auto")
        def prepare(dry=False):
            edits = {}
            if mode.value == "train":
                if num_envs.value is not None:
                    edits["simulation.num_envs"] = int(num_envs.value)
                if iterations.value is not None:
                    edits["agent.max_iterations"] = int(iterations.value)
                if headless.value != "yaml":
                    edits["simulation.headless"] = headless.value == "headless"
            elif mode.value in {"smoke", "play"}:
                edits["simulation.num_envs"] = 1
            return builder.create(experiment=experiment.value, robot=robot.value, controller=controller.value,
                                  scenario=scenario.value, agent=agent.value, changes={"experiment": edits}, preview=dry)
        def validate():
            try:
                _, cfg = prepare(True)
                preview.content = json.dumps({k:v for k,v in cfg.items() if not k.startswith("_")}, indent=2)
                ui.notify("Configuración válida", type="positive")
            except Exception as exc:
                notify_error(exc)
        def launch():
            try:
                spec, cfg = prepare()
                kind = mode.value
                identity = jobs.start(kind, experiment_path=spec,
                                      name=f"{cfg['robot']['name']} · {cfg['controller']['mode']} · {kind}",
                                      steps=int(steps.value or 300), nominal_only=kind=="play", teleop=kind=="play",
                                      livestream=kind=="play" and bool(livestream.value))
                ui.navigate.to(f"/runs?job={identity}")
            except Exception as exc:
                notify_error(exc)
        with ui.row():
            ui.button("Validar / previsualizar", icon="fact_check", on_click=validate).props("outline")
            ui.button("Iniciar", icon="play_arrow", on_click=launch)
