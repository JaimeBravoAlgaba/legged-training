"""Test robots and policies without exposing PPO training controls."""
from __future__ import annotations

import json
from pathlib import Path
from nicegui import ui
from legged_training.run_management import default_run_name, run_name
from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.drafts import ExperimentDraft
from legged_training.studio.jobs import JobService
from legged_training.studio.monitoring import training_runs, checkpoints
from legged_training.studio.ui.layout import shell, panel_heading, notify_error
from legged_training.studio.ui.job_monitor import job_monitor

SIM_KINDS = {"play", "evaluate", "smoke", "assets"}


@ui.page("/simulation")
def simulation(run: str = "", checkpoint: str = "latest", operation: str = "play", source: str = "", job: str = ""):
    shell("/simulation", "Simulación", "Prueba robots y políticas sin iniciar un entrenamiento PPO.")
    store, jobs = ConfigStore(), JobService()
    templates = store.names("experiments")
    saved = training_runs(jobs)
    source_value = source if source in {"nominal", "snapshot", "policy"} else "policy" if run in saved else "nominal"
    with ui.card().classes("studio-panel w-full gap-3"):
        panel_heading("Origen", "Una política entrenada siempre se prueba con su configuración congelada.")
        origin = ui.radio({"nominal":"Controlador nominal (recursos actuales)",
                           "snapshot":"Nominal (snapshot de entrenamiento)",
                           "policy":"Política RL (checkpoint)"}, value=source_value).props("inline")
        with ui.column().classes("w-full gap-2") as live_fields:
            template = ui.select(templates, value=next((n for n in templates if n.startswith("soberano")), templates[0] if templates else None),
                                 label="Plantilla base").props("outlined dense").classes("w-full")
            with ui.row().classes("w-full items-center gap-3"):
                robot = ui.select([], label="Robot").props("outlined dense").classes("flex-1")
                controller = ui.select([], label="Controlador nominal").props("outlined dense").classes("flex-1")
                scenario = ui.select([], label="Escenario").props("outlined dense").classes("flex-1")
            ui.label("La plantilla aporta frecuencias y límites; las selecciones no cambian sus YAML.").classes("studio-muted text-caption")
        with ui.column().classes("w-full gap-2") as snapshot_fields:
            aliases = {k:f"{run_name(v)} · {k}" for k,v in saved.items()}
            run_select = ui.select(aliases, value=run if run in saved else next(iter(aliases), None), label="Ejecución de origen").props("outlined dense use-input").classes("w-full")
            cp = ui.select(["latest"], value="latest", label="Checkpoint").props("outlined dense").classes("w-full")
            frozen = ui.label("").classes("studio-muted text-caption")
        panel_heading("Prueba", "Teleoperación, evaluación repetible, comprobación de integración o preparación del modelo.")
        op = ui.select({}, label="Operación").props("outlined dense").classes("w-full")
        with ui.row().classes("w-full items-center gap-3"):
            stream = ui.switch("Streaming WebRTC")
            episodes = ui.number("Episodios", value=32, min=1, max=10000, format="%.0f").props("outlined dense")
            envs = ui.number("Entornos", value=4, min=1, max=10000, format="%.0f").props("outlined dense")
            steps = ui.number("Pasos smoke", value=300, min=1, max=10000, format="%.0f").props("outlined dense")
            force = ui.switch("Regenerar USD")
        ui.label("Play abre Isaac Sim o WebRTC. Evaluar calcula métricas; smoke usa residuales nulos.").classes("studio-muted text-caption")
        validation = ui.label("").classes("studio-muted text-caption")
        launch_button = ui.button("Iniciar simulación", icon="play_arrow", on_click=lambda: launch())
    sync = False

    def refresh_controller():
        if not robot.value:
            controller.set_options([], value=None)
            return
        logical = store.validate(store.read("robots", robot.value)).get("name")
        options = store.shared_names("controllers")
        defaults = [n for n in options if n.startswith(str(logical)+"_") or (logical=="illustrative" and n in {"static","kinematic"})]
        choice = controller.value if controller.value in defaults else next((n for n in defaults if n.endswith("static")), defaults[0] if defaults else None)
        controller.set_options(options, value=choice)

    def template_changed():
        nonlocal sync
        if not template.value:
            return
        try:
            sync = True
            draft = ExperimentDraft(store, template.value)
            for key,widget,group in (("robot",robot,"robots"),("runtime",controller,"controllers"),("scenario",scenario,"scenarios")):
                options=store.shared_names(group)
                selected=draft.names[key]
                if selected not in options:options.append(selected)
                widget.set_options(options,value=selected)
        except Exception as exc:
            validation.text = str(exc)
        finally:
            sync = False

    def update_run(preferred="latest"):
        path = saved.get(run_select.value)
        options = ["latest"] + (checkpoints(path) if path else [])
        cp.set_options(options, value=preferred if preferred in options else "latest")
        try:
            data = json.loads((path / "experiment.json").read_text()) if path else {}
            frozen.text = "Snapshot · " + " · ".join((data["robot"]["name"], data["controller"]["mode"], data["scenario"]["name"])) if path else "Selecciona un entrenamiento."
        except (OSError, KeyError, ValueError):
            frozen.text = "Snapshot no disponible."

    def update_operation():
        selected_op = op.value
        stream.set_visibility(selected_op=="play")
        episodes.set_visibility(selected_op=="evaluate")
        envs.set_visibility(origin.value=="nominal" and selected_op in {"smoke","evaluate"})
        steps.set_visibility(selected_op=="smoke")
        force.set_visibility(selected_op=="assets")
        launch_button.text = {"play":"Iniciar simulación","evaluate":"Evaluar","smoke":"Ejecutar smoke test","assets":"Preparar USD"}.get(selected_op,"Iniciar simulación")

    def update_origin(preferred=None):
        live_fields.set_visibility(origin.value=="nominal")
        snapshot_fields.set_visibility(origin.value!="nominal")
        cp.set_visibility(origin.value=="policy")
        options = {"play":"Play · teleoperación", "evaluate":"Evaluación automática"}
        if origin.value=="nominal":
            options.update({"smoke":"Smoke test","assets":"Preparar USD"})
        choice = preferred if preferred in options else op.value if op.value in options else "play"
        op.set_options(options, value=choice)
        update_operation()

    def launch():
        try:
            kind = op.value
            if kind not in SIM_KINDS:
                raise ConfigError("Selecciona una operación de simulación")
            nominal = origin.value!="policy"
            common = dict(nominal_only=nominal, episodes=int(episodes.value or 32),
                          teleop=kind=="play", livestream=kind=="play" and bool(stream.value))
            if origin.value=="nominal":
                if not all((template.value,robot.value,controller.value,scenario.value)):
                    raise ConfigError("Selecciona plantilla, robot, controlador y escenario")
                draft = ExperimentDraft(store, template.value)
                for key, name in (("robot",robot.value),("runtime",controller.value),("scenario",scenario.value)):
                    if draft.names[key]!=name:
                        draft.select(key,name)
                spec,cfg = draft.build(mode=kind, smoke_envs=int(envs.value or 4))
                identity = jobs.start(kind, experiment_path=spec, name=default_run_name(cfg["robot"]["name"])+" · "+kind,
                    num_envs=int(envs.value or 4), steps=int(steps.value or 300), force=bool(force.value), **common)
            else:
                path = training_runs(jobs).get(run_select.value)
                if not path:
                    raise ConfigError("Selecciona una ejecución de origen")
                if not nominal and not checkpoints(path):
                    raise ConfigError("No hay checkpoints PPO en esta ejecución")
                identity = jobs.start(kind, run_path=path, checkpoint=cp.value if not nominal else "latest", name=run_name(path)+" · "+kind, **common)
            from urllib.parse import urlencode
            ui.navigate.to("/simulation?"+urlencode({"job":identity,"source":origin.value,"operation":kind,"run":run_select.value or "","checkpoint":cp.value or "latest"}))
        except Exception as exc:
            validation.text=str(exc)
            notify_error(exc)

    template.on_value_change(lambda _:template_changed())
    robot.on_value_change(lambda _:refresh_controller() if not sync else None)
    run_select.on_value_change(lambda _:update_run())
    origin.on_value_change(lambda _:update_origin())
    op.on_value_change(lambda _:update_operation())
    template_changed()
    update_run(checkpoint)
    update_origin(operation)
    job_monitor(jobs, lambda kind: kind in SIM_KINDS, selected=job)
