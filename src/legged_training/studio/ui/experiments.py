"""Dockable visual experiment editor backed by round-trip YAML drafts."""
from __future__ import annotations

import json
import math
from pathlib import Path

from nicegui import ui
import plotly.graph_objects as go

from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.drafts import ExperimentDraft, GROUPS, SELECTORS, selector
from legged_training.studio.jobs import JobService
from legged_training.studio.monitoring import training_runs, checkpoints
from legged_training.studio.ui.layout import shell, notify_error
from legged_training.studio.ui.dock import install_dock, dock_panel
from legged_training.contracts import contract_for
from legged_training.run_management import default_run_name, run_name

LABELS = {"experiment":"Experimento", "robot":"Robot", "runtime":"Controlador",
          "scenario":"Escenario", "agent":"Agente PPO"}
MODES = {"train":"Desde cero", "finetune":"Desde checkpoint (fine-tuning)"}


@ui.page("/experiments")
def experiments(experiment: str = "", from_run: str = "", checkpoint: str = "latest"):
    shell("/experiments", "Experimentos", "Diseña, valida y ejecuta configuraciones reproducibles.")
    install_dock("experiments")
    ui.add_head_html("""
    <style>
    .studio-main{padding:8px 0 0!important;gap:2px!important}
    .studio-main .studio-page-title{font-size:18px}
    .nicegui-content:has(.studio-dock){padding:8px!important;gap:8px!important}
    .exp-fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(175px,100%),1fr));gap:9px;width:100%}
    .exp-fields>*{min-width:0}
    .exp-file{width:100%;min-width:0}
    .exp-file .q-btn__content{justify-content:flex-start;flex-wrap:nowrap;overflow:hidden}
    .exp-file .block{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
    .exp-yaml{flex:1 1 0;min-height:150px;width:100%;overflow:auto}
    .exp-yaml .cm-editor{height:100%}
    </style>
    """)
    store, jobs = ConfigStore(), JobService()
    names = store.names("experiments")
    draft = None
    for candidate in ([experiment] if experiment in names else []) + names:
        try:
            draft = ExperimentDraft(store, candidate)
            break
        except (OSError, ValueError, KeyError, TypeError):
            continue
    state = {"sync":False, "raw_pending":False, "raw_key":"experiment", "tab":"Simulación", "valid":False}
    components = {}
    with ui.row().classes("w-full items-center gap-2"):
        ui.button("Nuevo desde plantilla", icon="add", on_click=lambda: save_dialog("new")).props("outline dense")
        ui.button("Duplicar / Guardar como", icon="content_copy", on_click=lambda: save_dialog("copy")).props("outline dense")
        ui.button("Guardar", icon="save", on_click=lambda: confirm_save()).props("outline dense")
        ui.button("Validar", icon="fact_check", on_click=lambda: validate_action()).props("outline dense")
        ui.button("Entrenar", icon="play_arrow", on_click=lambda: training_dialog())
        ui.button("Restablecer distribución", icon="dashboard_customize", on_click=lambda: ui.run_javascript("window.leggedDock.reset()")).props("flat dense")
        dirty_label = ui.label("").classes("studio-muted text-caption")

    with ui.element("div").classes("studio-dock") as workspace:
        ui.element("div").classes("studio-dock-layer")
        with dock_panel("catalog","Experimentos"), ui.card().classes("studio-panel w-full"):
            search = ui.input("Buscar").props("outlined dense clearable").classes("w-full")
            catalog_box = ui.column().classes("w-full gap-1")
            with ui.row().classes("w-full gap-1"):
                ui.button("Recargar",icon="refresh",on_click=lambda: guard(lambda: load(draft.names["experiment"] if draft else None))).props("flat dense")
                ui.button("Renombrar",icon="drive_file_rename_outline",on_click=lambda: save_dialog("rename")).props("flat dense")
                ui.button("Eliminar",icon="delete_outline",color="negative",on_click=lambda: delete_dialog()).props("flat dense")
            compare = ui.select(names,label="Comparar con").props("outlined dense use-input").classes("w-full")
            ui.button("Ver diferencias",icon="compare_arrows",on_click=lambda: compare_dialog()).props("outline dense")
        with dock_panel("components","Componentes"), ui.card().classes("studio-panel w-full"):
            with ui.element("div").classes("exp-fields"):
                for key in SELECTORS:
                    with ui.column().classes("gap-1 w-full"):
                        components[key] = ui.select(store.shared_names(GROUPS[key]),label=LABELS[key]).props("outlined dense use-input").classes("w-full")
                        ui.button("Ver YAML",icon="code",on_click=lambda k=key: choose_raw(k)).props("flat dense size=sm")
        with dock_panel("parameters","Parámetros del experimento"), ui.card().classes("studio-panel w-full"):
            tabs = ui.tabs().props("dense outside-arrows mobile-arrows").classes("w-full")
            categories=("Simulación","Robot","Controlador","Política","Comandos","Rewards","PPO","Terminación")
            with tabs:
                tab_items={name:ui.tab(name) for name in categories}
            param_box=ui.column().classes("w-full gap-2")
        with dock_panel("summary","Resumen y validación"), ui.card().classes("studio-panel w-full"):
            validation = ui.label("Borrador pendiente de validar").classes("studio-muted")
            summary_box=ui.column().classes("w-full gap-1")
            ui.button("Validar configuración",icon="fact_check",on_click=lambda: validate_action()).props("outline dense")
        with dock_panel("yaml","YAML del borrador"), ui.card().classes("studio-panel w-full").style("gap:6px"):
            raw_select=ui.select(LABELS,value="experiment",label="Archivo").props("outlined dense").classes("w-full")
            raw_status=ui.label("Cambios visuales reflejados aquí").classes("studio-muted text-caption")
            with ui.row().classes("w-full gap-1"):
                ui.button("Aplicar YAML",icon="check",on_click=lambda: apply_raw()).props("outline dense")
                ui.button("Descartar edición",icon="undo",on_click=lambda: refresh_raw()).props("flat dense")
            raw=ui.codemirror("",language="yaml").classes("exp-yaml").style("height:100%")

    def browser_dirty():
        flag=bool((draft and draft.dirty) or state["raw_pending"])
        dirty_label.text="● Cambios sin guardar" if flag else "Sin cambios"
        ui.run_javascript("window.studioExperimentDirty="+("true" if flag else "false")+";"
            "if(!window.studioExperimentGuard){window.studioExperimentGuard=true;"
            "window.addEventListener('beforeunload',e=>{if(window.studioExperimentDirty){e.preventDefault();e.returnValue='';}});}")

    def guard(action):
        if not ((draft and draft.dirty) or state["raw_pending"]):
            action();return
        with ui.dialog() as dialog, ui.card():
            ui.label("Hay cambios sin guardar. ¿Descartar y continuar?")
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Descartar",color="negative",on_click=lambda:(dialog.close(),action()))
        dialog.open()

    def ensure_raw():
        if state["raw_pending"]:
            raise ConfigError("Aplica o descarta primero la edición YAML pendiente")

    def refresh_catalog():
        catalog_box.clear()
        with catalog_box:
            for name in store.names("experiments"):
                if str(search.value or "").lower() not in name.lower():
                    continue
                try:
                    data=store.validate(store.read("experiments",name))
                    detail=f"{data.get('robot',{}).get('name','?')} · {data.get('controller',{}).get('mode','?')}"
                except Exception:
                    detail="YAML inválido"
                with ui.column().classes("w-full gap-0"):
                    ui.button(name,icon="science",on_click=lambda n=name:guard(lambda:load(n)) if not draft or n!=draft.names["experiment"] else None).props("flat dense align=left").classes("exp-file"+(" text-primary" if draft and name==draft.names["experiment"] else ""))
                    ui.label(detail).classes("studio-muted text-caption").style("padding-left:28px")
        available=store.names("experiments")
        compare.set_options(available,value=compare.value if compare.value in available else None)

    def load(name):
        nonlocal draft
        with workspace:
            try:
                draft=ExperimentDraft(store,name or store.names("experiments")[0])
                state.update(raw_pending=False,valid=False)
                sync_all()
            except Exception as exc: notify_error(exc)

    def refresh_raw():
        state["sync"]=True
        try:
            raw.value=draft.documents()["experiment"] if draft and state["raw_key"]=="experiment" else (draft.texts[state["raw_key"]] if draft else "")
            raw_select.value=state["raw_key"]
            state["raw_pending"]=False
            raw_status.text="YAML del borrador · aplica las ediciones manuales"
        finally:
            state["sync"]=False
        browser_dirty()

    def choose_raw(key):
        try:
            ensure_raw()
            state["raw_key"]=key
            refresh_raw()
        except Exception as exc:
            state["sync"]=True
            raw_select.value=state["raw_key"]
            state["sync"]=False
            notify_error(exc)

    def raw_changed(_):
        if not state["sync"]:
            state["raw_pending"]=True
            raw_status.text="Edición YAML pendiente de aplicar"
            browser_dirty()

    def apply_raw():
        try:
            if not draft:return
            key=state["raw_key"]
            value=str(raw.value)
            data=store.validate(value)
            if key=="experiment":
                # Component selectors are edited via the component panel, not
                # arbitrary paths pasted into the experiment document.
                expected=draft.documents()["experiment"]
                parsed=store.validate(expected)
                for section in ("robot","controller","scenario"):
                    if data.get(section)!=parsed.get(section):
                        raise ConfigError("Cambia los componentes desde el panel Componentes; edita sus parámetros en su YAML")
                if data.get("agent",{}).get("config")!=parsed["agent"]["config"]:
                    raise ConfigError("Selecciona el agente desde Componentes")
            before=draft.texts[key]
            draft.texts[key]=value
            try:
                draft.documents()
            except Exception:
                draft.texts[key]=before
                raise
            state["raw_pending"]=False
            state["valid"]=False
            refresh_raw()
            render_fields()
            update_summary()
            ui.notify("YAML aplicado al borrador",type="positive")
        except Exception as exc:notify_error(exc)

    def sync_all():
        state["sync"]=True
        try:
            for key,widget in components.items():
                options=store.shared_names(GROUPS[key])
                selected=draft.names[key] if draft else None
                if selected and selected not in options:options.append(selected)
                widget.set_options(options,value=selected)
        finally:state["sync"]=False
        refresh_catalog();refresh_raw();render_fields();update_summary()

    def changed_component(key,value):
        if state["sync"] or not draft:return
        try:
            ensure_raw()
            if value==draft.names[key]:return
            def apply():
                draft.select(key,value)
                state["valid"]=False
                sync_all()
            if draft.texts[key]!=draft.original[key]:
                with ui.dialog() as dialog, ui.card():
                    ui.label("Cambiar componente descarta sus modificaciones de borrador.")
                    ui.button("Cancelar",on_click=lambda:(dialog.close(),sync_all())).props("flat")
                    ui.button("Cambiar",on_click=lambda:(dialog.close(),apply()))
                dialog.open()
            else:apply()
        except Exception as exc:
            notify_error(exc)
            state["sync"]=True
            components[key].value=draft.names[key]
            state["sync"]=False

    def set_value(key,path,value,widget=None):
        try:
            ensure_raw()
            draft.patch(key,{path:value})
            state["valid"]=False
            refresh_raw()
            update_summary()
        except Exception as exc:
            notify_error(exc)
            if widget is not None:
                state["sync"]=True
                widget.value=ConfigStore.get_nested(draft.data(key),path)
                state["sync"]=False

    def field(key,path,label,kind=None,minimum=None):
        value=ConfigStore.get_nested(draft.data(key),path)
        if value is None:return
        if isinstance(value,bool):
            widget=ui.switch(label,value=value)
            widget.on_value_change(lambda e:set_value(key,path,bool(e.value),widget) if not state["sync"] else None)
        elif isinstance(value,(int,float)):
            integer=kind=="int" or (kind is None and type(value) is int)
            widget=ui.number(label,value=value,min=minimum,format="%.0f" if integer else "%.8g").props("outlined dense").classes("w-full")
            def numeric(e):
                if state["sync"] or e.value is None:return
                set_value(key,path,int(e.value) if integer else float(e.value),widget)
            widget.on_value_change(numeric)
        elif isinstance(value,list):
            widget=ui.input(label,value=json.dumps(value)).props("outlined dense").classes("w-full")
            def apply_list():
                try:
                    result=json.loads(widget.value)
                    if not isinstance(result,list):raise ValueError("Introduce una lista JSON")
                    set_value(key,path,result)
                except Exception as exc:notify_error(exc)
            widget.on("blur",lambda:apply_list())
            widget.on("keydown.enter",lambda:apply_list())
        elif isinstance(value,str):
            widget=ui.input(label,value=value).props("outlined dense").classes("w-full")
            widget.on("blur",lambda:set_value(key,path,str(widget.value)) if not state["sync"] else None)
        else:return

    def fields(key,items):
        with ui.element("div").classes("exp-fields"):
            for path,label,*kind in items:
                field(key,path,label,*kind)

    def reward_chart():
        data=draft.data("experiment")["rewards"]
        sigmas=data.get("sigmas",{})
        if not sigmas:return
        fig=go.Figure()
        for key,s in sigmas.items():
            try:
                s=float(s);w=float(data[key])
                if s<=0:continue
                x=[i*3*s/100 for i in range(101)]
                fig.add_scatter(x=x,y=[w*math.exp(-(e/s)**2) for e in x],name=key,mode="lines")
            except (TypeError,ValueError):continue
        fig.update_layout(template="plotly_dark",height=220,margin=dict(l=40,r=10,t=12,b=38),
            xaxis_title="Magnitud del error (unidad de cada término)",legend=dict(orientation="h",y=-.3))
        ui.plotly(fig).classes("w-full")
        ui.label("V2: recompensa instantánea antes de multiplicar por dt; ejes con unidades diferentes.").classes("studio-muted text-caption")

    def render_fields():
        param_box.clear()
        if not draft:return
        category=state["tab"]
        with param_box:
            if category=="Simulación":
                fields("experiment",[("simulation.num_envs","Entornos","int"),("simulation.physics_hz","Física (Hz)","float"),
                    ("policy.frequency_hz","Política (Hz)","float"),("simulation.episode_length_s","Episodio (s)","float"),
                    ("experiment.seed","Seed","int"),("agent.max_iterations","Iteraciones","int"),
                    ("simulation.device","Dispositivo"),("simulation.headless","Headless")])
            elif category=="Robot":
                fields("robot",[("base_height_m","Altura inicial (m)","float"),("foot_radius_m","Radio pie (m)","float"),
                    ("effort_limit_nm","Límite de par (Nm)","float"),("description_repo","Repositorio")])
            elif category=="Controlador":
                fields("runtime",[("controller.kp","Kp","float"),("controller.kd","Kd","float"),
                    ("locomotion.base_height","Altura base (m)","float"),("locomotion.period","Periodo marcha (s)","float"),
                    ("locomotion.duty","Duty factor","float"),("locomotion.swing_height","Swing (m)","float"),
                    ("locomotion.stance_controller.mass_kg","Masa (kg)","float"),("locomotion.contact_feedback","Feedback contactos"),
                    ("locomotion.pause_when_idle","Pausa en reposo"),("scheduler.controller_hz","Controller Hz","float"),
                    ("scheduler.estimator_hz","Estimator Hz","float"),("scheduler.locomotion_hz","Locomotion Hz","float"),
                    ("scheduler.residual_hz","Residual Hz","float")])
            elif category=="Política":
                fields("experiment",[("policy.action_scale_rad","Escala residual (rad)","float"),("policy.action_scale_rad_s","Escala velocidad (rad/s)","float"),("policy.frequency_hz","Frecuencia (Hz)","float")])
                fields("runtime",[("safety.residual_max_q","Límite residual (rad)","float"),("safety.residual_max_dq","Límite velocidad (rad/s)","float")])
                try:
                    contract=contract_for(draft.data("experiment"))
                    ui.label(f"V{contract['version']} · {contract['total_dim']} observaciones · {contract['action_dim']} acciones")
                    with ui.expansion("Contrato de observaciones").classes("w-full"):
                        for item in contract["fields"]:ui.label(f"{item['name']} · {item['size']}").classes("text-caption")
                except Exception as exc:ui.label(str(exc))
            elif category=="Comandos":
                fields("scenario",[("vx_range","vx [min,max] m/s"),("vy_range","vy [min,max] m/s"),("wz_range","wz [min,max] rad/s"),
                    ("resample_s","Remuestreo (s)","float"),("friction","Fricción","float"),("contact_force_threshold_n","Contacto (N)","float")])
                mix=draft.data("scenario").get("command_mixture")
                if mix is not None:
                    ui.label("Distribución de comandos · probabilidades de 0 a 1").classes("text-weight-medium")
                    fields("scenario",[(f"command_mixture.{k}",label,"float") for k,label in
                        [("combined","Combinados"),("longitudinal","Longitudinal"),("lateral","Lateral"),("rotation","Rotación"),("stand","Stand")]])
                else:ui.label("Muestreo combinado uniforme. Selecciona flat_ground_mixed para utilizar una mezcla.").classes("studio-muted")
            elif category=="Rewards":
                data=draft.data("experiment")["rewards"]
                for k,v in data.items():
                    if k=="sigmas":continue
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.label(k).classes("flex-1 text-caption").style("min-width:0;overflow-wrap:anywhere")
                        with ui.element("div").classes("w-28 min-w-0"):
                            field("experiment",f"rewards.{k}","Peso","float")
                        if k in data.get("sigmas",{}):
                            with ui.element("div").classes("w-28 min-w-0"):
                                field("experiment",f"rewards.sigmas.{k}","Sigma","float")
                ui.label("Peso cero desactiva el término.").classes("studio-muted text-caption")
                ui.button("Visualizar curvas",icon="show_chart",on_click=lambda:show_rewards()).props("outline dense")
            elif category=="PPO":
                fields("agent",[("num_steps_per_env","Steps per env","int"),("save_interval","Save interval","int"),
                    ("policy.actor_hidden_dims","Actor hidden dims"),("policy.critic_hidden_dims","Critic hidden dims"),
                    ("policy.activation","Activación"),("policy.init_noise_std","Noise std","float"),
                    ("policy.actor_obs_normalization","Normalizar actor"),("policy.critic_obs_normalization","Normalizar crítico"),
                    ("algorithm.num_learning_epochs","Learning epochs","int"),("algorithm.num_mini_batches","Minibatches","int"),
                    ("algorithm.learning_rate","Learning rate","float"),("algorithm.schedule","Schedule"),
                    ("algorithm.gamma","Gamma","float"),("algorithm.lam","Lambda","float"),
                    ("algorithm.desired_kl","Desired KL","float"),("algorithm.entropy_coef","Entropy coef","float"),
                    ("algorithm.clip_param","Clip","float"),("algorithm.value_loss_coef","Value loss coef","float"),
                    ("algorithm.max_grad_norm","Max grad norm","float"),("algorithm.use_clipped_value_loss","Clipped value loss")])
            elif category=="Terminación":
                fields("experiment",[("termination.min_height_m","Altura mínima (m)","float"),("termination.max_tilt_rad","Inclinación máxima (rad)","float")])

    def show_rewards():
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:800px"):
            reward_chart();ui.button("Cerrar",on_click=dialog.close)
        dialog.open()

    def update_summary():
        summary_box.clear()
        validation.text="Configuración validada" if state["valid"] else "Borrador pendiente de validar"
        if not draft:return
        with summary_box:
            try:
                cfg=draft.data("experiment")
                ui.label(f"{draft.data('robot')['name']} · {draft.data('runtime')['locomotion']['control_mode']} · {draft.data('scenario')['name']}").classes("text-weight-medium")
                for label,value in draft.summary().items():
                    with ui.row().classes("w-full justify-between items-center no-wrap gap-1"):
                        ui.label(label).classes("studio-muted text-caption")
                        ui.label(f"{value:,}" if isinstance(value,(float,int)) else str(value)).classes("text-caption text-weight-medium")
                mix=draft.data("scenario").get("command_mixture")
                if mix is not None:
                    total=sum(float(v) for v in mix.values())
                    ui.label(f"Probabilidades: {total*100:.2f} %").classes("text-positive" if abs(total-1)<1e-6 else "text-negative")
                tilt=float(cfg["termination"]["max_tilt_rad"])
                ui.label(f"Límite de inclinación: {math.degrees(tilt):.1f}°").classes("studio-muted text-caption")
                if mix:
                    for label,value in mix.items():
                        with ui.row().classes("w-full items-center no-wrap gap-1"):
                            ui.label(label).classes("text-caption").style("width:85px;overflow:hidden;text-overflow:ellipsis")
                            ui.linear_progress(value=max(0,min(1,float(value)))).classes("flex-1")
                            ui.label(f"{float(value)*100:.0f}%").classes("text-caption")
                contract=contract_for(cfg)
                dims=draft.data("agent")["policy"]["actor_hidden_dims"]
                ui.label("Actor: "+" → ".join(map(str,[contract["total_dim"],*dims,contract["action_dim"]]))).classes("studio-muted text-caption")
                native=draft.data("runtime")
                physics=float(cfg["simulation"]["physics_hz"]);policy=float(cfg["policy"]["frequency_hz"])
                if abs(physics/policy-round(physics/policy))>1e-8 or abs(float(native["scheduler"]["controller_hz"])-physics)>1e-8 or abs(float(native["scheduler"]["residual_hz"])-policy)>1e-8:
                    ui.label("Frecuencias de simulación y runtime incompatibles").classes("text-negative text-caption")
                if float(cfg["policy"]["action_scale_rad"])>float(native["safety"]["residual_max_q"]):
                    ui.label("La escala supera el límite residual del runtime").classes("text-negative text-caption")
                if float(cfg["policy"].get("action_scale_rad_s",0))>float(native["safety"].get("residual_max_dq",0)):
                    ui.label("La escala de velocidad supera el límite del runtime").classes("text-negative text-caption")
            except Exception as exc:ui.label(str(exc)).classes("text-negative text-caption")
        browser_dirty()

    def validate(show=True):
        ensure_raw()
        if not draft:
            raise ConfigError("Selecciona un experimento")
        draft.build(preview=True)
        state["valid"]=True
        update_summary()
        if show:
            ui.notify("Configuración válida",type="positive")

    def validate_action():
        try:validate()
        except Exception as exc:state["valid"]=False;validation.text=str(exc);notify_error(exc)

    def training_dialog():
        try:
            validate(False)
            runs={n:f"{run_name(p)} · {n}" for n,p in training_runs(jobs).items() if checkpoints(p)}
            with ui.dialog() as dialog, ui.card().classes("w-full").style("max-width:640px"):
                ui.label("Nuevo entrenamiento PPO").classes("text-h6")
                ui.label(draft.names["experiment"]).classes("studio-muted")
                display=ui.input("Nombre de la ejecución",value=default_run_name(draft.data("robot")["name"])).props("outlined dense").classes("w-full")
                mode=ui.radio(MODES,value="finetune" if from_run in runs else "train")
                with ui.column().classes("w-full") as source_fields:
                    source=ui.select(runs,value=from_run if from_run in runs else next(iter(runs),None),label="Entrenamiento de origen").props("outlined dense use-input").classes("w-full")
                    cp=ui.select(["latest"],value="latest",label="Checkpoint").props("outlined dense").classes("w-full")
                    ui.label("Se inicia un nuevo run sin recuperar el optimizador ni la numeración.").classes("studio-muted text-caption")
                def update_source(preferred="latest"):
                    path=training_runs(jobs).get(source.value)
                    options=["latest"]+(checkpoints(path) if path else [])
                    cp.set_options(options,value=preferred if preferred in options else "latest")
                def update_mode():
                    source_fields.set_visibility(mode.value=="finetune")
                source.on_value_change(lambda _:update_source())
                mode.on_value_change(lambda _:update_mode())
                update_source(checkpoint)
                update_mode()
                ui.label("Se congelará la configuración actual, incluidos los cambios del borrador. Guardar el experimento no es obligatorio.").classes("studio-muted text-caption")
                def launch():
                    try:
                        validate(False)
                        m=mode.value
                        path=training_runs(jobs).get(source.value) if m=="finetune" else None
                        if m=="finetune":
                            if path is None:raise ConfigError("Selecciona un entrenamiento de origen")
                            draft.check_finetune(path)
                        spec,cfg=draft.build(mode=m)
                        name=str(display.value or "").strip() or default_run_name(cfg["robot"]["name"])
                        identity=jobs.start(m,experiment_path=spec,name=name,run_name=name,from_run=path,checkpoint=cp.value or "latest")
                        dialog.close()
                        ui.run_javascript("window.studioExperimentDirty=false")
                        ui.navigate.to(f"/runs?job={identity}")
                    except Exception as exc:notify_error(exc)
                with ui.row().classes("w-full justify-end"):
                    ui.button("Cancelar",on_click=dialog.close).props("flat")
                    ui.button("Iniciar entrenamiento",icon="play_arrow",on_click=launch)
            dialog.open()
        except Exception as exc:notify_error(exc)

    def confirm_save():
        if not draft:return
        with ui.dialog() as dialog,ui.card():
            ui.label("Guardar los cambios del experimento").classes("text-weight-medium")
            ui.label("Los cambios de componentes se guardan de forma privada para este experimento por defecto.").classes("studio-muted text-caption")
            shared=ui.checkbox("Actualizar también los componentes compartidos",value=False)
            ui.label("La actualización compartida afecta a otros experimentos que utilicen esos YAML.").classes("text-warning text-caption")
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            def save():
                try:
                    ensure_raw();name=draft.save(shared=bool(shared.value));dialog.close();load(name)
                except Exception as exc:notify_error(exc)
            ui.button("Guardar",on_click=save)
        dialog.open()

    def save_dialog(kind):
        if not draft:return
        with ui.dialog() as dialog,ui.card():
            ui.label("Crear una variante independiente" if kind!="rename" else "Renombrar el experimento (sin eliminar componentes compartidos)")
            target=ui.input("Nombre",value=draft.names["experiment"]+"_copy").props("outlined dense")
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            def save():
                try:
                    ensure_raw();old=draft.names["experiment"]
                    name=draft.save(str(target.value))
                    if kind=="rename":store.remove_experiment(old)
                    dialog.close();load(name)
                except Exception as exc:notify_error(exc)
            ui.button("Confirmar",on_click=save)
        dialog.open()

    def delete_dialog():
        if not draft:return
        with ui.dialog() as dialog,ui.card():
            ui.label(f"¿Eliminar {draft.names['experiment']}.yaml? Se eliminarán solo sus componentes privados sin otras referencias. Los recursos compartidos y runs se conservan.")
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            def remove():
                try:
                    if len(store.names("experiments"))<=1:raise ConfigError("Conserva al menos una plantilla")
                    store.remove_experiment(draft.names["experiment"]);dialog.close();load(None)
                except Exception as exc:notify_error(exc)
            ui.button("Eliminar",color="negative",on_click=remove)
        dialog.open()

    def compare_dialog():
        try:
            ensure_raw()
            if not compare.value:raise ConfigError("Selecciona otro experimento")
            rows=draft.compare(ExperimentDraft(store,compare.value))
            with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:1000px;max-height:85vh;overflow:auto"):
                ui.label(f"Diferencias: {draft.names['experiment']} ↔ {compare.value}")
                ui.table(columns=[{"name":"key","label":"Parámetro","field":"key"},
                    {"name":"a","label":"Borrador","field":"a"},{"name":"b","label":"Comparado","field":"b"}],
                    rows=[{"key":k,"a":json.dumps(a),"b":json.dumps(b)} for k,a,b in rows],row_key="key",pagination=20).classes("w-full")
                ui.button("Cerrar",on_click=dialog.close)
            dialog.open()
        except Exception as exc:notify_error(exc)

    for key,widget in components.items():
        widget.on_value_change(lambda e,k=key:changed_component(k,e.value))
    raw_select.on_value_change(lambda e:choose_raw(e.value) if not state["sync"] else None)
    raw.on_value_change(raw_changed)
    search.on_value_change(lambda _:refresh_catalog())
    def tab_changed(e):
        state["tab"]=e.value if isinstance(e.value,str) else getattr(e.value,"name","Simulación")
        render_fields()
    tabs.on_value_change(tab_changed)
    # All explicit validation buttons use the same exception-safe action.
    sync_all()
    ui.timer(.2,lambda:ui.run_javascript("window.leggedDock.init()"),once=True)
    if from_run:
        ui.label("Origen de fine-tuning preseleccionado. Ajusta los parámetros y pulsa Entrenar.").classes("studio-muted text-caption")
