"""A dockable workspace of independent training recipes, not component editors."""
from __future__ import annotations

import copy
import json
import uuid
from urllib.parse import urlencode

from nicegui import ui

from legged_training.contracts import contract_for
from legged_training.run_management import default_run_name, run_name
from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.drafts import ExperimentDraft, GROUPS, SELECTORS
from legged_training.studio.jobs import JobService
from legged_training.studio.monitoring import training_runs, checkpoints
from legged_training.studio.ui.layout import shell, notify_error
from legged_training.studio.ui.dock import install_dock

INGREDIENTS = {
    "robot": ("Robot", "precision_manufacturing", "/robots"),
    "runtime": ("Controlador", "tune", "/controllers"),
    "scenario": ("Escenario", "terrain", "/environments"),
    "agent": ("Agente PPO", "layers", "/agents"),
}
BASIC = [
    ("simulation.num_envs", "Entornos", True, 1),
    ("agent.max_iterations", "Iteraciones", True, 1),
    ("experiment.seed", "Seed", True, 0),
    ("policy.action_scale_rad", "Δq (rad)", False, 0),
    ("policy.action_scale_rad_s", "Δdq (rad/s)", False, 0),
    ("policy.frequency_hz", "Política (Hz)", False, 0),
]
ADVANCED = [
    ("simulation.physics_hz", "Física (Hz)", False, 0),
    ("simulation.episode_length_s", "Episodio (s)", False, 0),
    ("termination.min_height_m", "Altura mínima (m)", False, 0),
    ("termination.max_tilt_rad", "Inclinación máxima (rad)", False, 0),
]


def ingredient_detail(draft, key):
    data = draft.data(key)
    if key == "robot":
        return f"{data.get('asset_format','URDF').upper()} · {data.get('effort_limit_nm','?')} Nm máx."
    if key == "runtime":
        loc, ctl = data.get("locomotion",{}), data.get("controller",{})
        return f"{loc.get('control_mode','?')} · {ctl.get('mode','?')} · {loc.get('period','?')} s"
    if key == "scenario":
        mix = data.get("command_mixture")
        return f"{'Comandos mixtos' if mix else 'Comandos uniformes'} · μ {data.get('friction','?')}"
    policy, algorithm = data.get("policy",{}), data.get("algorithm",{})
    return "MLP " + "→".join(map(str,policy.get("actor_hidden_dims",[]))) + f" · LR {algorithm.get('learning_rate','?')}"


def clone_draft(draft):
    result = copy.copy(draft)
    for key in ("names","original","texts","baseline","baseline_names"):
        setattr(result,key,dict(getattr(draft,key)))
    return result


@ui.page("/experiments")
def experiments(experiment: str = "", from_run: str = "", checkpoint: str = "latest"):
    shell("/experiments", "Experimentos", "Compón recetas de entrenamiento con recursos reutilizables.")
    install_dock("recipes")
    ui.add_head_html("""
<style>
.studio-main{padding:8px 0 0!important;gap:2px!important}
.studio-main .studio-page-title{font-size:20px}
.nicegui-content:has(.studio-dock){padding:10px!important;gap:9px!important}
.recipe-panel{background:#141b26}
.recipe-panel .studio-dock-header{flex:0 0 auto;min-height:48px;background:#19212e}
.recipe-panel .studio-dock-handle{flex:0 0 auto;width:20px}
.recipe-name{flex:1;min-width:0}
.recipe-name input{font-size:13px;font-weight:600}
.recipe-panel>.recipe-body{
  display:flex;flex-direction:column;flex-wrap:nowrap;align-items:stretch;
  flex:1 1 0!important;min-height:0!important;min-width:0;
  overflow-y:auto!important;overflow-x:hidden!important;
  overscroll-behavior-y:contain;scrollbar-gutter:stable;
  padding:12px!important;gap:12px;background:#141b26!important
}
.recipe-panel>.recipe-body>*{flex-shrink:0;max-width:100%}
.recipe-panel>.recipe-body .recipe-advanced{flex-shrink:0;min-height:0}
.recipe-panel>.recipe-footer{flex:0 0 auto;min-width:0}
.recipe-panel>.studio-dock-header{flex-shrink:0}
.recipe-section{font-size:12px;letter-spacing:.55px;font-weight:600;color:#cbd5e4}
.recipe-ingredients,.recipe-fields{display:grid;gap:8px;width:100%;min-width:0}
.recipe-ingredients{grid-template-columns:repeat(2,minmax(0,1fr))}
.recipe-fields{grid-template-columns:repeat(3,minmax(0,1fr))}
.recipe-ingredient{border:1px solid #354154;border-radius:8px;padding:9px;background:#192230;min-width:0;gap:3px}
.recipe-ingredient .q-field__native,.recipe-ingredient .q-field__input{font-size:12px;font-weight:600}
.recipe-ingredient .q-field__control{min-height:33px}
.recipe-detail{font-size:11px;line-height:1.4;overflow-wrap:anywhere;min-height:30px}
.recipe-different{outline:1px solid #ba94f1;outline-offset:-1px;border-radius:6px;background:#55416b32}
.recipe-advanced{border:1px solid #354154;border-radius:7px;overflow:hidden}
.recipe-footer{padding:9px 12px;border-top:1px solid #303947;background:#19212e}
.recipe-footer .q-btn{min-width:0}
.recipe-error{font-size:11px;white-space:pre-wrap;overflow-wrap:anywhere}
@container (max-width:390px){
 .recipe-fields{grid-template-columns:repeat(2,minmax(0,1fr))}
 .recipe-ingredients{grid-template-columns:1fr}
}
@container (min-width:820px){
 .recipe-ingredients{grid-template-columns:repeat(4,minmax(0,1fr))}
 .recipe-fields{grid-template-columns:repeat(6,minmax(0,1fr))}
}
</style>
""")
    store,jobs=ConfigStore(),JobService()
    cards={}
    state={"restoring":True}
    storage="legged-studio-open-recipes-v1"

    def dirty(card):
        return card["saved"] is None or card["name"].value!=card["saved"] or card["draft"].dirty

    def persist():
        if state["restoring"]:
            return
        saved=[{"id":key,"name":card["saved"]} for key,card in cards.items() if card["saved"]]
        ui.run_javascript(f"localStorage.setItem({json.dumps(storage)},{json.dumps(json.dumps(saved))});")
        flag=any(dirty(card) for card in cards.values())
        ui.run_javascript("window.studioRecipeStorageKey="+json.dumps(storage)+";"
            "window.studioExperimentDirty="+("true" if flag else "false")+";"
            "if(!window.studioExperimentGuard){window.studioExperimentGuard=true;"
            "window.addEventListener('beforeunload',e=>{"
            "const cards=[...document.querySelectorAll('.recipe-panel[data-recipe-saved]')];"
            "const saved=cards.filter(el=>el.dataset.recipeSaved).map(el=>({id:el.dataset.dockKey,name:el.dataset.recipeSaved}));"
            "if(document.querySelector('.studio-dock'))localStorage.setItem(window.studioRecipeStorageKey,JSON.stringify(saved));"
            "if(window.studioExperimentDirty){e.preventDefault();e.returnValue='';}});}")

    def update_comparison():
        if not cards:return
        base=next(iter(cards.values()))
        enabled=compare.value and len(cards)>1
        for card in cards.values():
            for key,element in card["highlights"].items():
                different=False
                if enabled and card is not base:
                    if key in INGREDIENTS:
                        different=(card["draft"].names[key]!=base["draft"].names[key] or
                                   card["draft"].data(key)!=base["draft"].data(key))
                    else:
                        different=ConfigStore.get_nested(card["draft"].data("experiment"),key)!=ConfigStore.get_nested(base["draft"].data("experiment"),key)
                element.classes(add="recipe-different" if different else "",remove="" if different else "recipe-different")

    def update(card):
        changed=dirty(card)
        card["panel"].props(f'data-recipe-saved="{card["saved"] or ""}"')
        card["status"].text="Sin guardar" if changed else "Guardado"
        card["status"].props("color=orange-8" if changed else "color=grey-8")
        card["error"].text=""
        persist()
        update_comparison()

    def error(card,exc):
        card["error"].text=str(exc)
        notify_error(exc)

    def name_for(card):
        name=str(card["name"].value or "").strip()
        store.path("experiments",name,must_exist=False)
        if any(other is not card and str(other["name"].value or "").strip()==name for other in cards.values()):
            raise ConfigError("Ya hay otra receta abierta con ese nombre")
        if name!=card["saved"] and name in store.names("experiments"):
            raise ConfigError("Ya existe un experimento con ese nombre")
        return name

    def check_sources(card):
        draft=card["draft"]
        for path,widget,integer in card["numbers"]:
            value=widget.value
            if value is None or (integer and float(value)!=int(value)):
                raise ConfigError(f"Valor inválido: {path}")
        for key in SELECTORS:
            # An unsaved copy can retain a private ingredient whose original recipe was renamed.
            if card["saved"] is None and draft.names[key]==f"{draft.names['experiment']}_{key}" and draft.names[key] not in store.names(GROUPS[key]):
                continue
            if store.read(GROUPS[key],draft.names[key])!=draft.original[key]:
                raise ConfigError(f"{draft.names[key]} cambió en Recursos. Usa Recargar componentes en el menú de la receta.")
        if card["saved"] and store.read("experiments",card["saved"])!=draft.original["experiment"]:
            raise ConfigError("El experimento cambió fuera de este panel. Ciérralo y vuelve a abrirlo.")

    def save(card):
        try:
            name=name_for(card)
            check_sources(card)
            draft=card["draft"]
            old=card["saved"]
            if old==name:
                draft.save()
            else:
                draft.save(name)
                if old:
                    store.remove_experiment(old)
            card["saved"]=name
            card["draft"]=ExperimentDraft(store,name)
            card["name"].value=name
            render_body(card)
            update(card)
            ui.notify(f"{name} guardado",type="positive")
            return True
        except Exception as exc:
            error(card,exc)
            return False

    def save_all():
        for card in list(cards.values()):
            if dirty(card) and not save(card):
                break

    def close(card, *, delete=False):
        def remove():
            try:
                if delete and card["saved"]:
                    if store.read("experiments",card["saved"])!=card["draft"].original["experiment"]:
                        raise ConfigError("El experimento cambió fuera de Studio")
                    if len(store.names("experiments"))<=1:
                        raise ConfigError("Conserva al menos una plantilla")
                    store.remove_experiment(card["saved"])
                cards.pop(card["id"],None)
                card["panel"].delete()
                ui.run_javascript(f"window.leggedDock.forget({json.dumps(card['id'])})")
                persist()
                update_comparison()
            except Exception as exc:
                error(card,exc)
        if delete or dirty(card):
            with ui.dialog() as dialog,ui.card():
                ui.label("¿Eliminar la receta guardada? No se borran ejecuciones." if delete else "¿Cerrar y descartar los cambios sin guardar?")
                ui.button("Cancelar",on_click=dialog.close).props("flat")
                ui.button("Eliminar" if delete else "Descartar",color="negative",on_click=lambda:(dialog.close(),remove()))
            dialog.open()
        else:
            remove()

    def fresh_name(stem):
        taken=set(store.names("experiments"))|{str(x["name"].value) for x in cards.values()}
        if stem not in taken:return stem
        i=2
        while f"{stem}_{i}" in taken:i+=1
        return f"{stem}_{i}"

    def open_recipe(name, identity=None):
        if not name:return
        if any(card["saved"]==name for card in cards.values()):
            ui.notify("La receta ya está abierta")
            return
        try:
            add_card(ExperimentDraft(store,name),name,saved=name,identity=identity)
        except Exception as exc:
            notify_error(exc)

    def open_dialog(new=False):
        names=store.names("experiments")
        if not names:
            ui.notify("No hay plantillas disponibles",type="warning");return
        with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:500px"):
            ui.label("Nueva receta desde plantilla" if new else "Abrir experimentos").classes("text-h6")
            choice=ui.select(names,value=names[0] if new else [],multiple=not new,label="Plantilla" if new else "Experimentos").props("outlined dense use-input").classes("w-full")
            def apply():
                try:
                    if new:
                        if not choice.value:raise ConfigError("Selecciona una plantilla")
                        add_card(ExperimentDraft(store,choice.value),fresh_name("nuevo_experimento"))
                    else:
                        for name in choice.value or []:open_recipe(name)
                    dialog.close()
                except Exception as exc:notify_error(exc)
            ui.button("Cancelar",on_click=dialog.close).props("flat")
            ui.button("Crear" if new else "Abrir",on_click=apply)
        dialog.open()

    def duplicate(card):
        add_card(clone_draft(card["draft"]),fresh_name(str(card["name"].value or "experimento")+"_copy"))

    def reload_ingredients(card):
        try:
            draft=card["draft"]
            # Keep inline scenario overrides already present in the recipe.
            for key in SELECTORS:
                current=store.read(GROUPS[key],draft.names[key])
                if current==draft.original[key]:continue
                if draft.texts[key]!=draft.original[key]:
                    raise ConfigError("El recurso tiene ajustes privados pendientes. Guarda o reabre la receta antes de recargar.")
                draft.select(key,draft.names[key])
            render_body(card);update(card)
            ui.notify("Componentes actualizados",type="positive")
        except Exception as exc:error(card,exc)

    def yaml_dialog(card):
        try:
            draft=card["draft"]
            initial=draft.documents(name=str(card["name"].value))["experiment"]
            with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:1000px"):
                ui.label("YAML de la receta").classes("text-h6")
                ui.label("Selecciona los componentes y modifica el nombre en el panel, no en el YAML.").classes("studio-muted text-caption")
                editor=ui.codemirror(initial,language="yaml").classes("w-full").style("height:60vh")
                def apply():
                    try:
                        data=store.validate(editor.value);before=store.validate(initial)
                        for section in ("robot","controller","scenario"):
                            if data.get(section)!=before.get(section):
                                raise ConfigError("Cambia los componentes desde sus tarjetas")
                        if data["agent"]["config"]!=before["agent"]["config"] or data["experiment"]["name"]!=before["experiment"]["name"]:
                            raise ConfigError("Cambia el agente y el nombre desde el panel")
                        old=draft.texts["experiment"]
                        draft.texts["experiment"]=str(editor.value)
                        try:draft.build(preview=True,recipe_name=name_for(card))
                        except Exception:
                            draft.texts["experiment"]=old
                            raise
                        dialog.close();render_body(card);update(card)
                    except Exception as exc:error(card,exc)
                ui.button("Cancelar",on_click=dialog.close).props("flat")
                ui.button("Aplicar YAML",on_click=apply)
            dialog.open()
        except Exception as exc:error(card,exc)

    def training_dialog(card):
        try:
            name=name_for(card);check_sources(card)
            card["draft"].build(preview=True,recipe_name=name)
            sources={n:f"{run_name(p)} · {n}" for n,p in training_runs(jobs).items() if checkpoints(p)}
            preferred=from_run if card["saved"]==experiment and from_run in sources else ""
            with ui.dialog() as dialog,ui.card().classes("w-full").style("max-width:640px"):
                ui.label("Nuevo entrenamiento PPO").classes("text-h6")
                ui.label(name).classes("studio-muted")
                display=ui.input("Nombre de la ejecución",value=default_run_name(card["draft"].data("robot")["name"])).props("outlined dense").classes("w-full")
                mode=ui.radio({"train":"Desde cero","finetune":"Desde checkpoint (fine-tuning)"},value="finetune" if preferred else "train")
                with ui.column().classes("w-full") as source_fields:
                    source=ui.select(sources,value=preferred or next(iter(sources),None),label="Entrenamiento de origen").props("outlined dense use-input").classes("w-full")
                    cp=ui.select(["latest"],value="latest",label="Checkpoint").props("outlined dense").classes("w-full")
                    ui.label("Nuevo run, sin recuperar el optimizador ni la numeración.").classes("studio-muted text-caption")
                def update_source(requested="latest"):
                    path=training_runs(jobs).get(source.value)
                    options=["latest"]+(checkpoints(path) if path else [])
                    cp.set_options(options,value=requested if requested in options else "latest")
                source.on_value_change(lambda _:update_source())
                mode.on_value_change(lambda _:source_fields.set_visibility(mode.value=="finetune"))
                update_source(checkpoint if preferred else "latest")
                source_fields.set_visibility(mode.value=="finetune")
                ui.label("Se congelará el borrador actual. Las demás recetas seguirán abiertas.").classes("studio-muted text-caption")
                def launch():
                    try:
                        name=name_for(card);check_sources(card)
                        m=mode.value;path=training_runs(jobs).get(source.value) if m=="finetune" else None
                        if m=="finetune":
                            if path is None or not checkpoints(path):raise ConfigError("Selecciona un run con checkpoint")
                            card["draft"].check_finetune(path)
                        spec,cfg=card["draft"].build(mode=m,recipe_name=name)
                        run_display=str(display.value or "").strip() or default_run_name(cfg["robot"]["name"])
                        identity=jobs.start(m,experiment_path=spec,name=run_display,run_name=run_display,from_run=path,checkpoint=cp.value or "latest")
                        dialog.close()
                        card["run_link"].props(f'href="/runs?job={identity}"')
                        card["run_link"].set_visibility(True)
                        ui.notify("Entrenamiento iniciado",type="positive")
                    except Exception as exc:error(card,exc)
                ui.button("Cancelar",on_click=dialog.close).props("flat")
                ui.button("Iniciar entrenamiento",icon="play_arrow",on_click=launch)
            dialog.open()
        except Exception as exc:error(card,exc)

    def heading(icon,title):
        with ui.row().classes("items-center gap-2 w-full"):
            ui.icon(icon,size="17px").classes("studio-muted")
            ui.label(title).classes("recipe-section")

    def render_body(card):
        body=card["body"];body.clear()
        card["highlights"]={}
        card["numbers"]=[]
        draft=card["draft"]
        with body:
            heading("layers","COMPONENTES")
            with ui.element("div").classes("recipe-ingredients"):
                for key,(label,icon,route) in INGREDIENTS.items():
                    with ui.column().classes("recipe-ingredient") as tile:
                        card["highlights"][key]=tile
                        with ui.row().classes("w-full items-center no-wrap gap-1"):
                            ui.icon(icon,size="17px").classes("studio-muted")
                            ui.label(label).classes("text-caption")
                            ui.space()
                            ui.button(icon="open_in_new",on_click=lambda k=key,r=route:ui.navigate.to(r+"?"+urlencode({"name":card["draft"].names[k]}),new_tab=True)).props("flat dense round size=xs").tooltip("Editar en Recursos")
                        opts=store.shared_names(GROUPS[key])
                        selected=draft.names[key]
                        if selected not in opts:opts.append(selected)
                        control=ui.select(opts,value=selected).props("dense borderless options-dense use-input").classes("w-full")
                        detail=ui.label(ingredient_detail(draft,key)).classes("studio-muted recipe-detail")
                        def change(e,k=key,w=control,d=detail):
                            if not e.value or e.value==card["draft"].names[k]:return
                            previous=clone_draft(card["draft"])
                            try:
                                card["draft"].select(k,e.value)
                                d.text=ingredient_detail(card["draft"],k);update(card)
                            except Exception as exc:
                                card["draft"].names[k]=previous.names[k]
                                card["draft"].original[k]=previous.original[k]
                                card["draft"].texts[k]=previous.texts[k]
                                w.value=previous.names[k];error(card,exc)
                        control.on_value_change(change)
            ui.separator()
            heading("tune","ENTRENAMIENTO")
            def number(path,label,integer=False,minimum=None):
                value=ConfigStore.get_nested(draft.data("experiment"),path)
                if value is None:return
                with ui.column().classes("w-full gap-0") as box:
                    card["highlights"][path]=box
                    widget=ui.number(label,value=value,min=minimum,format="%.0f" if integer else "%.8g").props("outlined dense").classes("w-full")
                    card["numbers"].append((path,widget,integer))
                    def change(e):
                        if e.value is None or (integer and float(e.value)!=int(e.value)):return
                        try:
                            draft.patch("experiment",{path:int(e.value) if integer else float(e.value)})
                            update(card)
                        except Exception as exc:error(card,exc)
                    widget.on_value_change(change)
            with ui.element("div").classes("recipe-fields"):
                for item in BASIC:number(*item)
            with ui.expansion("Opciones avanzadas",icon="settings",value=False).classes("recipe-advanced w-full") as advanced:
                with ui.column().classes("w-full gap-3"):
                    heading("science","SIMULACIÓN Y TERMINACIÓN")
                    with ui.element("div").classes("recipe-fields"):
                        for item in ADVANCED:number(*item)
                    cfg=draft.data("experiment")
                    headless=ui.switch("Headless",value=bool(cfg["simulation"]["headless"]))
                    headless.on_value_change(lambda e:(draft.patch("experiment",{"simulation.headless":bool(e.value)}),update(card)))
                    device=ui.input("Dispositivo",value=cfg["simulation"]["device"]).props("outlined dense").classes("w-full")
                    device.on_value_change(lambda e:(draft.patch("experiment",{"simulation.device":str(e.value)}),update(card)))
                    heading("emoji_events","RECOMPENSAS")
                    rewards=cfg["rewards"]
                    for key,value in rewards.items():
                        if key=="sigmas":continue
                        with ui.row().classes("w-full items-center gap-2 no-wrap"):
                            ui.label(key).classes("flex-1 text-caption").style("overflow-wrap:anywhere;min-width:0")
                            with ui.element("div").classes("w-24"):
                                number("rewards."+key,"Peso")
                            if key in rewards.get("sigmas",{}):
                                with ui.element("div").classes("w-24"):
                                    number("rewards.sigmas."+key,"Sigma",False,0)
                    heading("hub","OBSERVACIONES Y ACCIONES")
                    contract=contract_for(cfg)
                    ui.label(f"{cfg['policy']['type']} · {contract['total_dim']} obs. · {contract['action_dim']} acciones").classes("studio-muted text-caption")
                    ui.label("Contrato fijo del runtime. Los parámetros propios de la receta se pueden editar en su YAML.").classes("studio-muted text-caption")
            update_comparison()

    def add_card(draft,name,saved=None,identity=None):
        identity=identity or "recipe_"+uuid.uuid4().hex[:12]
        card={"id":identity,"draft":draft,"saved":saved,"highlights":{}}
        with workspace:
            with ui.element("section").classes("studio-dock-panel recipe-panel").props(f'data-dock-key="{identity}"') as panel:
                card["panel"]=panel
                with ui.row().classes("studio-dock-header items-center no-wrap gap-1"):
                    with ui.row().classes("studio-dock-handle items-center"):
                        ui.icon("drag_indicator",size="18px").classes("studio-muted")
                    card["name"]=ui.input(value=name).props('dense borderless aria-label="Nombre del experimento"').classes("recipe-name")
                    card["name"].tooltip("Nombre editable del YAML: letras, números, guiones y guiones bajos")
                    card["status"]=ui.badge("Guardado",color="grey-8").classes("text-caption")
                    with ui.button(icon="more_vert").props("flat dense round size=sm").classes("recipe-menu"):
                        with ui.menu() as menu:
                            ui.menu_item("Duplicar",on_click=lambda:duplicate(card))
                            ui.menu_item("Editar YAML",on_click=lambda:yaml_dialog(card))
                            ui.menu_item("Recargar componentes",on_click=lambda:reload_ingredients(card))
                            ui.menu_item("Eliminar experimento",on_click=lambda:close(card,delete=True))
                    ui.button(icon="close",on_click=lambda:close(card)).props("flat dense round size=sm").tooltip("Cerrar receta")
                with ui.card().classes("studio-panel recipe-body w-full") as body:
                    card["body"]=body
                with ui.column().classes("recipe-footer w-full gap-1"):
                    card["error"]=ui.label("").classes("text-negative recipe-error")
                    card["run_link"]=ui.link("Ver ejecución iniciada","/runs",new_tab=True).classes("text-caption")
                    card["run_link"].set_visibility(False)
                    with ui.row().classes("w-full items-center no-wrap gap-2"):
                        ui.button("Guardar",icon="save",on_click=lambda:save(card)).props("outline dense").classes("flex-1")
                        ui.button("Entrenar",icon="play_arrow",on_click=lambda:training_dialog(card)).props("dense").classes("flex-1")
        cards[identity]=card
        card["name"].on_value_change(lambda _:update(card))
        render_body(card);update(card)
        if not state["restoring"]:
            ui.run_javascript("window.leggedDock.apply()")
        return card

    with ui.row().classes("w-full items-center gap-2"):
        ui.button("Nuevo experimento",icon="add",on_click=lambda:open_dialog(True)).props("dense")
        ui.button("Abrir",icon="folder_open",on_click=lambda:open_dialog()).props("outline dense")
        ui.button("Guardar todos",icon="save",on_click=save_all).props("outline dense")
        compare=ui.switch("Comparar",value=False)
        ui.space()
        ui.button(icon="dashboard_customize",on_click=lambda:ui.run_javascript("window.leggedDock.reset()")).props("flat dense").tooltip("Restablecer distribución")
    compare.on_value_change(lambda _:update_comparison())
    with ui.element("div").classes("studio-dock") as workspace:
        ui.element("div").classes("studio-dock-layer")

    async def restore():
        try:
            items=await ui.run_javascript(f"try{{return JSON.parse(localStorage.getItem({json.dumps(storage)})||'null')}}catch(_){{return null}}")
            if isinstance(items,list):
                for item in items:
                    if not isinstance(item,dict):continue
                    identity=str(item.get("id",""))
                    if not identity.startswith("recipe_") or not identity[7:].isalnum() or identity in cards:continue
                    if item.get("name") in store.names("experiments"):open_recipe(item["name"],identity)
            if experiment in store.names("experiments"):
                open_recipe(experiment)
            if not cards and items!=[]:
                names=store.names("experiments")
                preferred=next((n for n in names if n.startswith("soberano")),next(iter(names),None))
                open_recipe(preferred)
        except Exception as exc:notify_error(exc)
        finally:
            state["restoring"]=False
            persist()
            ui.run_javascript("window.leggedDock.init()")
    ui.timer(.1,restore,once=True)
