"""One direct YAML editor for all configuration catalogs."""
from __future__ import annotations

from nicegui import ui

from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.ui.layout import shell, notify_error, panel_heading


def configuration_editor(group: str, selected: str = "", tab: str = "description"):
    from .robot_viewer import robot_viewer, reload_viewer
    from ..robot_preview import preview_signature
    store = ConfigStore()
    state = {"name": selected or None, "source": "", "editor": None,
             "tab": "timing" if group == "robots" and tab == "timing" else "description", "timing_dirty": None}

    def dirty():
        return (state["editor"] is not None and state["editor"].value != state["source"]) or bool(state["timing_dirty"] and state["timing_dirty"]()[0])

    def mark_browser_dirty(flag):
        editor = state["editor"]
        if editor is not None:
            # One set per page, since Experiments contains two YAML editors.
            key = str(editor.id)
            ui.run_javascript(
                "window.studioDirty ??= new Set();"
                "if (!window.studioDirtyHandler) {"
                "window.studioDirtyHandler = true;"
                "window.addEventListener('beforeunload', e => {"
                "if (window.studioDirty.size) { e.preventDefault(); e.returnValue = ''; }"
                "}); }"
                f"window.studioDirty.{'add' if flag else 'delete'}('{key}');"
            )

    def guard(action):
        if state["timing_dirty"] and state["timing_dirty"]()[1]:
            ui.notify("Hay una operación de timing en curso", type="warning")
            return
        if not dirty():
            action()
            return
        with ui.dialog() as dialog, ui.card():
            ui.label("Hay modificaciones sin guardar. ¿Descartarlas?")
            with ui.row():
                ui.button("Cancelar", on_click=dialog.close).props("flat")
                def discard():
                    dialog.close()
                    mark_browser_dirty(False)
                    ui.run_javascript("window.studioDirty?.delete(\u0027timing\u0027)")
                    action()
                ui.button("Descartar", color="negative", on_click=discard)
        dialog.open()

    def select(name):
        state["name"] = name
        state["editor"] = None
        state["timing_dirty"] = None
        if group == "robots":
            ui.run_javascript("window.leggedDock?.detach()")
        content.refresh()

    def switch_tab(value):
        if value == state["tab"]:
            return
        def switch():
            state["tab"] = value
            state["editor"] = None
            state["timing_dirty"] = None
            ui.run_javascript("window.leggedDock?.detach()")
            content.refresh()
        guard(switch)

    @ui.refreshable
    def content():
        names = store.shared_names(group)
        if selected in store.names(group) and selected not in names:
            names.append(selected)
        name = state["name"] if state["name"] in names else (names[0] if names else None)
        state["name"] = name
        is_timing = group == "robots" and state["tab"] == "timing"
        if group == "robots":
            with ui.row().classes("w-full items-center gap-2 studio-robot-tabs"):
                for key, label in (("description", "Descripción"), ("timing", "Timing")):
                    ui.button(label, on_click=lambda key=key: switch_tab(key)).props(
                        "unelevated" if state["tab"] == key else "flat").classes(
                        "studio-robot-tab-active" if state["tab"] == key else "")
                if is_timing:
                    picker = ui.select(names, value=name, label="Robot").props("outlined dense").style("min-width:180px")
                    def change_robot(e):
                        if e.value == name:
                            return
                        chosen = e.value
                        picker.value = name
                        guard(lambda: select(chosen))
                    picker.on_value_change(change_robot)
                    toolbar = ui.row().classes("studio-timing-actions items-center gap-2")
                elif name:
                    ui.label(name).classes("studio-muted")
        if is_timing:
            from .timing import timing_panel
            if name:
                state["timing_dirty"] = timing_panel(name, toolbar)
            else:
                ui.label("Crea un robot en Descripción.").classes("studio-muted")
            return
        grid = " studio-robots-grid" if group == "robots" else ""
        with ui.row().classes("w-full items-start gap-4" + grid).style("flex-wrap:wrap"):
            with ui.card().classes("studio-panel" + (" studio-robots-library" if group == "robots" else "")).style("width:245px;max-width:100%"):
                panel_heading("Archivos", f"configs/{group}")
                for entry in names:
                    ui.button(entry + ".yaml", icon="description",
                              on_click=lambda entry=entry: guard(lambda: select(entry))).props(
                        "flat dense align=left"
                    ).classes("w-full" + (" text-primary" if entry == name else ""))
                target = ui.input("Nombre nuevo").props("outlined dense").classes("w-full")
                def create(copy=False):
                    try:
                        text = store.read(group, name) if copy else "{}\n"
                        new = str(target.value or "")
                        if group in {"robots", "scenarios"}:
                            text = store.patch_text(text, {"name": new})
                        store.write(group, new, text, create=True)
                        select(new)
                    except Exception as exc:
                        notify_error(exc)
                ui.button("Crear", icon="add", on_click=lambda: guard(create)).props("outline")
                if name:
                    ui.button("Duplicar", icon="content_copy",
                              on_click=lambda: guard(lambda: create(True))).props("outline")
            if not name:
                ui.label("Crea un archivo YAML para empezar.").classes("studio-muted")
                return
            with ui.card().classes("studio-panel flex-1" + (" studio-robots-editor" if group == "robots" else "")).style("min-width:290px"):
                source = store.read(group, name)
                state["source"] = source
                frame = None
                panel_heading(name + ".yaml", f"configs/{group}/{name}.yaml")
                status = ui.label("Sin cambios").classes("studio-muted")
                editor = ui.codemirror(source, language="yaml").classes("w-full").style(
                    "height: max(420px, 61vh);border:1px solid #3a4355;border-radius:8px")
                state["editor"] = editor
                def changed(_):
                    status.text = ("Cambios sin guardar · vista del último YAML guardado" if group == "robots" else "Cambios sin guardar") if dirty() else "Sin cambios"
                    mark_browser_dirty(dirty())
                editor.on_value_change(changed)
                def save():
                    try:
                        if store.read(group, name) != state["source"]:
                            raise ConfigError("El archivo cambió fuera de Studio. Recarga antes de guardar.")
                        old_signature = preview_signature(store.validate(state["source"])) if group == "robots" else None
                        store.write(group, name, str(editor.value))
                        state["source"] = store.read(group, name)
                        editor.value = state["source"]
                        status.text = "Guardado"
                        mark_browser_dirty(False)
                        if frame is not None and old_signature != preview_signature(store.validate(state["source"])):
                            reload_viewer(frame, name)
                        ui.notify("YAML guardado", type="positive")
                    except Exception as exc:
                        notify_error(exc)
                editor.on("keydown", lambda _: save(), js_handler="""(e) => {
                    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
                        e.preventDefault(); emit({});
                    }
                }""")
                def validate():
                    try:
                        store.validate(str(editor.value))
                        ui.notify("Sintaxis YAML correcta", type="positive")
                    except Exception as exc:
                        notify_error(exc)
                with ui.row().classes("w-full items-center gap-2"):
                    ui.button("Guardar", icon="save", on_click=save)
                    ui.button("Validar", icon="fact_check", on_click=validate).props("outline")
                    ui.button("Recargar", icon="undo", on_click=lambda: guard(lambda: select(name))).props("flat")
                    with ui.dialog() as confirmation, ui.card():
                        ui.label(f"¿Eliminar {name}.yaml? Revisa antes sus referencias.")
                        def remove():
                            try:
                                store.remove(group, name)
                                confirmation.close()
                                select(None)
                            except Exception as exc:
                                notify_error(exc)
                        ui.button("Cancelar", on_click=confirmation.close).props("flat")
                        ui.button("Eliminar", color="negative", on_click=remove)
                    ui.button("Eliminar", icon="delete", color="negative",
                              on_click=lambda: guard(confirmation.open)).props("flat")
            if group == "robots":
                frame = robot_viewer(name)
    content()


@ui.page("/configurations")
def configurations():
    ui.navigate.to("/controllers")


@ui.page("/controllers")
def controllers(name: str = ""):
    shell("/controllers", "Controladores", "Configuraciones del runtime C++.")
    configuration_editor("controllers", name)


@ui.page("/environments")
def environments(name: str = ""):
    shell("/environments", "Escenarios", "Biblioteca compartida de terrenos y referencias.")
    configuration_editor("scenarios", name)


@ui.page("/robots")
def robots(name: str = "", tab: str = "description"):
    shell("/robots", "Robots", "Modelos y configuraciones físicas.")
    from .dock import install_dock
    from .timing_diagram import install_graph
    install_dock("timing")
    install_graph()
    ui.add_head_html("""<style>
.studio-robot-tabs{border-bottom:1px solid #303947;padding-bottom:5px}
.nicegui-content:has(.studio-timing-workspace)>.studio-main{display:none!important}
.nicegui-content:has(.studio-timing-workspace){padding:8px!important;gap:6px!important}
.studio-timing-actions{margin-left:auto;justify-content:flex-end;flex-wrap:wrap}
.studio-timing-range-row{gap:8px!important;flex-wrap:wrap}
.studio-timing-range{flex:1 1 270px;min-width:190px}
.studio-timing-settings{margin-left:auto;flex-wrap:wrap;justify-content:flex-end}
@media(max-width:900px){.studio-timing-actions{margin-left:0}.studio-timing-settings{margin-left:0}}
.studio-robots-grid{display:grid!important;grid-template-columns:minmax(155px, .8fr) minmax(290px,2fr) minmax(310px,2.3fr);gap:12px!important;align-items:start}
.studio-robots-grid>.studio-panel{width:100%!important;min-width:0!important;max-width:100%!important;box-sizing:border-box}
.studio-robots-library{max-height:calc(100vh - 200px);overflow:auto}
.studio-robots-editor{min-width:0}
.studio-robot-viewer{position:sticky;top:70px;height:calc(100vh - 200px);min-height:390px;display:flex;flex-direction:column;flex-wrap:nowrap;gap:8px!important}
.studio-robot-frame{display:block;width:100%;border:0;flex:1 1 0;min-height:0;background:#141b26;border-radius:7px}
@media(max-width:1150px){.studio-robots-grid{grid-template-columns:minmax(140px,.6fr) minmax(250px,1fr)}
.studio-robot-viewer{grid-column:2;position:relative;top:0;height:460px}}
@media(max-width:650px){.studio-robots-grid{grid-template-columns:minmax(0,1fr)}.studio-robot-viewer{grid-column:auto}}
</style>""")
    configuration_editor("robots", name, tab)


@ui.page("/agents")
def agents(name: str = ""):
    shell("/agents", "Agentes PPO", "Biblioteca compartida de arquitecturas y parámetros de optimización.")
    configuration_editor("agents", name)
