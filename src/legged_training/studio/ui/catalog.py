"""One direct YAML editor for all configuration catalogs."""
from __future__ import annotations

from nicegui import ui

from legged_training.studio.config_store import ConfigStore, ConfigError
from legged_training.studio.ui.layout import shell, notify_error, panel_heading


def configuration_editor(group: str, selected: str = ""):
    store = ConfigStore()
    state = {"name": selected or None, "source": "", "editor": None}

    def dirty():
        return state["editor"] is not None and state["editor"].value != state["source"]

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
                    action()
                ui.button("Descartar", color="negative", on_click=discard)
        dialog.open()

    def select(name):
        state["name"] = name
        state["editor"] = None
        content.refresh()

    @ui.refreshable
    def content():
        names = store.shared_names(group)
        if selected in store.names(group) and selected not in names:
            names.append(selected)
        name = state["name"] if state["name"] in names else (names[0] if names else None)
        state["name"] = name
        with ui.row().classes("w-full items-start gap-4").style("flex-wrap:wrap"):
            with ui.card().classes("studio-panel").style("width:245px;max-width:100%"):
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
            with ui.card().classes("studio-panel flex-1").style("min-width:290px"):
                source = store.read(group, name)
                state["source"] = source
                panel_heading(name + ".yaml", f"configs/{group}/{name}.yaml")
                status = ui.label("Sin cambios").classes("studio-muted")
                editor = ui.codemirror(source, language="yaml").classes("w-full").style(
                    "height: max(420px, 61vh);border:1px solid #3a4355;border-radius:8px")
                state["editor"] = editor
                def changed(_):
                    status.text = "Cambios sin guardar" if dirty() else "Sin cambios"
                    mark_browser_dirty(dirty())
                editor.on_value_change(changed)
                def save():
                    try:
                        if store.read(group, name) != state["source"]:
                            raise ConfigError("El archivo cambió fuera de Studio. Recarga antes de guardar.")
                        store.write(group, name, str(editor.value))
                        state["source"] = store.read(group, name)
                        editor.value = state["source"]
                        status.text = "Guardado"
                        mark_browser_dirty(False)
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
def robots(name: str = ""):
    shell("/robots", "Robots", "Modelos y configuraciones físicas. Valida cada nuevo modelo antes de simular.")
    configuration_editor("robots", name)


@ui.page("/agents")
def agents(name: str = ""):
    shell("/agents", "Agentes PPO", "Biblioteca compartida de arquitecturas y parámetros de optimización.")
    configuration_editor("agents", name)
