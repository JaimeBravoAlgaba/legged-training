"""Configuration catalog, robot registry and inline visual/YAML editors."""
from __future__ import annotations

from nicegui import ui

from legged_training.studio.config_store import ConfigStore, ConfigError, FIELDS, GROUPS
from legged_training.studio.ui.layout import shell, notify_error, panel_heading

store = ConfigStore()


def configuration_editor(forced_group: str | None = None):
    """One stateful editor per client; save, duplicate, delete and structured patch."""
    initial = forced_group or "controllers"
    state = {"group": initial, "name": None}
    @ui.refreshable
    def content():
        group = state["group"]
        available = store.names(group)
        if state["name"] not in available:
            state["name"] = available[0] if available else None
        with ui.row().classes("w-full items-start gap-4").style("flex-wrap:wrap"):
            with ui.card().classes("studio-panel").style("width:240px;max-width:100%"):
                panel_heading("Archivos", f"configs/{group}")
                if not available:
                    ui.label("No hay configuraciones").classes("studio-muted")
                for name in available:
                    ui.button(name, icon="description", on_click=lambda name=name: select_file(name)).props(
                        "flat dense align=left"
                    ).classes("w-full").style(
                        "color:#a4b7ff" if name == state["name"] else "color:#e3e9f4"
                    )
            with ui.column().classes("flex-1 gap-3").style("min-width:290px"):
                if state["name"] is None:
                    ui.label("Crea un archivo duplicando una configuración existente.")
                    return
                name = state["name"]
                source = store.read(group, name)
                try:
                    data = store.validate(source)
                except Exception as exc:
                    data = {}
                    ui.label(f"YAML inválido: {exc}").classes("text-negative")
                with ui.card().classes("studio-panel w-full"):
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.column().classes("gap-0"):
                            ui.label(name + ".yaml").classes("text-subtitle1 text-weight-medium")
                            ui.label(str(store.path(group, name))).classes(
                                "studio-muted text-caption break-all"
                            )
                        ui.badge("YAML", color="blue-grey-8")
                    with ui.tabs().classes("w-full") as tabs:
                        basic = ui.tab("Parámetros")
                        advanced = ui.tab("Editor YAML")
                    with ui.tab_panels(tabs, value=basic).classes("w-full"):
                        with ui.tab_panel(basic):
                            inputs = {}
                            available_fields = [
                                item for item in FIELDS.get(group, [])
                                if store.get_nested(data, item[0]) is not None
                            ]
                            if not available_fields:
                                ui.label("No hay campos comunes para este YAML. Utiliza el editor avanzado.").classes("studio-muted")
                            for dotted, label, unit, kind in available_fields:
                                value = store.get_nested(data, dotted)
                                if kind == "boolean":
                                    field = ui.switch(label, value=bool(value))
                                else:
                                    field = ui.number(
                                        f"{label}{' ('+unit+')' if unit else ''}", value=value,
                                        step=1 if kind == "integer" else 0.01,
                                        format="%d" if kind == "integer" else "%.6f",
                                    ).props("outlined dense")
                                inputs[dotted] = (field, kind)
                            ui.label("Aplicar actualiza el YAML del editor; Guardar escribe el archivo.").classes(
                                "studio-muted text-caption"
                            )
                            def apply():
                                try:
                                    edits = {}
                                    for key, (field, kind) in inputs.items():
                                        value = field.value
                                        if value is None:
                                            raise ConfigError(f"Valor vacío: {key}")
                                        edits[key] = bool(value) if kind == "boolean" else (
                                            int(value) if kind == "integer" else float(value)
                                        )
                                    editor.value = store.patch_text(editor.value, edits)
                                    editor.update()
                                    ui.notify("Cambios aplicados al YAML. Pulsa Guardar para persistirlos.", type="positive")
                                except Exception as exc:
                                    notify_error(exc)
                            ui.button("Aplicar al YAML", icon="tune", on_click=apply).props("outline")
                        with ui.tab_panel(advanced):
                            ui.label("Editor avanzado. Edita todos los parámetros, incluidos los no mostrados en formularios.").classes(
                                "studio-muted text-caption"
                            )
                    editor = ui.codemirror(source, language="yaml").classes("w-full").style(
                        "height:350px;border:1px solid #3a4355;border-radius:8px"
                    )
                    with ui.row().classes("gap-2 items-center w-full"):
                        def save():
                            try:
                                store.write(group, name, str(editor.value))
                                ui.notify(f"Guardado: {name}.yaml", type="positive")
                                content.refresh()
                            except Exception as exc:
                                notify_error(exc)
                        ui.button("Guardar", icon="save", on_click=save)
                        ui.button("Validar YAML", icon="fact_check", on_click=lambda: validate(editor)).props("outline")
                        ui.button("Revertir", icon="undo", on_click=content.refresh).props("flat")
                with ui.card().classes("studio-panel w-full"):
                    panel_heading("Gestionar archivo", "Git registra los cambios después de guardar")
                    new_name = ui.input("Nombre para duplicar", placeholder="nuevo_controlador").props("outlined dense").classes("w-full")
                    with ui.row().classes("items-center gap-2"):
                        def duplicate():
                            try:
                                store.duplicate(group, name, new_name.value)
                                state["name"] = new_name.value
                                content.refresh()
                                ui.notify("Copia creada", type="positive")
                            except Exception as exc:
                                notify_error(exc)
                        ui.button("Duplicar", icon="content_copy", on_click=duplicate).props("outline")
                        with ui.dialog() as dialog, ui.card().classes("studio-panel"):
                            ui.label(f"¿Eliminar {name}.yaml?").classes("text-subtitle1")
                            ui.label("Se borrará el archivo de trabajo. Git puede mostrar el cambio.")
                            with ui.row():
                                ui.button("Cancelar", on_click=dialog.close).props("flat")
                                def delete():
                                    try:
                                        store.remove(group, name)
                                        state["name"] = None
                                        dialog.close()
                                        content.refresh()
                                        ui.notify("Archivo eliminado", type="warning")
                                    except Exception as exc:
                                        notify_error(exc)
                                ui.button("Eliminar", on_click=delete, color="negative")
                        ui.button("Eliminar", icon="delete_outline", on_click=dialog.open).props("flat color=negative")
                    ui.button("Revisar cambios en Git", icon="account_tree", on_click=lambda: ui.navigate.to("/git")).props("flat")

    def select_file(name: str):
        state["name"] = name
        content.refresh()

    def validate(editor):
        try:
            store.validate(str(editor.value))
            ui.notify("Sintaxis YAML correcta", type="positive")
        except Exception as exc:
            notify_error(exc)

    if forced_group is None:
        with ui.row().classes("items-center gap-3"):
            ui.label("Categoría").classes("studio-muted")
            ui.select(list(GROUPS), value=initial, on_change=lambda e: change_group(e.value)).props(
                "outlined dense"
            ).style("min-width:180px")
    def change_group(group):
        state["group"] = group
        state["name"] = None
        content.refresh()
    content()


@ui.page("/configurations")
def configurations():
    shell("/configurations", "Configuraciones", "Explora, edita, duplica y valida los YAML de todos los módulos.")
    configuration_editor()


@ui.page("/controllers")
def controllers():
    shell("/controllers", "Controladores", "Ganancias articulares, Static, Kinematic, gait y parámetros de locomoción.")
    configuration_editor("controllers")


@ui.page("/environments")
def environments():
    shell("/environments", "Entornos", "Fricción, contactos y terrenos configurados para Isaac Lab.")
    configuration_editor("scenarios")


@ui.page("/robots")
def robots():
    shell("/robots", "Robots", "Modelos registrados; las descripciones físicas proceden de sus archivos originales.")
    with ui.row().classes("w-full gap-4").style("flex-wrap:wrap"):
        for name in store.names("robots"):
            data = store.validate(store.read("robots", name))
            with ui.card().classes("studio-panel").style("width:320px;max-width:100%"):
                with ui.row().classes("items-center gap-3"):
                    ui.icon("precision_manufacturing", size="36px").style("color:#8c9afb")
                    ui.label(name.title()).classes("text-h6")
                ui.separator().style("background:#344052")
                ui.label(f"Físico: {data.get('asset_format','desconocido').upper()}").classes("studio-muted")
                ui.label(f"Altura inicial: {data.get('base_height_m','—')} m")
                ui.label(f"Par máximo configurado: {data.get('effort_limit_nm','—')} Nm")
                ui.label(str(data.get("urdf", "—"))).classes("studio-muted text-caption break-all")
                ui.button("Editar configuración", icon="edit",
                          on_click=lambda: ui.navigate.to("/configurations")).props("outline")
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Añadir un robot", "Registra otro cuadrúpedo copiando un perfil existente y editando sus rutas.")
        ui.label(
            "Los formatos declarados requieren validación del modelo, la cinemática y el contrato de 12 articulaciones antes de ejecutar."
        ).classes("studio-muted")
        source = ui.select(store.names("robots"), label="Copiar perfil", value="illustrative" if "illustrative" in store.names("robots") else None).props("outlined dense")
        target = ui.input("Nombre nuevo", placeholder="go2").props("outlined dense")
        def create():
            try:
                origin = store.read("robots", source.value)
                patched = store.patch_text(origin, {"name": target.value})
                store.write("robots", target.value, patched, create=True)
                ui.notify("Perfil creado. Edita y valida sus rutas antes de utilizarlo.", type="positive")
                ui.navigate.to("/configurations")
            except Exception as exc:
                notify_error(exc)
        ui.button("Crear perfil de robot", on_click=create, icon="add")
