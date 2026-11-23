"""Multiple independent Git repositories: inspect, stage and commit safely."""
from __future__ import annotations

import asyncio

from nicegui import ui

from legged_training.studio.git_service import GitService, REPOSITORIES
from legged_training.studio.ui.layout import shell, notify_error, panel_heading
from legged_training.settings import ROOT


@ui.page("/git")
def git_page():
    shell("/git", "Control de versiones",
          "Cada repositorio conserva sus commits; revisa los diffs antes de confirmar.")
    git = GitService(ROOT.parent)
    state = {"repo": "legged-training", "file": None}
    with ui.card().classes("studio-panel w-full"):
        with ui.row().classes("w-full gap-4 items-center").style("flex-wrap:wrap"):
            repo_selector = ui.select(
                list(REPOSITORIES), value="legged-training", label="Repositorio",
                on_change=lambda e: change_repo(e.value),
            ).props("outlined dense").style("width:330px;max-width:100%")
            branch_label = ui.label("").classes("studio-tag")
            ui.button(icon="refresh", on_click=lambda: refresh()).props("flat round")
        @ui.refreshable
        def explorer():
            repo = state["repo"]
            try:
                branch_label.text = "Rama: " + git.branch(repo)
                records = git.status(repo)
            except Exception as exc:
                notify_error(exc)
                ui.label(str(exc)).classes("text-negative")
                return
            with ui.row().classes("w-full items-start gap-4").style("flex-wrap:wrap"):
                with ui.column().style("min-width:240px;flex:1"):
                    panel_heading(f"Cambios · {len(records)}")
                    if not records:
                        ui.label("Árbol de trabajo limpio").classes("studio-muted")
                    for item in records:
                        with ui.row().classes("w-full items-center justify-between gap-1"):
                            ui.button(item["path"], on_click=lambda path=item["path"]: select(path),
                                      icon="description").props("flat dense align=left").classes(
                                          "flex-1 text-left"
                                      ).style("overflow-wrap:anywhere")
                            ui.badge(item["code"], color="grey-8")
                    with ui.row().classes("gap-2"):
                        selected = state["file"]
                        if selected in {i["path"] for i in records}:
                            def stage():
                                try:
                                    git.stage(repo, selected)
                                    explorer.refresh()
                                    ui.notify("Archivo preparado", type="positive")
                                except Exception as exc:
                                    notify_error(exc)
                            def unstage():
                                try:
                                    git.unstage(repo, selected)
                                    explorer.refresh()
                                    ui.notify("Archivo retirado del staging", type="positive")
                                except Exception as exc:
                                    notify_error(exc)
                            ui.button("Stage", icon="add", on_click=stage).props("outline")
                            ui.button("Unstage", icon="remove", on_click=unstage).props("outline")
                with ui.column().style("min-width:300px;flex:2"):
                    panel_heading("Diff", state["file"] or "Selecciona un archivo")
                    if state["file"] in {i["path"] for i in records}:
                        try:
                            diff = git.diff(repo, state["file"])
                        except Exception as exc:
                            diff = str(exc)
                        ui.code(diff[:30000], language="diff").classes("w-full").style(
                            "max-height:450px;overflow:auto;white-space:pre-wrap"
                        )
                    else:
                        ui.label("Los cambios seleccionados aparecerán aquí.").classes("studio-muted")
        explorer()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Commit", "Solo se confirmarán los archivos añadidos al staging")
        message = ui.input("Mensaje del commit", placeholder="Tune Soberano Static gait").props(
            "outlined"
        ).classes("w-full")
        async def commit():
            try:
                sha = await asyncio.to_thread(git.commit, state["repo"], str(message.value or ""))
                ui.notify(f"Commit creado: {sha}", type="positive")
                message.value = ""
                explorer.refresh()
            except Exception as exc:
                notify_error(exc)
        ui.button("Crear commit", icon="check_circle", on_click=commit)
        with ui.expansion("Sincronización remota", icon="cloud_sync").classes("w-full"):
            ui.label("Push y pull requieren autenticación Git ya configurada. Pull solo hace fast-forward con árbol limpio.").classes(
                "studio-muted text-caption"
            )
            async def push():
                try:
                    await asyncio.to_thread(git.push, state["repo"])
                    ui.notify("Push completado", type="positive")
                    explorer.refresh()
                except Exception as exc:
                    notify_error(exc)
            async def pull():
                try:
                    await asyncio.to_thread(git.pull, state["repo"])
                    ui.notify("Pull completado", type="positive")
                    explorer.refresh()
                except Exception as exc:
                    notify_error(exc)
            with ui.row().classes("gap-2"):
                ui.button("Push", icon="cloud_upload", on_click=push).props("outline")
                ui.button("Pull --ff-only", icon="cloud_download", on_click=pull).props("outline")

    def change_repo(repo):
        state["repo"] = repo
        state["file"] = None
        explorer.refresh()
    def select(path):
        state["file"] = path
        explorer.refresh()
    def refresh():
        explorer.refresh()
