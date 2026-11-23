"""Dashboard, environment setup, user settings."""
from __future__ import annotations

import asyncio
import json

from nicegui import ui

from legged_training.settings import ROOT
from legged_training.studio.environment import EnvironmentService
from legged_training.studio.jobs import JobService
from legged_training.studio.config_store import ConfigStore
from legged_training.studio.ui.layout import shell, panel_heading, notify_error


@ui.page("/")
def dashboard():
    shell("/", "Panel de control", "Instalación, experimentos y ejecución de robots desde Imperial.")
    jobs = JobService()
    with ui.row().classes("w-full gap-4").style("flex-wrap:wrap"):
        for title, icon, route, description in (
            ("Nueva simulación", "play_circle", "/experiments", "Prepara un robot y lanza Isaac Lab"),
            ("Robots", "precision_manufacturing", "/robots", "Descripción, geometría y actuadores"),
            ("Configuraciones", "description", "/configurations", "Edita YAML y guarda perfiles"),
            ("Entorno", "construction", "/installation", "Comprueba Isaac Lab y recompila C++"),
        ):
            with ui.card().classes("studio-panel").style("flex:1 1 220px;min-width:220px"):
                ui.icon(icon, size="32px").style("color:#92a4ff")
                panel_heading(title, description)
                ui.button("Abrir", icon="arrow_forward", on_click=lambda route=route: ui.navigate.to(route)).props("flat")
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Trabajos recientes")
        try:
            entries = jobs.list_all(limit=5)
            if not entries:
                ui.label("Todavía no hay trabajos desde Studio.").classes("studio-muted")
            for entry in entries:
                status = jobs.status(entry["id"])
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label(status["name"])
                    ui.badge(status["status"].upper(), color="grey-8")
        except Exception as exc:
            notify_error(exc)
        ui.button("Ver ejecuciones", icon="list", on_click=lambda: ui.navigate.to("/runs")).props("outline")


@ui.page("/installation")
def installation():
    shell("/installation", "Instalación y entorno",
          "Studio funciona sin Isaac Sim; instala o verifica por separado el entorno de simulación.")
    service = EnvironmentService()
    jobs = JobService()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Diagnóstico", "Detectar no modifica paquetes ni controladores del sistema")
        python_input = ui.input("Python del entorno Isaac Lab",
                                value=str(service.isaac_python() or ""),
                                placeholder="/home/usuario/miniconda3/envs/isaaclab/bin/python").props(
                                    "outlined"
                                ).classes("w-full")
        def save():
            try:
                service.save_interpreter(str(python_input.value))
                ui.notify("Intérprete guardado", type="positive")
            except Exception as exc:
                notify_error(exc)
        ui.button("Guardar intérprete", icon="save", on_click=save).props("outline")
        status = ui.label("Pulsa Verificar para consultar Python, CUDA y bindings.").classes("studio-muted")
        output = ui.code("", language="json").classes("w-full").style("white-space:pre-wrap")
        async def diagnose():
            status.text = "Comprobando instalación..."
            try:
                data = await asyncio.to_thread(service.diagnostic)
                output.content = json.dumps(data, indent=2, ensure_ascii=False)
                status.text = ("Isaac Lab disponible" if data.get("imports", {}).get("isaaclab")
                               else "Revisa los componentes ausentes")
                ui.notify("Diagnóstico completado", type="positive")
            except Exception as exc:
                notify_error(exc)
        ui.button("Verificar ahora", icon="fact_check", on_click=diagnose)
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Mantenimiento", "Las operaciones usan scripts revisados; no ejecutan comandos arbitrarios")
        ui.label(
            "Install reutiliza scripts/install.sh y requiere que Isaac Sim / Isaac Lab ya estén "
            "instalados en Conda. Rebuild recompila solamente el runtime C++. "
            "No se instalan drivers NVIDIA ni paquetes del sistema."
        ).classes("studio-muted")
        with ui.row().classes("gap-3"):
            for action, label, icon in (
                ("verify", "Verificar desde terminal", "fact_check"),
                ("rebuild", "Recompilar runtime C++", "build"),
                ("install", "Instalar dependencias del proyecto", "download"),
            ):
                with ui.dialog() as dialog, ui.card().classes("studio-panel"):
                    ui.label("Confirmar: " + label).classes("text-subtitle1")
                    ui.label("Se iniciará un trabajo supervisado con logs. No utiliza sudo.")
                    with ui.row():
                        ui.button("Cancelar", on_click=dialog.close).props("flat")
                        def start(action=action, dialog=dialog):
                            try:
                                identity = jobs.start_maintenance(action)
                                dialog.close()
                                ui.notify(f"Mantenimiento iniciado: {identity}", type="positive")
                                ui.navigate.to("/runs")
                            except Exception as exc:
                                notify_error(exc)
                        ui.button("Ejecutar", on_click=start)
                ui.button(label, icon=icon, on_click=dialog.open).props("outline")
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Instalación inicial", "Solo es necesario una vez")
        ui.label("El instalador independiente de Studio es scripts/studio/bootstrap.sh. "
                 "Para instalar Isaac Sim/Isaac Lab desde cero deben cumplirse sus requisitos oficiales "
                 "y utilizar el instalador del entorno de entrenamiento.").classes("studio-muted")
        ui.code("bash scripts/studio/bootstrap.sh\nbash scripts/studio/start.sh", language="bash")


@ui.page("/settings")
def settings():
    shell("/settings", "Ajustes", "Rutas, entorno, privacidad y ejecución local")
    env = EnvironmentService()
    store = ConfigStore()
    with ui.card().classes("studio-panel w-full"):
        panel_heading("Workspace")
        for label, path in (
            ("Proyecto", str(ROOT)),
            ("Workspace", str(ROOT.parent)),
            ("Código C++", str(env.cpp_sources())),
            ("Configuración de Studio", str(env.config_path)),
        ):
            ui.label(label).classes("studio-muted text-caption")
            ui.code(path, language="text").classes("w-full")
        ui.label("Seguridad: servidor localhost por defecto. Acceso remoto mediante túnel SSH.").classes(
            "studio-muted"
        )
        ui.label("La CLI y los YAML continúan siendo la fuente de verdad.").classes("studio-muted")
