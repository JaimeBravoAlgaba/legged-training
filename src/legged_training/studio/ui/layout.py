"""Shared LM Studio-inspired dark chrome: sidebar, header and footer."""
from __future__ import annotations

from nicegui import ui

NAV = [
    ("/", "dashboard", "Dashboard"),
    ("/installation", "construction", "Instalación"),
    ("/robots", "precision_manufacturing", "Robots"),
    ("/controllers", "tune", "Controladores"),
    ("/environments", "terrain", "Entornos"),
    ("/configurations", "folder_open", "Configuraciones"),
    ("/experiments", "science", "Experimentos"),
    ("/runs", "monitor_heart", "Ejecuciones"),
    ("/results", "analytics", "Resultados"),
    ("/git", "account_tree", "Git"),
    ("/settings", "settings", "Ajustes"),
]


def shell(active: str, title: str, subtitle: str = ""):
    ui.dark_mode().enable()
    ui.colors(primary="#5471ef", secondary="#7166cd", positive="#40c39b",
              warning="#d8a453", negative="#e06b78")
    ui.add_head_html("""<style>
    :root { color-scheme: dark; }
    body, .q-page { background:#101319!important; color:#e9edf5!important; }
    .studio-top { background:#141922!important; border-bottom:1px solid #303746;
      box-shadow:none!important; padding:0 18px!important; height:57px; }
    .studio-nav { background:#0b0f15!important; border-right:1px solid #29313d;
      padding:10px 6px!important; }
    .studio-nav .q-btn { width:44px; height:44px; border-radius:11px; color:#94a2b8; }
    .studio-nav .nav-active { color:#9fb0ff!important; background:#222c50!important; }
    .studio-main { padding:26px 30px 50px; width:100%; max-width:1450px; gap:20px; }
    .studio-panel { background:#181f2a!important; border:1px solid #303947!important;
      border-radius:13px!important; box-shadow:none!important; }
    .studio-panel .q-card__section { color:#e9edf5; }
    .studio-muted { color:#98a6ba!important; }
    .studio-tag { border-radius:5px; background:#2a3446; padding:4px 8px; color:#bfc9d9; }
    .studio-footer { background:#11161e!important; border-top:1px solid #2d3643;
      min-height:32px!important; font-size:11px; color:#a2aec1; }
    .studio-page-title { font-size:24px; font-weight:600; letter-spacing:-.6px; }
    .studio-section { font-size:15px; font-weight:600; }
    .q-field--outlined .q-field__control:before { border-color:#3b4659!important; }
    .q-btn { text-transform:none!important; letter-spacing:0!important; }
    .q-field { min-width:0; }
    @media (max-width: 700px) {
      .studio-main { padding:14px 12px 40px; }
      .studio-top { padding:0 8px!important; }
      .studio-page-title { font-size:19px; }
    }
    </style>""")
    with ui.header().classes("studio-top items-center justify-between"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("smart_toy", size="25px").style("color:#8193ff")
            ui.label("Legged Training Studio").classes("text-subtitle1 text-weight-medium")
            ui.badge("DEV", color="grey-9").props("outline")
        with ui.row().classes("items-center gap-3"):
            ui.label("Isaac Lab · C++").classes("studio-muted text-caption")
            ui.button(icon="settings", on_click=lambda: ui.navigate.to("/settings")).props("flat round dense")
    with ui.left_drawer(value=True).classes("studio-nav").style("width:65px!important").props("mini mini-width=65 bordered"):
        with ui.column().classes("items-center gap-2 w-full"):
            for path, icon, label in NAV:
                button = ui.button(icon=icon, on_click=lambda path=path: ui.navigate.to(path)).props("flat round")
                if path == active:
                    button.classes("nav-active")
                with button:
                    ui.tooltip(label)
    with ui.footer().classes("studio-footer items-center justify-between"):
        ui.label("STUDIO  ·  LOCAL WORKSPACE")
        ui.label("YAML SOURCE OF TRUTH    ·    ISAAC SIM RUNS EXTERNALLY")
    with ui.column().classes("studio-main"):
        ui.label(title).classes("studio-page-title")
        if subtitle:
            ui.label(subtitle).classes("studio-muted text-body2")


def panel_heading(title: str, subtitle: str = ""):
    ui.label(title).classes("studio-section")
    if subtitle:
        ui.label(subtitle).classes("studio-muted text-caption")


def notify_error(error: Exception):
    ui.notify(str(error), type="negative", multi_line=True, timeout=7000)
