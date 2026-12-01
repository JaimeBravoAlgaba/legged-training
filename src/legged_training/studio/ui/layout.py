"""Shared LM Studio-inspired dark chrome: sidebar, header and footer."""
from __future__ import annotations

from nicegui import ui

NAV = [
    ("ESPACIO DE TRABAJO", [
        ("/experiments", "science", "Experimentos"),
        ("/runs", "monitor_heart", "Ejecuciones"),
        ("/simulation", "smart_toy", "Simulación"),
    ]),
    ("RECURSOS", [
        ("/robots", "precision_manufacturing", "Robots"),
        ("/controllers", "tune", "Controladores"),
        ("/environments", "terrain", "Escenarios"),
        ("/agents", "model_training", "Agentes PPO"),
        ("/timing", "timer", "Timing"),
    ]),
    ("DESARROLLO", [
        ("/git", "account_tree", "Git"),
        ("/system", "settings", "Sistema"),
    ]),
]


def shell(active: str, title: str, subtitle: str = "", *, page_actions: bool = False):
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
    .studio-nav .q-btn { width:100%; min-height:40px; border-radius:8px; color:#94a2b8; }
    .q-drawer--mini .studio-nav .q-btn .block, .q-drawer--mini .studio-nav .studio-nav-group { display:none; }
    .studio-nav .nav-active { color:#9fb0ff!important; background:#222c50!important; }
    .studio-main { padding:26px 30px 50px; width:100%; max-width:none; gap:20px; }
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
    with ui.left_drawer(value=True).classes("studio-nav").props("width=210 bordered") as drawer:
        mini = {"value": False}
        def set_mini(value):
            mini["value"] = bool(value)
            drawer.props("mini mini-width=65") if mini["value"] else drawer.props(remove="mini")
        def toggle():
            set_mini(not mini["value"])
            ui.run_javascript("localStorage.setItem('legged-studio-mini', " + ("'1'" if mini["value"] else "'0'") + ")")
        async def restore_sidebar():
            try:
                value = await ui.run_javascript("return localStorage.getItem('legged-studio-mini') === '1';")
                set_mini(value)
            except Exception:
                pass
        ui.timer(0.1, restore_sidebar, once=True)
        ui.button(icon="menu", on_click=toggle).props("flat dense").classes("w-full")
        with ui.column().classes("gap-2 w-full"):
            for index, (group, items) in enumerate(NAV):
                if index:
                    ui.separator()
                ui.label(group).classes("studio-nav-group studio-muted").style("font-size:10px;letter-spacing:.7px;padding:4px 8px 0")
                for path, icon, label in items:
                    button = ui.button(label, icon=icon, on_click=lambda path=path: ui.navigate.to(path)).props("flat align=left")
                    if path == active:
                        button.classes("nav-active")
                    with button:
                        ui.tooltip(label)
    with ui.footer().classes("studio-footer items-center justify-between"):
        ui.label("STUDIO  ·  LOCAL WORKSPACE")
        ui.label("YAML SOURCE OF TRUTH    ·    ISAAC SIM RUNS EXTERNALLY")
    if page_actions:
        with ui.row().classes("studio-main studio-page-heading items-center justify-between"):
            with ui.column().classes("gap-0 studio-heading-copy"):
                ui.label(title).classes("studio-page-title")
                if subtitle:
                    ui.label(subtitle).classes("studio-muted text-body2")
            actions = ui.row().classes("studio-page-actions items-center justify-end gap-2")
        return actions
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
