"""Fixed, reusable NiceGUI robot viewer frame."""
from urllib.parse import urlencode
from uuid import uuid4
from nicegui import ui

def frame_url(name):
    return "/robot-preview/static/index.html?" + urlencode({"robot": name or "", "rev": uuid4().hex})

def robot_viewer(name):
    with ui.card().classes("studio-panel studio-robot-viewer"):
        ui.label("Visualización 3D").classes("studio-section")
        frame = ui.element("iframe").classes("studio-robot-frame").props(
            f'src="{frame_url(name)}" title="Visualización 3D del robot"')
    return frame

def reload_viewer(frame, name):
    frame.props(f'src="{frame_url(name)}"')
