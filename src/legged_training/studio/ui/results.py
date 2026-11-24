"""Compatibility route; results are now part of Runs."""
from nicegui import ui
from legged_training.studio.monitoring import existing_runs


@ui.page("/results")
def results():
    ui.navigate.to("/runs")
