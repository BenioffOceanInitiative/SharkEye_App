"""Helpers the pages share (refactor step 8)."""
import utility

from sharkeye.settings import AppSettings
from sharkeye.storage.experiment import ExperimentStore


def experiment_store():
    """An ExperimentStore over the current results folder (resolved on each call)."""
    return ExperimentStore(utility.get_results_dir())


def get_annotation_settings(settings_obj):
    """Get annotation color, thickness, and scale from settings"""
    s = AppSettings.wrap(settings_obj)
    return s.annotation_color, s.box_thickness, s.text_thickness, s.text_scale
