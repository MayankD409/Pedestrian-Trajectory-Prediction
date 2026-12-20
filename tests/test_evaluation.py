"""Checks for the evaluation script, test.py."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_evaluation_script():
    # test.py is a script; load it under another name ("test" is a stdlib package).
    spec = importlib.util.spec_from_file_location("evaluation_script", REPO / "test.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


evaluation = load_evaluation_script()


def test_plot_scene_needs_plot_dir():
    with pytest.raises(SystemExit):
        evaluation.parse_args(["--plot_scene", "3"])
