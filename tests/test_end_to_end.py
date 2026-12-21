"""Train on a toy scene and evaluate the checkpoint, the way the README says to.

Runs train.py and test.py as scripts in a scratch directory laid out like the
repo (datasets/<name>/{train,val,test}/), with 6 observed and 10 predicted
steps so that any hardcoded 8/12/20 shows up.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
OBS_LEN, PRED_LEN = 6, 10
TAG = "toy-run"


def write_toy_split(path, seed, frames=30, people=4):
    """People crossing a plaza at constant speed: <frame> <person> <x> <y>, tab separated."""
    rng = np.random.default_rng(seed)
    starts = rng.uniform(0.0, 8.0, size=(people, 2))
    velocities = rng.uniform(-0.4, 0.4, size=(people, 2))
    rows = [f"{10 * frame}\t{person + 1}\t{x:.3f}\t{y:.3f}"
            for frame in range(frames)
            for person, (x, y) in enumerate(starts + frame * velocities)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")


def run_script(script, *args, cwd):
    return subprocess.run([sys.executable, str(REPO / script), *map(str, args)],
                          cwd=cwd, capture_output=True, text=True, timeout=900)


def explain(result):
    return f"exit {result.returncode}\n--- stdout\n{result.stdout[-3000:]}\n--- stderr\n{result.stderr[-3000:]}"


def toy_workdir(tmp_path_factory, name):
    """A scratch directory laid out like the repo, with a toy dataset called 'toy'."""
    work = tmp_path_factory.mktemp(name)
    for seed, split in enumerate(("train", "val", "test")):
        write_toy_split(work / "datasets" / "toy" / split / f"toy_{split}.txt", seed)
    return work


def train(work, *args):
    return run_script("train.py", "--dataset", "toy", "--obs_seq_len", OBS_LEN,
                      "--pred_seq_len", PRED_LEN, "--batch_size", 4, *args, cwd=work)


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    work = toy_workdir(tmp_path_factory, "toy")
    result = train(work, "--num_epochs", 2, "--tag", TAG)
    assert result.returncode == 0, explain(result)
    return work


def test_training_saves_a_checkpoint(trained_dir):
    run = trained_dir / "checkpoint" / TAG
    for name in ("val_best.pth", "args.pkl", "constant_metrics.pkl"):
        assert (run / name).is_file(), name


def test_evaluation_runs_end_to_end(trained_dir):
    result = run_script("test.py", "--samples", 3, "--plot_dir", "plots", cwd=trained_dir)
    assert result.returncode == 0, explain(result)
    assert re.search(rf"{TAG}\s+toy\s+robot-gru\s", result.stdout)  # checkpoint, dataset, model
    for column in ("ADE", "FDE", "collisions", "ms/scene"):
        assert column in result.stdout, column
    assert list((trained_dir / "plots").glob(f"{TAG}*.png"))


def test_evaluation_without_checkpoints_says_what_is_missing(tmp_path):
    result = run_script("test.py", cwd=tmp_path)
    assert result.returncode != 0
    assert "No checkpoints" in result.stderr


def test_the_no_robot_baseline_trains_and_evaluates(tmp_path_factory):
    work = toy_workdir(tmp_path_factory, "baseline")
    result = train(work, "--num_epochs", 1, "--no_robot", "--tag", "toy-baseline")
    assert result.returncode == 0, explain(result)
    assert "Skipping the TensorBoard model graph" not in result.stderr, explain(result)
    result = run_script("test.py", "--samples", 2, "--plot_dir", "plots", cwd=work)
    assert result.returncode == 0, explain(result)
    assert re.search(r"toy-baseline\s+toy\s+baseline\s", result.stdout), explain(result)
    assert "does not read the robot" in result.stdout  # the alternative plan cannot move it


@pytest.mark.parametrize("robot_rnn", ["lstm", "rnn"])
def test_the_other_robot_rnns_train_and_evaluate(tmp_path_factory, robot_rnn):
    work = toy_workdir(tmp_path_factory, robot_rnn)
    result = train(work, "--num_epochs", 1, "--robot_rnn", robot_rnn, "--tag", f"toy-{robot_rnn}")
    assert result.returncode == 0, explain(result)
    assert "Skipping the TensorBoard model graph" not in result.stderr, explain(result)
    result = run_script("test.py", "--samples", 2, cwd=work)
    assert result.returncode == 0, explain(result)
    assert f"toy-{robot_rnn}" in result.stdout
