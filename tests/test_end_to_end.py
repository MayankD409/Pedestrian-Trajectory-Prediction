"""Train on a toy scene and evaluate the checkpoint, the way the README says to.

Runs train.py and test.py as scripts in a scratch directory laid out like the
repo (datasets/<name>/{train,val,test}/), with 6 observed and 10 predicted
steps so that any hardcoded 8/12/20 shows up.
"""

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


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    work = tmp_path_factory.mktemp("toy")
    for seed, split in enumerate(("train", "val", "test")):
        write_toy_split(work / "datasets" / "toy" / split / f"toy_{split}.txt", seed)
    result = run_script("train.py", "--dataset", "toy", "--obs_seq_len", OBS_LEN,
                        "--pred_seq_len", PRED_LEN, "--num_epochs", 2, "--batch_size", 4,
                        "--tag", TAG, cwd=work)
    assert result.returncode == 0, explain(result)
    return work


def test_training_saves_a_checkpoint(trained_dir):
    run = trained_dir / "checkpoint" / TAG
    for name in ("val_best.pth", "args.pkl", "constant_metrics.pkl"):
        assert (run / name).is_file(), name


def test_evaluation_runs_end_to_end(trained_dir):
    result = run_script("test.py", "--samples", 3, "--plot_dir", "plots", cwd=trained_dir)
    assert result.returncode == 0, explain(result)
    assert TAG in result.stdout
    for column in ("ADE", "FDE", "collisions", "ms/scene"):
        assert column in result.stdout, column
    assert list((trained_dir / "plots").glob(f"{TAG}*.png"))


def test_evaluation_without_checkpoints_says_what_is_missing(tmp_path):
    result = run_script("test.py", cwd=tmp_path)
    assert result.returncode != 0
    assert "No checkpoints" in result.stderr
