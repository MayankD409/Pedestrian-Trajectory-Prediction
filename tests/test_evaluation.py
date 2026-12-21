"""Known-answer checks for the evaluation in test.py and the robot stand-in in utils.py."""

import argparse
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from model import ROBOT_INPUT, social_stgcnn
from utils import TrajectoryDataset

REPO = Path(__file__).resolve().parents[1]
OBS_LEN, PRED_LEN = 8, 12


def load_evaluation_script():
    # test.py is a script; load it under another name ("test" is a stdlib package).
    spec = importlib.util.spec_from_file_location("evaluation_script", REPO / "test.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


evaluation = load_evaluation_script()


class ConstantVelocity(nn.Module):
    """Predicts that everyone keeps their last observed step, with almost no spread."""

    def forward(self, v, a, robot_traj, obs_traj):
        last_step = v[:, :, -1:, :].expand(-1, -1, PRED_LEN, -1)  # (1, 2, pred, peds)
        log_sigma = torch.full_like(last_step, -10.0)
        corr = torch.zeros_like(last_step[:, :1])
        return torch.cat((last_step, log_sigma, corr), dim=1), a


def write_scene(folder, people, frames=30):
    """people: {person id: (start xy, step xy, first frame, last frame)}; straight-line walkers."""
    rows = []
    for frame in range(frames):
        for person, (start, step, first, last) in people.items():
            if first <= frame <= last:
                x, y = np.add(start, np.multiply(frame, step))
                rows.append(f"{10 * frame}\t{person}\t{x:.4f}\t{y:.4f}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scene.txt").write_text("\n".join(rows) + "\n")
    return TrajectoryDataset(str(folder), obs_len=OBS_LEN, pred_len=PRED_LEN)


def everyone(people, frames=30):
    return {person: (start, step, 0, frames - 1) for person, (start, step) in people.items()}


def test_a_perfect_predictor_scores_zero(tmp_path):
    dataset = write_scene(tmp_path, everyone({
        1: ((0.0, 0.0), (0.3, 0.0)),     # the robot stand-in: lowest id seen in every frame
        2: ((0.0, 3.0), (0.3, 0.1)),
        3: ((8.0, 0.0), (-0.2, 0.2)),
        4: ((2.0, 8.0), (0.1, -0.3)),
    }))
    result = evaluation.evaluate(ConstantVelocity(), dataset, OBS_LEN, samples=3, collision_dist=0.2)
    assert result["scenes"] == len(dataset) > 0
    assert result["peds"] == 3 * len(dataset)  # the stand-in is not scored
    assert result["ade"] < 1e-3 and result["fde"] < 1e-3
    assert result["sample_collisions"] == 0 and result["truth_collisions"] == 0


def test_a_robot_walking_beside_a_pedestrian_collides_every_time(tmp_path):
    dataset = write_scene(tmp_path, everyone({
        1: ((0.0, 0.0), (0.3, 0.0)),     # the robot stand-in
        2: ((0.0, 0.1), (0.3, 0.0)),     # 0.1 m beside it the whole way
        3: ((8.0, 8.0), (-0.2, 0.1)),
        4: ((9.0, 0.0), (0.0, 0.3)),
    }))
    result = evaluation.evaluate(ConstantVelocity(), dataset, OBS_LEN, samples=3, collision_dist=0.2)
    assert result["truth_collisions"] == 1.0
    assert result["sample_collisions"] == 1.0


def test_shifting_a_whole_scene_leaves_the_evaluation_unchanged(tmp_path):
    # Moving every person, the robot stand-in included, by the same constant
    # changes nothing the model may depend on: no one's motion, no one's place
    # relative to anyone else. The constant is the shift that moved hotel's
    # score from 3.35 to 0.72 m ADE when the robot branch read world coordinates.
    people = everyone({
        1: ((0.0, 0.0), (0.3, 0.0)),     # the robot stand-in
        2: ((0.0, 3.0), (0.3, 0.1)),
        3: ((8.0, 0.0), (-0.2, 0.2)),
        4: ((2.0, 8.0), (0.1, -0.3)),
    })
    shifted = {person: (np.add(start, (6.3, 9.8)), step, first, last)
               for person, (start, step, first, last) in people.items()}
    torch.manual_seed(0)
    net = social_stgcnn(n_stgcnn=1, n_txpcnn=3, seq_len=OBS_LEN, pred_seq_len=PRED_LEN).eval()
    results = []
    for folder, scene in (("original", people), ("shifted", shifted)):
        dataset = write_scene(tmp_path / folder, scene)
        torch.manual_seed(1)  # the same sampled futures for both
        result = evaluation.evaluate(net, dataset, OBS_LEN, samples=5, collision_dist=0.2)
        results.append({key: value for key, value in result.items() if key != "ms"})
    assert results[0] == pytest.approx(results[1], rel=1e-5, abs=1e-6)


def test_the_person_seen_in_the_most_frames_stands_in_for_the_robot(tmp_path):
    dataset = write_scene(tmp_path, {
        1: ((0.0, 0.0), (0.3, 0.0), 0, 9),      # leaves early: not a full path, dropped
        2: ((1.0, 1.0), (0.1, 0.2), 0, 29),     # lowest id seen in every frame: the robot
        3: ((5.0, 0.0), (0.0, 0.3), 0, 29),
        4: ((0.0, 6.0), (0.2, -0.1), 0, 29),
    })
    obs_traj, pred_traj = dataset[0][0], dataset[0][1]
    robot_traj = dataset[0][10]
    expected_robot = np.array([[1.0 + 0.1 * f for f in range(OBS_LEN + PRED_LEN)],
                               [1.0 + 0.2 * f for f in range(OBS_LEN + PRED_LEN)]])
    np.testing.assert_allclose(robot_traj.numpy(), expected_robot, atol=1e-4)
    assert obs_traj.shape[0] == pred_traj.shape[0] == 2  # people 3 and 4
    np.testing.assert_allclose(obs_traj[:, :, 0].numpy(), [[5.0, 0.0], [0.0, 6.0]], atol=1e-4)


def test_the_stand_in_is_never_a_prediction_target(tmp_path):
    # Person 1 stands in for the robot while seen in all 20 frames of a window;
    # once they leave, person 2 takes over. Whoever stands in must not also be
    # one of the people whose future the model is asked for.
    people = {
        1: ((0.0, 0.0), (0.3, 0.0), 0, 21),
        2: ((1.0, 1.0), (0.1, 0.2), 0, 29),
        3: ((5.0, 0.0), (0.0, 0.3), 0, 29),
        4: ((0.0, 6.0), (0.2, -0.1), 0, 29),
        5: ((9.0, 9.0), (-0.3, -0.1), 0, 29),
    }
    dataset = write_scene(tmp_path, people)

    def path(person, first_frame):
        start, step, _, _ = people[person]
        frames = np.arange(first_frame, first_frame + OBS_LEN + PRED_LEN)
        return np.add(start, np.outer(frames, step)).T  # (xy, steps)

    assert len(dataset) == 11  # windows starting at frames 0 to 10
    for first_frame, scene in enumerate(dataset):
        obs_traj, pred_traj, robot_traj = scene[0], scene[1], scene[10]
        stand_in = 1 if first_frame <= 2 else 2  # person 1's last frame is 21
        np.testing.assert_allclose(robot_traj.numpy(), path(stand_in, first_frame), atol=1e-4)
        scored = torch.cat((obs_traj, pred_traj), dim=2).numpy()  # (peds, xy, steps)
        assert len(scored) == (4 if stand_in == 1 else 3)  # once partly seen, person 1 is dropped
        assert not any(np.allclose(person, path(stand_in, first_frame), atol=1e-4) for person in scored)


def checkpoint_args(**fields):
    """Training arguments as train.py pickles them, without what later versions add."""
    return argparse.Namespace(dataset="toy", n_stgcnn=1, n_txpcnn=3, input_size=2, output_size=5,
                              obs_seq_len=OBS_LEN, pred_seq_len=PRED_LEN, kernel_size=3,
                              robot_rnn="gru", **fields)


def write_checkpoint(folder, args, net):
    """A checkpoint directory as train.py writes it: args.pkl and val_best.pth."""
    folder.mkdir(parents=True)
    with open(folder / "args.pkl", "wb") as f:
        pickle.dump(args, f)
    torch.save(net.state_dict(), folder / "val_best.pth")
    return str(folder)


def test_checkpoints_whose_robot_branch_read_world_coordinates_are_refused(tmp_path):
    # Their weights still fit the model, so only the saved arguments can tell
    # that the robot branch was trained on the robot's world coordinates.
    net = social_stgcnn(n_stgcnn=1, n_txpcnn=3, seq_len=OBS_LEN, pred_seq_len=PRED_LEN)
    path = write_checkpoint(tmp_path / "before", checkpoint_args(), net)
    with pytest.raises(SystemExit, match="world coordinates"):
        evaluation.load_checkpoint(path)


def test_the_robot_model_and_the_baseline_score_the_same_pedestrians(tmp_path, monkeypatch):
    # test.py builds each checkpoint's test split from its saved arguments.
    # With the robot branch on or off, that must give the same windows and the
    # same people, the stand-in left out of both.
    monkeypatch.chdir(tmp_path)  # test.py reads datasets/<name>/test from where it runs
    write_scene(tmp_path / "datasets" / "toy" / "test", everyone({
        1: ((0.0, 0.0), (0.3, 0.0)),     # the robot stand-in
        2: ((0.0, 3.0), (0.3, 0.1)),
        3: ((8.0, 0.0), (-0.2, 0.2)),
        4: ((2.0, 8.0), (0.1, -0.3)),
    }))
    targets, results = {}, {}
    for name, robot_branch in (("robot", True), ("baseline", False)):
        net = social_stgcnn(n_stgcnn=1, n_txpcnn=3, seq_len=OBS_LEN, pred_seq_len=PRED_LEN,
                            robot_branch=robot_branch)
        saved = checkpoint_args(robot_input=ROBOT_INPUT, no_robot=not robot_branch)
        args, model = evaluation.load_checkpoint(write_checkpoint(tmp_path / name, saved, net))
        dataset = evaluation.load_test_split(args)
        targets[name] = dataset.pred_traj
        results[name] = evaluation.evaluate(model, dataset, OBS_LEN, samples=2, collision_dist=0.2)
    assert torch.equal(targets["robot"], targets["baseline"])
    assert results["robot"]["scenes"] == results["baseline"]["scenes"] > 0
    assert results["robot"]["peds"] == results["baseline"]["peds"] == 3 * results["robot"]["scenes"]


def result_row(dataset, model, seed, ade, fde, peds=10):
    """One evaluated checkpoint, as test.py's main() collects them."""
    return {"checkpoint": f"{dataset}-{model}-s{seed}", "dataset": dataset, "model": model, "seed": seed,
            "scenes": 4, "peds": peds, "ade": ade, "fde": fde}


def test_runs_are_averaged_over_seeds_and_compared_with_the_baseline():
    rows = [result_row("eth", "baseline", 0, 1.0, 2.0), result_row("eth", "baseline", 1, 1.2, 2.2),
            result_row("eth", "robot-gru", 0, 0.9, 1.9), result_row("eth", "robot-gru", 1, 0.9, 1.7),
            result_row("zara1", "baseline", 0, 0.5, 1.0), result_row("zara1", "robot-gru", 0, 0.6, 1.0)]
    summary = {(entry["dataset"], entry["model"]): entry for entry in evaluation.summarize(rows)}
    eth = summary["eth", "robot-gru"]
    assert eth["runs"] == 2
    assert (eth["ade"], eth["fde"]) == (pytest.approx(0.9), pytest.approx(1.8))
    assert summary["eth", "baseline"]["ade_sd"] == pytest.approx(0.1414, abs=1e-4)
    assert summary["zara1", "baseline"]["ade_sd"] is None  # one run: no spread to report
    assert eth["ade_change"] == pytest.approx(0.9 / 1.1 - 1)  # 18% lower than the baseline
    assert summary["zara1", "robot-gru"]["ade_change"] == pytest.approx(0.2)  # 20% higher
    assert summary["eth", "baseline"]["ade_change"] is None
    # Each split counts once in the mean, however many runs it has.
    mean = summary["mean", "robot-gru"]
    assert (mean["ade"], mean["fde"]) == (pytest.approx(0.75), pytest.approx(1.4))
    assert mean["ade_change"] == pytest.approx(0.75 / 0.8 - 1)


def test_the_mean_says_which_splits_it_left_out(capsys):
    # A split that not every model ran on drops out of every model's mean, so
    # the means stay comparable; the table must say so, or a failed run would
    # pass for a five-split mean.
    rows = [result_row("eth", "baseline", 0, 1.0, 2.0), result_row("eth", "robot-gru", 0, 0.9, 1.9),
            result_row("zara1", "baseline", 0, 0.5, 1.0)]
    summary = evaluation.summarize(rows)
    means = {entry["model"]: entry for entry in summary if entry["dataset"] == "mean"}
    assert means["baseline"]["splits"] == means["robot-gru"]["splits"] == ["eth"]
    assert means["baseline"]["ade"] == pytest.approx(1.0)
    evaluation.print_summary(summary)
    out = capsys.readouterr().out
    assert "mean: over eth" in out
    assert "left out of the mean: zara1" in out


def test_models_that_scored_different_pedestrians_are_not_compared():
    rows = [result_row("eth", "baseline", 0, 1.0, 2.0, peds=10),
            result_row("eth", "robot-gru", 0, 0.9, 1.9, peds=12)]
    summary = {(entry["dataset"], entry["model"]): entry for entry in evaluation.summarize(rows)}
    assert summary["eth", "robot-gru"]["ade_change"] is None
    assert "different pedestrians" in summary["eth", "robot-gru"]["note"]


def test_the_alternative_plan_keeps_the_past_and_ends_at_the_goal():
    robot = torch.arange(2 * (OBS_LEN + PRED_LEN), dtype=torch.float).reshape(1, 2, -1)
    plan = evaluation.straight_plan(robot, OBS_LEN, goal=(50.0, -5.0))
    assert torch.equal(plan[:, :, :OBS_LEN], robot[:, :, :OBS_LEN])
    assert torch.allclose(plan[0, :, -1], torch.tensor([50.0, -5.0]))


def test_plot_scene_needs_plot_dir():
    with pytest.raises(SystemExit):
        evaluation.parse_args(["--plot_scene", "3"])
