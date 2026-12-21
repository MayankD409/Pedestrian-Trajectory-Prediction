"""Known-answer checks for the evaluation in test.py and the robot stand-in in utils.py."""

import argparse
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from model import social_stgcnn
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


def test_the_alternative_plan_keeps_the_past_and_ends_at_the_goal():
    robot = torch.arange(2 * (OBS_LEN + PRED_LEN), dtype=torch.float).reshape(1, 2, -1)
    plan = evaluation.straight_plan(robot, OBS_LEN, goal=(50.0, -5.0))
    assert torch.equal(plan[:, :, :OBS_LEN], robot[:, :, :OBS_LEN])
    assert torch.allclose(plan[0, :, -1], torch.tensor([50.0, -5.0]))


def test_plot_scene_needs_plot_dir():
    with pytest.raises(SystemExit):
        evaluation.parse_args(["--plot_scene", "3"])
