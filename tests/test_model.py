"""Shape and wiring tests for the robot-aware Social-STGCNN model."""

import pytest
import torch

import model as M
from metrics import bivariate_loss

# The robot-path encoders as the model builds them: xy in, 5 features out.
ENCODERS = {kind: (lambda kind=kind: M.RobotPathEncoder(kind, 2, None, 5)) for kind in M.ROBOT_RNNS}


def robot_paths(batch, steps=20, seed=0):
    """Random robot paths laid out as the data loader yields them: (batch, xy, time)."""
    return torch.randn(batch, 2, steps, generator=torch.Generator().manual_seed(seed))


def scene(batch=1, obs=8, pred=12, nodes=3, seed=0):
    """Pedestrian graph (batch, xy, obs, nodes), shared adjacency (obs, nodes, nodes), robot
    paths, and the pedestrians' observed positions (batch, nodes, xy, obs), which add up the
    graph's steps from random starting points, as the data loader yields them."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(batch, 2, obs, nodes, generator=gen)
    a = torch.eye(nodes).repeat(obs, 1, 1)
    starts = 3 * torch.randn(batch, nodes, 2, 1, generator=gen)
    positions = starts + v.permute(0, 3, 1, 2).cumsum(dim=3)
    return v, a, robot_paths(batch, obs + pred, seed + 1), positions


def make_model(obs=8, pred=12, **kwargs):
    return M.social_stgcnn(n_stgcnn=1, n_txpcnn=3, seq_len=obs, pred_seq_len=pred, **kwargs).eval()


@pytest.fixture(autouse=True)
def fixed_weights():
    torch.manual_seed(0)  # same initial weights on every run


@pytest.mark.parametrize("kind", ENCODERS)
def test_encoder_gives_one_encoding_per_scene_and_step(kind):
    with torch.no_grad():
        out = ENCODERS[kind]().eval()(robot_paths(3))
    assert out.shape == (3, 20, 5)


@pytest.mark.parametrize("kind", ENCODERS)
@pytest.mark.parametrize("moved_step,watched_step", [(1, 0), (0, 1)])
def test_encoder_runs_over_time(kind, moved_step, watched_step):
    # A step's encoding must change when its neighbour moves: the backward
    # direction carries step 1 into step 0, the forward direction carries
    # step 0 into step 1. An RNN that reads the batch axis as time sees each
    # step on its own, so neither encoding moves.
    path = robot_paths(1)
    moved = path.clone()
    moved[0, :, moved_step] += 1.0
    encoder = ENCODERS[kind]().eval()
    with torch.no_grad():
        before, after = encoder(path)[0, watched_step], encoder(moved)[0, watched_step]
    assert not torch.allclose(before, after)


@pytest.mark.parametrize("kind", ENCODERS)
def test_encoder_keeps_scenes_apart(kind):
    paths = robot_paths(2)
    encoder = ENCODERS[kind]().eval()
    with torch.no_grad():
        together, alone = encoder(paths), encoder(paths[:1])
    assert torch.allclose(together[:1], alone, atol=1e-6)


def test_model_output_shape_for_a_batch_of_scenes():
    with torch.no_grad():
        out, _ = make_model()(*scene(batch=2))
    assert out.shape == (2, 5, 12, 3)  # (batch, gaussian params, pred steps, pedestrians)


def test_model_keeps_scenes_apart():
    v, a, robot, positions = scene(batch=2)
    net = make_model()
    with torch.no_grad():
        together, _ = net(v, a, robot, positions)
        alone, _ = net(v[:1], a, robot[:1], positions[:1])
    assert torch.allclose(together[:1], alone, atol=1e-5)


@pytest.mark.parametrize("obs,pred", [(8, 12), (6, 10), (4, 16)])
def test_model_lengths_come_from_its_config(obs, pred):
    with torch.no_grad():
        out, _ = make_model(obs, pred)(*scene(obs=obs, pred=pred, nodes=4))
    assert out.shape == (1, 5, pred, 4)


def test_model_rejects_a_robot_path_of_the_wrong_length():
    v, a, robot, positions = scene()
    with pytest.raises(ValueError, match="robot"):
        make_model()(v, a, robot[:, :, :-1], positions)


def test_model_rejects_positions_that_do_not_match_the_graph():
    v, a, robot, positions = scene()
    with pytest.raises(ValueError, match="obs_traj"):
        make_model()(v, a, robot, positions[:, :-1])  # one pedestrian short


# Every person moved by the same constant: the shift that moved hotel's score
# from 3.35 to 0.72 m ADE when the robot branch read world coordinates.
SHIFT = torch.tensor([6.3, 9.8])[:, None]  # (xy, 1): broadcasts over the time steps


def test_shifting_the_whole_scene_leaves_the_prediction_unchanged():
    v, a, robot, positions = scene()
    net = make_model()
    with torch.no_grad():
        here, _ = net(v, a, robot, positions)
        shifted, _ = net(v, a, robot + SHIFT, positions + SHIFT)
    assert torch.allclose(here, shifted, atol=1e-5)


def test_the_prediction_depends_on_where_each_pedestrian_is():
    # Same steps, new place: the first pedestrian is now somewhere else
    # relative to the robot, and their prediction must change with it. A robot
    # branch that gives everyone the same encoding cannot tell.
    v, a, robot, positions = scene()
    moved = positions.clone()
    moved[:, 0] += torch.tensor([3.0, -2.0])[:, None]
    net = make_model()
    with torch.no_grad():
        before, _ = net(v, a, robot, positions)
        after, _ = net(v, a, robot, moved)
    assert not torch.allclose(before[..., 0], after[..., 0])


def test_prediction_depends_on_the_robot_plan():
    v, a, robot, positions = scene()
    replanned = robot.clone()
    replanned[:, :, 8:] += 2.0  # same past, different planned future
    net = make_model()
    with torch.no_grad():
        planned, _ = net(v, a, robot, positions)
        after_replan, _ = net(v, a, replanned, positions)
    assert not torch.allclose(planned, after_replan)


def test_unknown_robot_rnn_is_rejected():
    with pytest.raises(ValueError, match="rnn_type"):
        make_model(robot_rnn="transformer")


@pytest.mark.parametrize("kind", M.ROBOT_RNNS)
def test_every_parameter_is_trained(kind):
    v, a, robot, positions = scene()
    net = make_model(robot_rnn=kind).train()
    out, _ = net(v, a, robot, positions)
    target = torch.randn(12, 3, 2)
    bivariate_loss(out.permute(0, 2, 3, 1).squeeze(0), target).backward()
    untrained = [name for name, p in net.named_parameters() if p.grad is None]
    assert untrained == []


def test_the_baseline_does_not_read_the_robot():
    v, a, robot, positions = scene()
    net = make_model(robot_branch=False)
    with torch.no_grad():
        out, _ = net(v, a, robot, positions)
        elsewhere, _ = net(v, a, torch.randn_like(robot), positions + 4.0)
    assert out.shape == (1, 5, 12, 3)
    assert torch.equal(out, elsewhere)
    assert not [name for name, _ in net.named_parameters() if "robot" in name]


def test_the_baseline_keeps_every_layer_but_the_robot_channels():
    # The same layers as the robot-aware model, so a gap between the two comes
    # from the robot's path, not from two extra convolutions.
    robot_aware = {name: p.shape for name, p in make_model().named_parameters()}
    baseline = {name: p.shape for name, p in make_model(robot_branch=False).named_parameters()}
    assert set(baseline) == {name for name in robot_aware if not name.startswith("robot_encoder.")}
    changed = {name for name in baseline if baseline[name] != robot_aware[name]}
    assert changed == {"tpcnns.0.weight", "conv1.weight"}
    # Input channels: the 8 observed steps without the robot's 8, the 12
    # predicted steps without the robot's 12 planned ones.
    assert baseline["tpcnns.0.weight"][1] == 8 and baseline["conv1.weight"][1] == 12


def test_every_parameter_of_the_baseline_is_trained():
    v, a, robot, positions = scene()
    net = make_model(robot_branch=False).train()
    out, _ = net(v, a, robot, positions)
    bivariate_loss(out.permute(0, 2, 3, 1).squeeze(0), torch.randn(12, 3, 2)).backward()
    assert [name for name, p in net.named_parameters() if p.grad is None] == []
