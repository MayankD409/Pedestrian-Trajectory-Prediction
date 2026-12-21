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
    """Pedestrian graph (batch, xy, obs, nodes), shared adjacency (obs, nodes, nodes) and robot paths."""
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(batch, 2, obs, nodes, generator=gen)
    a = torch.eye(nodes).repeat(obs, 1, 1)
    return v, a, robot_paths(batch, obs + pred, seed + 1)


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
    v, a, robot = scene(batch=2)
    net = make_model()
    with torch.no_grad():
        together, _ = net(v, a, robot)
        alone, _ = net(v[:1], a, robot[:1])
    assert torch.allclose(together[:1], alone, atol=1e-5)


@pytest.mark.parametrize("obs,pred", [(8, 12), (6, 10), (4, 16)])
def test_model_lengths_come_from_its_config(obs, pred):
    with torch.no_grad():
        out, _ = make_model(obs, pred)(*scene(obs=obs, pred=pred, nodes=4))
    assert out.shape == (1, 5, pred, 4)


def test_model_rejects_a_robot_path_of_the_wrong_length():
    v, a, robot = scene()
    with pytest.raises(ValueError, match="robot"):
        make_model()(v, a, robot[:, :, :-1])


def test_prediction_depends_on_the_robot_plan():
    v, a, robot = scene()
    replanned = robot.clone()
    replanned[:, :, 8:] += 2.0  # same past, different planned future
    net = make_model()
    with torch.no_grad():
        planned, _ = net(v, a, robot)
        after_replan, _ = net(v, a, replanned)
    assert not torch.allclose(planned, after_replan)


def test_unknown_robot_rnn_is_rejected():
    with pytest.raises(ValueError, match="rnn_type"):
        make_model(robot_rnn="transformer")


@pytest.mark.parametrize("kind", M.ROBOT_RNNS)
def test_every_parameter_is_trained(kind):
    v, a, robot = scene()
    net = make_model(robot_rnn=kind).train()
    out, _ = net(v, a, robot)
    target = torch.randn(12, 3, 2)
    bivariate_loss(out.permute(0, 2, 3, 1).squeeze(0), target).backward()
    untrained = [name for name, p in net.named_parameters() if p.grad is None]
    assert untrained == []
