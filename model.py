# Adapted from Social-STGCNN (Mohamed et al., CVPR 2020):
# https://github.com/abduallahmohamed/Social-STGCNN/blob/master/model.py
# Copyright (c) 2020 Abduallah Mohamed, MIT License. ConvTemporalGraphical and
# st_gcn are Social-STGCNN's adaptations of ST-GCN (Yan et al., AAAI 2018,
# https://github.com/yysijie/st-gcn), "Copyright (c) 2018, Multimedia
# Laboratary, The Chinese University of Hong Kong", BSD 2-Clause License.
# The full notices are in THIRD_PARTY_NOTICES.md.
#
# Added in this repository: RobotPathEncoder and the robot-path branch of
# social_stgcnn (the robot's path relative to each pedestrian, encoded and
# stacked with the ST-GCNN output before the TXP-CNN, and with the TXP-CNN
# output before the conv1/conv2 fusion).

from contextlib import contextmanager

import torch
import torch.nn as nn


class ConvTemporalGraphical(nn.Module):
    #Source : https://github.com/yysijie/st-gcn/blob/master/net/st_gcn.py
    r"""The basic module for applying a graph convolution.
    Args:
        in_channels (int): Number of channels in the input sequence data
        out_channels (int): Number of channels produced by the convolution
        kernel_size (int): Size of the graph convolving kernel
        t_kernel_size (int): Size of the temporal convolving kernel
        t_stride (int, optional): Stride of the temporal convolution. Default: 1
        t_padding (int, optional): Temporal zero-padding added to both sides of
            the input. Default: 0
        t_dilation (int, optional): Spacing between temporal kernel elements.
            Default: 1
        bias (bool, optional): If ``True``, adds a learnable bias to the output.
            Default: ``True``
    Shape:
        - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{in}, V)` format
        - Input[1]: Input graph adjacency matrix in :math:`(K, V, V)` format
        - Output[0]: Output graph sequence in :math:`(N, out_channels, T_{out}, V)` format
        - Output[1]: Graph adjacency matrix for output data in :math:`(K, V, V)` format
        where
            :math:`N` is a batch size,
            :math:`K` is the spatial kernel size, as :math:`K == kernel_size[1]`,
            :math:`T_{in}/T_{out}` is a length of input/output sequence,
            :math:`V` is the number of graph nodes. 
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 t_kernel_size=1,
                 t_stride=1,
                 t_padding=0,
                 t_dilation=1,
                 bias=True):
        super(ConvTemporalGraphical,self).__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        x = torch.einsum('nctv,tvw->nctw', (x, A))
        return x.contiguous(), A
    

class st_gcn(nn.Module):
    r"""Applies a spatial temporal graph convolution over an input graph sequence.
    Args:
        in_channels (int): Number of channels in the input sequence data
        out_channels (int): Number of channels produced by the convolution
        kernel_size (tuple): Size of the temporal convolving kernel and graph convolving kernel
        stride (int, optional): Stride of the temporal convolution. Default: 1
        dropout (int, optional): Dropout rate of the final output. Default: 0
        residual (bool, optional): If ``True``, applies a residual mechanism. Default: ``True``
    Shape:
        - Input[0]: Input graph sequence in :math:`(N, in_channels, T_{in}, V)` format
        - Input[1]: Input graph adjacency matrix in :math:`(K, V, V)` format
        - Output[0]: Outpu graph sequence in :math:`(N, out_channels, T_{out}, V)` format
        - Output[1]: Graph adjacency matrix for output data in :math:`(K, V, V)` format
        where
            :math:`N` is a batch size,
            :math:`K` is the spatial kernel size, as :math:`K == kernel_size[1]`,
            :math:`T_{in}/T_{out}` is a length of input/output sequence,
            :math:`V` is the number of graph nodes.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 use_mdn = False,
                 stride=1,
                 dropout=0,
                 residual=True):
        super(st_gcn,self).__init__()
        
#         print("outstg",out_channels)

        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)
        self.use_mdn = use_mdn

        self.gcn = ConvTemporalGraphical(in_channels, out_channels,
                                         kernel_size[1])
        

        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                (kernel_size[0], 1),
                (stride, 1),
                padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual = lambda x: 0

        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x

        else:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.prelu = nn.PReLU()

    def forward(self, x, A):

        res = self.residual(x)
        x, A = self.gcn(x, A)

        x = self.tcn(x) + res
        
        if not self.use_mdn:
            x = self.prelu(x)

        return x, A

# Bidirectional RNNs the robot-path encoder can use, and the hidden size each
# one used before this file was cleaned up.
ROBOT_RNNS = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}
DEFAULT_ROBOT_HIDDEN = {"gru": 16, "lstm": 32, "rnn": 32}


@contextmanager
def onednn_disabled():
    """Run without oneDNN. Its CPU LSTM kernel fails ("could not create a
    primitive") on a batch of one in no-grad mode on some builds (seen with
    torch 2.16 on Apple silicon). Evaluation runs one scene at a time, and
    tracing replays the model in no-grad mode."""
    enabled = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        yield
    finally:
        torch.backends.mkldnn.enabled = enabled


# What the robot branch reads. train.py records it in each checkpoint's
# args.pkl: checkpoints from before read the robot's world coordinates with
# weights of the same shapes, and test.py refuses them rather than misread them.
ROBOT_INPUT = "pedestrian-relative"


def robot_path_relative_to_pedestrians(robot_trajectory, obs_traj):
    """The robot's path as each pedestrian sees it: relative to where they were last observed.

    Subtracting a position from every robot position takes out the scene's
    coordinate frame, so moving everyone by the same constant changes nothing.
    Each pedestrian gets their own copy, so the encoding can tell how far away
    the robot is and in which direction. The planned steps are relative to the
    last observed position too, never to where the pedestrian will be.

    Shape:
        - robot_trajectory: (N, C, T_obs + T_pred)
        - obs_traj: pedestrian positions in (N, V, C, T_obs) format, as the data loader yields them
        - Output: (N, V, C, T_obs + T_pred)
    """
    last_seen = obs_traj[..., -1:]  # (N, V, C, 1)
    return robot_trajectory.unsqueeze(1) - last_seen


class RobotPathEncoder(nn.Module):
    """Encode the robot's path, observed and planned, one vector per time step.

    A bidirectional RNN runs along the time axis, so each step's encoding
    carries where the robot came from (forward direction) and where it plans
    to go (backward direction).

    Shape:
        - Input: robot path in (N, C, T) format, as the data loader yields it
        - Output: per-step encodings in (N, T, output_size) format
    """

    def __init__(self, rnn_type="gru", input_size=2, hidden_size=None, output_size=5):
        super().__init__()
        if rnn_type not in ROBOT_RNNS:
            raise ValueError(f"rnn_type must be one of {sorted(ROBOT_RNNS)}, got {rnn_type!r}")
        hidden_size = hidden_size or DEFAULT_ROBOT_HIDDEN[rnn_type]
        self.rnn = ROBOT_RNNS[rnn_type](input_size, hidden_size, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * hidden_size, output_size)

    def forward(self, robot_path):
        steps = robot_path.permute(0, 2, 1)  # (N, T, C): batch first, as the RNN is built
        with onednn_disabled():
            outputs, _ = self.rnn(steps)  # (N, T, 2 * hidden): both directions at every step
        return self.fc(outputs)


class social_stgcnn(nn.Module):
    """Social-STGCNN with a robot-path branch.

    The ST-GCNN embeds the pedestrians' observed motion. Each pedestrian gets
    the robot's path relative to their last observed position, encoded per
    time step: the observed part is stacked with that pedestrian's embedding
    before the TXP-CNN, and the planned part is stacked with the TXP-CNN
    output before two fusion convolutions. Only differences between positions
    reach the network, so shifting the whole scene changes nothing.

    With robot_branch=False it is the no-robot baseline: the same layers
    without the robot's channels. It takes the same arguments, so the scripts
    call both models alike, and ignores robot_trajectory and obs_traj.

    Shape:
        - v: pedestrian graph (steps between observed positions) in (N, C, T_obs, V) format
        - a: adjacency in (T_obs, V, V) format, shared by the batch
        - robot_trajectory: robot positions in (N, C, T_obs + T_pred) format
        - obs_traj: pedestrian positions in (N, V, C, T_obs) format, in the same frame as the robot's
        - Output: bivariate Gaussian parameters in (N, output_feat, T_pred, V) format
    """

    def __init__(self, n_stgcnn, n_txpcnn, input_feat=2, output_feat=5,
                 seq_len=8, pred_seq_len=12, kernel_size=3,
                 robot_rnn="gru", robot_hidden=None, robot_branch=True):
        super(social_stgcnn, self).__init__()
        self.n_stgcnn = n_stgcnn
        self.n_txpcnn = n_txpcnn
        self.input_feat = input_feat
        self.seq_len = seq_len
        self.pred_seq_len = pred_seq_len
        self.robot_branch = robot_branch
        if robot_branch:
            self.robot_encoder = RobotPathEncoder(robot_rnn, input_feat, robot_hidden, output_feat)
        # Channels the robot adds: one per observed step before the TXP-CNN,
        # one per planned step before the fusion convolutions.
        robot_obs, robot_pred = (seq_len, pred_seq_len) if robot_branch else (0, 0)

        # ST-GCNN layers
        self.st_gcns = nn.ModuleList()
        self.st_gcns.append(st_gcn(input_feat, output_feat, (kernel_size, seq_len)))
        for _ in range(1, self.n_stgcnn):
            self.st_gcns.append(st_gcn(output_feat, output_feat, (kernel_size, seq_len)))

        # TXP-CNN layers: time steps are the channels, pedestrian steps then robot steps
        self.tpcnns = nn.ModuleList()
        self.tpcnns.append(nn.Conv2d(seq_len + robot_obs, pred_seq_len, kernel_size=3, padding=1))
        for _ in range(1, self.n_txpcnn):
            self.tpcnns.append(nn.Conv2d(pred_seq_len, pred_seq_len, kernel_size=3, padding=1))
        self.tpcnn_output = nn.Conv2d(pred_seq_len, pred_seq_len, kernel_size=3, padding=1)

        self.prelus = nn.ModuleList()
        for _ in range(self.n_txpcnn):
            self.prelus.append(nn.PReLU())

        # Fusion of the predicted steps with the robot's planned steps
        self.conv1 = nn.Conv2d(pred_seq_len + robot_pred, pred_seq_len, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(pred_seq_len, pred_seq_len, kernel_size=3, padding=1)
        self.prelu = nn.PReLU()

    def _check_inputs(self, v, robot_trajectory, obs_traj):
        expected = (v.shape[0], self.input_feat, self.seq_len + self.pred_seq_len)
        if tuple(robot_trajectory.shape) != expected:
            raise ValueError(
                f"robot_trajectory must have shape (batch, coords, obs + pred steps) = {expected}, "
                f"got {tuple(robot_trajectory.shape)}")
        expected = (v.shape[0], v.shape[3], self.input_feat, self.seq_len)
        if tuple(obs_traj.shape) != expected:
            raise ValueError(
                f"obs_traj must have shape (batch, pedestrians, coords, obs steps) = {expected}, "
                f"got {tuple(obs_traj.shape)}")

    def _encode_robot(self, robot_trajectory, obs_traj):
        """Encode the robot's path once per pedestrian: (N, F, T_obs + T_pred, V)."""
        paths = robot_path_relative_to_pedestrians(robot_trajectory, obs_traj)  # (N, V, C, T)
        batch, num_peds = paths.shape[:2]
        steps = self.robot_encoder(paths.flatten(0, 1))  # (N * V, T, F): one path per pedestrian
        return steps.unflatten(0, (batch, num_peds)).permute(0, 3, 2, 1)

    def forward(self, v, a, robot_trajectory, obs_traj):
        if self.robot_branch:
            self._check_inputs(v, robot_trajectory, obs_traj)
            robot_steps = self._encode_robot(robot_trajectory, obs_traj)  # (N, F, T_obs + T_pred, V)

        for k in range(self.n_stgcnn):
            v, a = self.st_gcns[k](v, a)  # (N, F, T_obs, V)

        x = v
        if self.robot_branch:
            x = torch.cat((x, robot_steps[:, :, :self.seq_len]), dim=2)  # (N, F, 2 * T_obs, V)
        x = x.permute(0, 2, 1, 3)  # (N, steps, F, V): time steps become channels

        for k in range(self.n_txpcnn):
            x = self.prelus[k](self.tpcnns[k](x))
        x = self.tpcnn_output(x)  # (N, T_pred, F, V)

        if self.robot_branch:
            robot_future = robot_steps[:, :, self.seq_len:].permute(0, 2, 1, 3)  # (N, T_pred, F, V)
            x = torch.cat((x, robot_future), dim=1)  # (N, 2 * T_pred, F, V)
        x = self.conv2(self.prelu(self.conv1(x)))  # (N, T_pred, F, V)
        return x.permute(0, 2, 1, 3), a  # (N, F, T_pred, V)
