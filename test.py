#!/usr/bin/env python3
# The evaluation protocol (sample futures from the predicted bivariate
# Gaussians and keep each pedestrian's best for ADE/FDE) follows Social-STGCNN's
# test.py (Mohamed et al., CVPR 2020):
# https://github.com/abduallahmohamed/Social-STGCNN/blob/master/test.py
# Copyright (c) 2020 Abduallah Mohamed, MIT License. The full notice is in
# THIRD_PARTY_NOTICES.md.

"""Evaluate the checkpoints train.py wrote on their dataset's test split.

For each checkpoint directory (args.pkl and val_best.pth) this prints:
  ADE, FDE    best of --samples sampled futures per pedestrian, in metres,
              the way Social-STGCNN evaluates
  collisions  share of sampled futures that put a pedestrian within
              --collision_dist of the robot at the same step, and the same
              share for the ground truth
  ms/scene    median time of one forward pass (one scene) on this machine
With several checkpoints it then averages each model's runs on each split over
their seeds, and gives each robot model's change against the no-robot baseline
(train.py --no_robot) on the same split.
With --plot_dir it also saves one test scene per checkpoint: what the model
predicts for the robot's real plan, and for a plan that heads straight for
the first pedestrian's final position.

Run it from the repository root, where datasets/ and checkpoint/ live.
"""

import argparse
import glob
import os
import pickle
import statistics
import sys
import time

import matplotlib
matplotlib.use('Agg')  # write image files, no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import torch.distributions.multivariate_normal as torchdist
from torch.utils.data import DataLoader

from collision import DEFAULT_COLLISION_DIST, check_collision
from metrics import ade, fde, nodes_rel_to_nodes_abs, seq_to_nodes
from model import ROBOT_INPUT, social_stgcnn
from utils import TrajectoryDataset

BASELINE = 'baseline'  # what the tables call a model trained with --no_robot
METRICS = ('ade', 'fde')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate the checkpoints train.py wrote.')
    parser.add_argument('--checkpoints', default='checkpoint/*',
                        help='glob of checkpoint directories (default: %(default)s)')
    parser.add_argument('--samples', type=int, default=20,
                        help='futures sampled per scene; ADE and FDE keep the best (default: %(default)s)')
    parser.add_argument('--collision_dist', type=float, default=DEFAULT_COLLISION_DIST,
                        help='robot-pedestrian distance in metres that counts as a collision (default: %(default)s)')
    parser.add_argument('--plot_dir', help='save a plot of one test scene per checkpoint here')
    parser.add_argument('--plot_scene', type=int,
                        help='index of the test scene to plot with --plot_dir (default: 0)')
    parser.add_argument('--seed', type=int, default=0, help='seed for the sampled futures (default: %(default)s)')
    opts = parser.parse_args(argv)
    if opts.samples < 1:
        parser.error('--samples must be at least 1')
    if opts.plot_scene is not None and not opts.plot_dir:
        parser.error('--plot_scene needs --plot_dir')
    return opts


def find_checkpoints(pattern):
    """Directories matching `pattern` that hold what train.py writes."""
    return sorted(path for path in glob.glob(pattern)
                  if os.path.isfile(os.path.join(path, 'args.pkl'))
                  and os.path.isfile(os.path.join(path, 'val_best.pth')))


def load_checkpoint(path):
    """Rebuild the model a checkpoint was trained with: (training args, model)."""
    # args.pkl is the argparse namespace train.py pickles. Unpickling can run
    # code, so only evaluate checkpoints you made or trust.
    with open(os.path.join(path, 'args.pkl'), 'rb') as f:
        args = pickle.load(f)
    robot_branch = not getattr(args, 'no_robot', False)
    if robot_branch and getattr(args, 'robot_input', None) != ROBOT_INPUT:
        # The weights would load: the shapes did not change, only what they mean.
        raise SystemExit(f'{path}: its robot branch was trained on the robot\'s world coordinates, '
                         'before it read the path relative to each pedestrian. Retrain it with train.py.')
    model = social_stgcnn(n_stgcnn=args.n_stgcnn, n_txpcnn=args.n_txpcnn,
                          input_feat=args.input_size, output_feat=args.output_size,
                          seq_len=args.obs_seq_len, pred_seq_len=args.pred_seq_len,
                          kernel_size=args.kernel_size, robot_rnn=getattr(args, 'robot_rnn', 'gru'),
                          robot_branch=robot_branch)
    weights = torch.load(os.path.join(path, 'val_best.pth'), map_location='cpu', weights_only=True)
    try:
        model.load_state_dict(weights)
    except RuntimeError as err:
        raise SystemExit(f'{path}: the saved weights do not fit the current model '
                         f'(saved before the robot-branch fix?). Retrain it with train.py.\n{err}')
    return args, model.eval()


def model_name(args):
    """What the tables call a checkpoint's model: the baseline, or robot-<encoder>."""
    if getattr(args, 'no_robot', False):
        return BASELINE
    return f"robot-{getattr(args, 'robot_rnn', 'gru')}"


def load_test_split(args):
    test_dir = os.path.join('datasets', args.dataset, 'test')
    if not os.path.isdir(test_dir):
        raise SystemExit(f'Test split not found: {test_dir}. Run test.py from the repository root.')
    return TrajectoryDataset(test_dir, obs_len=args.obs_seq_len, pred_len=args.pred_seq_len,
                             skip=1, norm_lap_matr=True)


def predict(model, V_obs, A_obs, robot_traj, obs_traj):
    """One forward pass on one scene: ((pred steps, peds, 5) Gaussian parameters, seconds)."""
    start = time.perf_counter()
    with torch.no_grad():
        V_pred, _ = model(V_obs.permute(0, 3, 1, 2), A_obs.squeeze(0), robot_traj, obs_traj)
    seconds = time.perf_counter() - start
    return V_pred.permute(0, 2, 3, 1).squeeze(0), seconds


def gaussian(V_pred):
    """Bivariate Gaussian over each pedestrian's next displacement, per step."""
    sx = torch.exp(V_pred[:, :, 2])
    sy = torch.exp(V_pred[:, :, 3])
    corr = torch.tanh(V_pred[:, :, 4])
    cov = torch.zeros(V_pred.shape[0], V_pred.shape[1], 2, 2)
    cov[:, :, 0, 0] = sx * sx
    cov[:, :, 0, 1] = corr * sx * sy
    cov[:, :, 1, 0] = corr * sx * sy
    cov[:, :, 1, 1] = sy * sy
    return torchdist.MultivariateNormal(V_pred[:, :, 0:2], cov)


def evaluate(model, dataset, obs_len, samples, collision_dist):
    best_ade, best_fde, seconds = [], [], []
    sample_collisions = truth_collisions = 0
    for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
        obs_traj, _, _, _, _, _, V_obs, A_obs, V_tr, _, robot_traj = batch
        V_pred, took = predict(model, V_obs, A_obs, robot_traj, obs_traj)
        seconds.append(took)
        last_obs = seq_to_nodes(obs_traj.numpy())[-1]  # (peds, 2), metres
        truth = nodes_rel_to_nodes_abs(V_tr.squeeze(0).numpy(), last_obs)  # (pred steps, peds, 2)
        robot_future = robot_traj[0, :, obs_len:].T.numpy()  # (pred steps, 2)
        truth_collisions += check_collision(robot_future, truth, collision_dist)
        futures = [nodes_rel_to_nodes_abs(sample.numpy(), last_obs)
                   for sample in gaussian(V_pred).sample((samples,))]
        sample_collisions += sum(check_collision(robot_future, f, collision_dist) for f in futures)
        for ped in range(truth.shape[1]):
            target = [truth[:, ped:ped + 1]]
            best_ade.append(min(ade([f[:, ped:ped + 1]], target, [1]) for f in futures))
            best_fde.append(min(fde([f[:, ped:ped + 1]], target, [1]) for f in futures))
    return {'scenes': len(dataset), 'peds': len(best_ade),
            'ade': float(np.mean(best_ade)), 'fde': float(np.mean(best_fde)),
            'sample_collisions': sample_collisions / (len(dataset) * samples),
            'truth_collisions': truth_collisions / len(dataset),
            'ms': 1000 * statistics.median(seconds)}


def straight_plan(robot_traj, obs_len, goal):
    """The robot's observed steps, then a straight line from its last observed position to `goal`."""
    plan = robot_traj.clone()
    start = robot_traj[0, :, obs_len - 1:obs_len]  # (2, 1)
    steps = robot_traj.shape[2] - obs_len
    fractions = torch.arange(1, steps + 1, dtype=plan.dtype) / steps
    plan[0, :, obs_len:] = start + (torch.as_tensor(goal, dtype=plan.dtype)[:, None] - start) * fractions
    return plan


def plot_scene(model, scene, obs_len, title, path):
    """Plot one scene; return how far the alternative plan moved the predicted end points, in metres."""
    obs_traj, _, _, _, _, _, V_obs, A_obs, V_tr, _, robot_traj = scene
    observed = seq_to_nodes(obs_traj.numpy())  # (obs steps, peds, 2)
    truth = nodes_rel_to_nodes_abs(V_tr.squeeze(0).numpy(), observed[-1])
    plans = {'real plan': robot_traj, 'alternative plan': straight_plan(robot_traj, obs_len, truth[-1, 0])}
    means = {name: nodes_rel_to_nodes_abs(predict(model, V_obs, A_obs, plan, obs_traj)[0][:, :, 0:2].numpy(),
                                          observed[-1])
             for name, plan in plans.items()}

    fig, ax = plt.subplots(figsize=(8, 7))
    for (name, plan), color in zip(plans.items(), ('tab:blue', 'tab:gray')):
        xy = plan[0].numpy()
        ax.plot(xy[0, :obs_len], xy[1, :obs_len], color='tab:blue', lw=2.5)
        ax.plot(xy[0, obs_len - 1:], xy[1, obs_len - 1:], color=color, lw=2.5, ls='--', label=f'robot, {name}')
    for ped in range(observed.shape[1]):
        color = f'C{ped % 8 + 1}'
        ax.plot(observed[:, ped, 0], observed[:, ped, 1], color=color, lw=1.5)
        ax.plot(truth[:, ped, 0], truth[:, ped, 1], color=color, lw=1.5, ls=':')
        ax.plot(means['real plan'][:, ped, 0], means['real plan'][:, ped, 1], color=color, lw=1.5, ls='--')
        ax.plot(means['alternative plan'][:, ped, 0], means['alternative plan'][:, ped, 1],
                color=color, lw=1.0, ls='-.', alpha=0.7)
    styles = [Line2D([], [], color='k', ls=ls, label=label) for ls, label in
              (('-', 'pedestrians, observed'), (':', 'ground truth'),
               ('--', 'predicted (mean), real plan'), ('-.', 'predicted (mean), alternative plan'))]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + styles, loc='best', fontsize=8)
    ax.set(title=title, xlabel='x (m)', ylabel='y (m)', aspect='equal')
    ax.grid(True, alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    shift = means['alternative plan'][-1] - means['real plan'][-1]
    return float(np.linalg.norm(shift, axis=1).mean())


def plot(model, dataset, opts, name, obs_len):
    index = 0 if opts.plot_scene is None else opts.plot_scene
    if not 0 <= index < len(dataset):
        raise SystemExit(f'--plot_scene {index} is out of range: the test split has {len(dataset)} scenes')
    os.makedirs(opts.plot_dir, exist_ok=True)
    path = os.path.join(opts.plot_dir, f'{name}_scene{index}.png')
    scene = [item.unsqueeze(0) for item in dataset[index]]
    shift = plot_scene(model, scene, obs_len, f'{name}: test scene {index}', path)
    if getattr(model, 'robot_branch', True):
        print(f'  saved {path}; the alternative plan moved the predicted end points by {shift:.2f} m on average')
    else:
        print(f'  saved {path}; the baseline does not read the robot, so the alternative plan cannot move it')


def summarize(rows):
    """Average each model's runs on each split over their seeds, and compare with the baseline.

    Returns one entry per (dataset, model), then one per model with dataset
    'mean': the mean over the splits every model ran on, each split counted
    once. An entry holds the number of runs, the mean ADE and FDE, their
    standard deviation over the runs (None for one run) and, for robot models,
    ade_change and fde_change: the relative change against the baseline,
    negative for lower error. The change is None when there is no baseline to
    compare with, or when the two did not score the same pedestrians.
    """
    entries = _average_over_seeds(rows)
    entries.update(_mean_over_splits(entries))
    for entry in entries.values():
        _compare_with_baseline(entry, entries, rows)
    return list(entries.values())


def _average_over_seeds(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['dataset'], row['model']), []).append(row)
    entries = {}
    for (dataset, model), group in sorted(groups.items()):
        entry = entries[dataset, model] = {'dataset': dataset, 'model': model, 'runs': len(group)}
        for metric in METRICS:
            values = [row[metric] for row in group]
            entry[metric] = statistics.mean(values)
            entry[f'{metric}_sd'] = statistics.stdev(values) if len(values) > 1 else None
    return entries


def _mean_over_splits(entries):
    models = sorted({model for _, model in entries})
    splits = sorted({dataset for dataset, _ in entries})
    shared = [split for split in splits if all((split, model) in entries for model in models)]
    if not shared:
        return {}
    means = {}
    for model in models:
        means['mean', model] = {'dataset': 'mean', 'model': model, 'runs': None, 'splits': shared}
        for metric in METRICS:
            means['mean', model][metric] = statistics.mean(entries[split, model][metric] for split in shared)
            means['mean', model][f'{metric}_sd'] = None
    return means


def _compare_with_baseline(entry, entries, rows):
    entry.update({f'{metric}_change': None for metric in METRICS}, note='')
    baseline = entries.get((entry['dataset'], BASELINE))
    if entry['model'] == BASELINE or baseline is None:
        return
    for split in entry.get('splits', [entry['dataset']]):
        scored = {(row['scenes'], row['peds']) for row in rows
                  if row['dataset'] == split and row['model'] in (entry['model'], BASELINE)}
        if len(scored) != 1:
            entry['note'] = 'scored different pedestrians from the baseline: not compared'
            return
    for metric in METRICS:
        entry[f'{metric}_change'] = entry[metric] / baseline[metric] - 1


def print_table(rows):
    header = f"{'checkpoint':<28} {'dataset':<8} {'model':<10} {'seed':>4} {'scenes':>6} {'peds':>6}" \
             f" {'ADE':>6} {'FDE':>6} {'collisions pred/truth':>22} {'ms/scene':>9}"
    print('\n' + header)
    for r in rows:
        collisions = f"{r['sample_collisions']:.1%} / {r['truth_collisions']:.1%}"
        seed = '' if r['seed'] is None else r['seed']
        print(f"{r['checkpoint']:<28} {r['dataset']:<8} {r['model']:<10} {seed:>4} {r['scenes']:>6}"
              f" {r['peds']:>6} {r['ade']:>6.3f} {r['fde']:>6.3f} {collisions:>22} {r['ms']:>9.2f}")
    print('ADE/FDE in metres, best of the sampled futures. Collisions: share of sampled futures (pred) and of'
          ' ground-truth futures (truth) with a pedestrian within the collision distance of the robot.')
    if len(rows) > 1:
        print_summary(summarize(rows))


def print_summary(summary):
    print(f"\n{'dataset':<8} {'model':<10} {'runs':>4} {'ADE':<14} {'FDE':<14} {'ADE change':>10} {'FDE change':>10}")
    for entry in summary:
        cells = [f"{entry['dataset']:<8} {entry['model']:<10} {entry['runs'] or '':>4}"]
        for metric in METRICS:
            spread = '' if entry[f'{metric}_sd'] is None else f" ± {entry[f'{metric}_sd']:.3f}"
            cells.append(f"{entry[metric]:.3f}{spread}".ljust(14))
        for metric in METRICS:
            change = entry[f'{metric}_change']
            cells.append(f"{'' if change is None else format(change, '+.1%'):>10}")
        print((' '.join(cells) + (f"  ({entry['note']})" if entry['note'] else '')).rstrip())
    print('Mean ± standard deviation over the runs (seeds) of each model on each split. Change: against the'
          ' baseline on the same split, negative for lower error; on the mean rows, between the means.')
    means = [entry for entry in summary if entry['dataset'] == 'mean']
    if means:
        covered = means[0]['splits']
        print(f"mean: over {', '.join(covered)}, each split counted once")
        left_out = sorted({entry['dataset'] for entry in summary} - set(covered) - {'mean'})
        if left_out:
            print(f"left out of the mean: {', '.join(left_out)} (not every model ran on it)")


def main(argv=None):
    opts = parse_args(argv)
    paths = find_checkpoints(opts.checkpoints)
    if not paths:
        print(f'No checkpoints match {opts.checkpoints!r}: each directory needs the args.pkl and '
              'val_best.pth that train.py writes. Train a model first, from the repository root.',
              file=sys.stderr)
        return 1
    rows = []
    for path in paths:
        name = os.path.basename(os.path.normpath(path))
        args, model = load_checkpoint(path)
        print(f'Evaluating {name} on datasets/{args.dataset}/test '
              f'({args.obs_seq_len} observed, {args.pred_seq_len} predicted steps)')
        dataset = load_test_split(args)
        torch.manual_seed(opts.seed)
        result = evaluate(model, dataset, args.obs_seq_len, opts.samples, opts.collision_dist)
        rows.append({'checkpoint': name, 'dataset': args.dataset, 'model': model_name(args),
                     'seed': getattr(args, 'seed', None), **result})
        if opts.plot_dir:
            plot(model, dataset, opts, name, args.obs_seq_len)
    print_table(rows)
    return 0


if __name__ == '__main__':
    sys.exit(main())
