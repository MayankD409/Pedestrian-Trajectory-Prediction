# Pedestrian Trajectory Prediction with Robot Awareness

Predicts where the people around a robot will walk over the next 4.8 s
(12 steps) from their last 3.2 s (8 steps), conditioned on the robot's own
path: where it has been and where it plans to go.

This is an extension of
**[Social-STGCNN](https://github.com/abduallahmohamed/Social-STGCNN)**
(Mohamed et al., CVPR 2020), not a new architecture. The spatio-temporal graph
network, the data pipeline, the loss, the metrics and the training and
evaluation scripts come from Social-STGCNN. This repository adds a robot-path
branch to that model, and the evaluation around it.

## What comes from Social-STGCNN

| Part | File | Origin |
|---|---|---|
| ST-GCNN and TXP-CNN layers (`ConvTemporalGraphical`, `st_gcn`, the `social_stgcnn` skeleton) | `model.py` | Social-STGCNN, whose graph convolution is adapted from [ST-GCN](https://github.com/yysijie/st-gcn) |
| Data loader: windowing, relative coordinates, graph with an inverse-distance kernel | `utils.py` | Social-STGCNN, whose loader is adapted from [Social GAN](https://github.com/agrimgupta92/sgan) |
| Bivariate Gaussian loss, ADE, FDE | `metrics.py` | Social-STGCNN, copied unchanged |
| Training loop | `train.py` | Social-STGCNN |
| Evaluation protocol: best of 20 sampled futures | `test.py` | Social-STGCNN |
| ETH and UCY trajectory files | `datasets/` | Social-STGCNN's copies, unchanged |

Each of these files says so in its header, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) carries the upstream license
notices.

## What this repository adds

- **A robot in pedestrian data.** ETH and UCY have no robot, so in every
  20-step window the person seen in the most frames stands in for one. They
  are taken out of the pedestrian graph, and their 8 observed and 12 future
  positions become the robot's past path and its plan (`utils.py`).
- **A robot-path branch** (`model.py`). A bidirectional GRU (or LSTM, or plain
  RNN, with `--robot_rnn`) runs over the robot's 20 positions and gives one
  encoding per step. The 8 past encodings are stacked with the ST-GCNN output
  as extra input channels of the TXP-CNN. The 12 planned encodings are stacked
  with the TXP-CNN output and fused by two more convolutions. Every pedestrian
  gets the same robot encoding.
- **Evaluation around the robot** (`test.py`, `collision.py`): how often the
  predicted futures put a pedestrian within 0.2 m of the robot (the TrajNet++
  collision threshold), next to the same rate for the ground truth; the time of
  one forward pass; and a plot of how the predictions change when the robot's
  plan is replaced by one that heads for a pedestrian.
- **Tests** for the model wiring, the collision check, and a train-then-evaluate
  run (`tests/`).

### Limitations

- The "robot" is a pedestrian, and its plan is the path that person really
  walked. The model therefore sees one agent's true future, which can carry
  information (a group walking together, for instance) that a real robot's
  plan would not.
- The pedestrian graph holds displacements only, as in Social-STGCNN, while the
  robot branch sees the robot's absolute positions and gives everyone the same
  encoding. The model is not told where each pedestrian is relative to the
  robot, and the absolute positions tie the robot branch to each scene's
  coordinate frame, which hurts on scenes unlike the training ones (see
  Results). Robot-relative inputs per pedestrian would be the natural next
  step.
- A window is kept only if the stand-in and at least two other people are
  present for all 20 steps, and the stand-in is not scored. The test sets are
  therefore smaller than Social-STGCNN's, and the numbers are not comparable
  with the paper's.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.11 and PyTorch 2.16 on CPU.

## Data

`datasets/` holds the five leave-one-out splits, `eth` and `hotel` (ETH) and
`univ`, `zara1` and `zara2` (UCY), each with `train/`, `val/` and `test/`
folders; `datasets/raw/` holds the per-scene files they are built from. Each
line is `<frame> <person> <x> <y>`, tab separated, with positions in metres and
one step every 0.4 s. The files are byte-identical to the copies in the
Social-STGCNN repository: the leave-one-out splits Social GAN and Social-STGCNN
evaluate on. They fall under the original datasets' terms, not this
repository's license: ETH is from Pellegrini et al., ICCV 2009, and UCY from
Lerner et al., Eurographics 2007.

Checkpoints are not in the repository; `train.py` writes them.

## Training

```bash
python train.py --dataset eth --tag eth-gru
```

This writes `checkpoint/<tag>/`: `val_best.pth` (the weights with the best
validation loss), `args.pkl` (the arguments, which `test.py` rebuilds the model
from), `metrics.pkl`, `constant_metrics.pkl` and TensorBoard logs in `logs/`.
Building the spatio-temporal graphs takes about a minute before the first
epoch. Run the scripts from the repository root.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eth` | `eth`, `hotel`, `univ`, `zara1` or `zara2` |
| `--obs_seq_len`, `--pred_seq_len` | 8, 12 | observed and predicted steps |
| `--robot_rnn` | `gru` | robot-path encoder: `gru` (hidden size 16), `lstm` or `rnn` (32) |
| `--n_stgcnn`, `--n_txpcnn` | 1, 3 | ST-GCNN and TXP-CNN layers |
| `--num_epochs` | 250 | training epochs |
| `--batch_size` | 128 | scenes per gradient step (scenes run one at a time; their losses are averaged) |
| `--lr`, `--use_lrschd`, `--lr_sh_rate` | 0.01, off, 150 | SGD learning rate and optional step decay |
| `--seed` | 0 | seed for the initial weights and the shuffling |
| `--tag` | `3lyr-gru-eth-ct` | name of the checkpoint folder |

Watch training with `tensorboard --logdir checkpoint/<tag>/logs`.

## Evaluation

```bash
python test.py
```

```bash
python test.py --checkpoints 'checkpoint/eth-*' --plot_dir plots
```

`test.py` evaluates every checkpoint folder that matches `--checkpoints`
(default `checkpoint/*`) on the test split of the dataset it was trained on,
with the sequence lengths it was trained with, and prints:

- **ADE / FDE**: average and final displacement error in metres, best of
  `--samples` (20) futures sampled from the predicted Gaussians, the way
  Social-STGCNN evaluates.
- **collisions pred / truth**: the share of sampled futures, and of
  ground-truth futures, in which a pedestrian comes within `--collision_dist`
  (0.2 m) of the robot at the same step.
- **ms/scene**: the median time of one forward pass on one scene, on the
  machine you run it on.

`--plot_dir` saves one test scene per checkpoint (`--plot_scene`, default 0)
with the observed paths, the ground truth, and the mean prediction for the
robot's real plan and for an alternative plan that heads for the first
pedestrian's final position. `args.pkl` is a pickle, so only evaluate
checkpoints you made or trust.

## Results

One run per split with the default settings (GRU encoder, 250 epochs,
seed 0), on CPU (Apple M5 Pro). To reproduce:

```bash
for d in eth hotel univ zara1 zara2; do python train.py --dataset $d --tag $d-gru; done
python test.py
```

| Split | Test scenes | Pedestrians scored | ADE (m) | FDE (m) | Collisions, predicted / ground truth | Forward pass (ms/scene) |
|---|---:|---:|---:|---:|---:|---:|
| eth | 32 | 73 | 1.41 | 2.45 | 2.5% / 0.0% | 0.34 |
| hotel | 208 | 659 | 3.35 | 5.68 | 5.6% / 0.0% | 0.34 |
| univ | 947 | 23,387 | 0.85 | 1.33 | 19.5% / 1.4% | 0.39 |
| zara1 | 390 | 1,439 | 0.38 | 0.58 | 4.8% / 0.0% | 0.33 |
| zara2 | 841 | 4,832 | 0.35 | 0.57 | 10.1% / 0.0% | 0.34 |
| mean | | | 1.27 | 2.12 | | |

How to read these numbers:

- They come from single, untuned runs, with no robot-free baseline trained
  alongside, so they do not show whether the robot branch helps. The test sets
  also differ from Social-STGCNN's (see Limitations), so the numbers are not
  comparable with the paper's.
- The robot branch reads the robot's absolute world coordinates, and that is
  what sinks hotel and part of eth. Hotel's test scenes lie mostly below
  y = -3.2 m, outside every training scene. Shifting hotel's robot paths by a
  constant (6.3, 9.8) m changes nothing the model could use, since it sees
  pedestrians only as displacements, yet it brings hotel from 3.35 / 5.68 to
  0.72 / 1.32 (eth: from 1.41 / 2.45 to 1.30 / 2.25). Giving the encoder the
  robot's path relative to its own position would remove this dependence.
- Collisions count futures that put someone within 0.2 m of the robot, which
  in this data is itself a pedestrian; the ground truth almost never does.
- The forward pass is the median over the test scenes. Building a scene's
  graph in Python comes on top: a median of 1.1 ms for zara1's test scenes
  (three people, median), growing with the square of the crowd size.
- Expect small differences on other machines and library versions.

## Tests

```bash
pytest
```

- `tests/test_model.py`: the model's shapes, that the robot encoder runs over
  time and keeps scenes apart, that sequence lengths come from the config, and
  that every parameter is trained.
- `tests/test_collision.py`: the collision check, on paths that do and do not
  collide.
- `tests/test_evaluation.py`: the evaluation on hand-made scenes with known
  answers (a perfect predictor scores zero; a robot walking beside someone
  collides every time) and the robot stand-in rule.
- `tests/test_end_to_end.py`: `train.py` then `test.py` on a toy scene with 6
  observed and 10 predicted steps, for each robot encoder.

## Project structure

```
├── model.py             Social-STGCNN with the robot-path branch
├── utils.py             data loader and graph construction, with the robot stand-in
├── utils_newds.py       experimental loader variant, not used by train.py or test.py
├── metrics.py           loss, ADE and FDE (from Social-STGCNN, unchanged)
├── collision.py         robot-pedestrian collision check
├── train.py             training
├── test.py              evaluation
├── tests/               pytest suite
├── datasets/            ETH and UCY splits
├── LICENSE              MIT, for this repository's code
└── THIRD_PARTY_NOTICES.md   licenses of the code and data this builds on
```

## License and citation

The code in this repository is under the MIT License ([LICENSE](LICENSE)). It
builds on Social-STGCNN (MIT), ST-GCN (BSD 2-Clause) and Social GAN (MIT),
whose notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). If you
use this code, please cite Social-STGCNN:

```bibtex
@inproceedings{mohamed2020social,
  title={Social-STGCNN: A Social Spatio-Temporal Graph Convolutional Neural Network for Human Trajectory Prediction},
  author={Mohamed, Abduallah and Qian, Kun and Elhoseiny, Mohamed and Claudel, Christian},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={14424--14432},
  year={2020}
}
```
