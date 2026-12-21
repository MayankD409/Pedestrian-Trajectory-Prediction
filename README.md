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
- **A robot-path branch** (`model.py`). Each pedestrian gets the robot's 20
  positions relative to where that pedestrian was last seen. The branch
  therefore knows how far away the robot is from each person and in which
  direction, and moving the whole scene by a constant changes nothing. A
  bidirectional GRU (or LSTM, or plain RNN, with `--robot_rnn`) runs over each
  pedestrian's copy of the path and gives one encoding per step. The 8 past
  encodings are stacked with that pedestrian's ST-GCNN output as extra input
  channels of the TXP-CNN. The 12 planned encodings are stacked with the
  TXP-CNN output and fused by two more convolutions.
- **A no-robot baseline** (`train.py --no_robot`): the same model with the
  robot branch switched off, trained and scored the same way, to measure what
  the robot's path adds. It keeps every layer, `conv1` and `conv2` included,
  and only loses the robot encoder and the robot's input channels.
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
  plan would not. Even with that advantage, the robot-aware model does not
  beat the baseline on average (see Results).
- Every pedestrian gets the robot's path, however far away they are. The
  robot-aware model does worst on univ, the densest split, where most
  pedestrians are several metres from the stand-in. A robot branch whose
  influence fades with distance is the next thing to try.
- The pedestrian graph holds displacements only, as in Social-STGCNN, and its
  adjacency is computed from those displacements too (`seq_to_graph` in
  `utils.py`). The model is therefore not told where pedestrians are relative
  to each other, only where each one is relative to the robot.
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

`test.py` refuses checkpoints whose robot branch was trained before it read the
path relative to each pedestrian. Their weights still fit the model, but they
were trained on world coordinates, so retrain them.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eth` | `eth`, `hotel`, `univ`, `zara1` or `zara2` |
| `--obs_seq_len`, `--pred_seq_len` | 8, 12 | observed and predicted steps |
| `--robot_rnn` | `gru` | robot-path encoder: `gru` (hidden size 16), `lstm` or `rnn` (32) |
| `--no_robot` | off | train the no-robot baseline: the same model with the robot branch switched off |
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

Each row also names the model (`robot-gru`, or `baseline` for `--no_robot`)
and the seed it was trained with. With several checkpoints, a second table
averages each model's runs on each split over their seeds (mean ± standard
deviation) and gives each robot model's change against the baseline on the
same split. Its `mean` rows average over the splits every model ran on, each
split counted once, and it says which splits it left out. A pair of models is
compared only if both scored the same pedestrians.

`--plot_dir` saves one test scene per checkpoint (`--plot_scene`, default 0)
with the observed paths, the ground truth, and the mean prediction for the
robot's real plan and for an alternative plan that heads for the first
pedestrian's final position. `args.pkl` is a pickle, so only evaluate
checkpoints you made or trust.

## Results

The robot-aware model (GRU encoder) and the no-robot baseline were each
trained on every split with seeds 0 to 4. Every run used the default settings
(250 epochs) and one thread, on CPU (Apple M5 Pro). Both models are scored on
the same test pedestrians. Each cell is the mean over the five seeds ± their
standard deviation. The change is the robot-aware model's against the
baseline, negative where it is better. To reproduce:

```bash
for seed in 0 1 2 3 4; do
  for d in eth hotel univ zara1 zara2; do
    OMP_NUM_THREADS=1 python train.py --dataset $d --seed $seed --tag $d-gru-s$seed
    OMP_NUM_THREADS=1 python train.py --dataset $d --seed $seed --no_robot --tag $d-baseline-s$seed
  done
done
python test.py
```

`test.py` prints one row per checkpoint, then the summary the first table comes
from. The 50 runs are independent. On this machine a robot-aware run takes
about 15 minutes on one core and a baseline run about 4. Extra threads do not
speed up a run, so run several at once.

| Split | ADE, baseline (m) | ADE, robot-aware (m) | Change | FDE, baseline (m) | FDE, robot-aware (m) | Change |
|---|---:|---:|---:|---:|---:|---:|
| eth | 0.884 ± 0.118 | 0.938 ± 0.113 | +6.1% | 1.560 ± 0.271 | 1.529 ± 0.146 | -2.0% |
| hotel | 0.556 ± 0.128 | 0.526 ± 0.040 | -5.4% | 0.992 ± 0.264 | 0.933 ± 0.068 | -6.0% |
| univ | 0.554 ± 0.041 | 0.598 ± 0.015 | +7.9% | 1.010 ± 0.069 | 1.096 ± 0.044 | +8.5% |
| zara1 | 0.403 ± 0.023 | 0.376 ± 0.022 | -6.7% | 0.647 ± 0.053 | 0.615 ± 0.037 | -5.1% |
| zara2 | 0.350 ± 0.011 | 0.333 ± 0.019 | -4.8% | 0.568 ± 0.029 | 0.538 ± 0.034 | -5.3% |
| mean | 0.549 | 0.554 | +0.9% | 0.956 | 0.942 | -1.4% |

**The robot-aware model does not beat the baseline.**

- **Over the five splits the two are level:** +0.9% in ADE and -1.4% in FDE.
  Both gaps are well inside the spread between seeds. Welch's t-test on each
  model's five per-seed means over the splits gives p = 0.87 for ADE and 0.81
  for FDE.
- **Ahead:** the robot-aware model leads on zara1, zara2 and hotel, by 5 to 7%.
- **Behind:** it trails on univ, by 8%, and on eth's ADE.
- **No split's gap is clear of the seed-to-seed spread.** The two closest,
  with Welch's t-test on the five seeds of each model:
  - univ: a robot-aware seed scores worse than a baseline seed in 21 of the 25
    pairings (p = 0.07);
  - zara1: it scores better in 20 of 25 (p = 0.10).

| Split | Test scenes | Pedestrians scored | Collisions predicted, baseline / robot-aware | Collisions, ground truth | Forward pass, baseline / robot-aware (ms/scene) |
|---|---:|---:|---:|---:|---:|
| eth | 32 | 73 | 0.8% / 1.6% | 0.0% | 0.25 / 0.46 |
| hotel | 208 | 659 | 1.6% / 1.0% | 0.0% | 0.25 / 0.46 |
| univ | 947 | 23,387 | 20.0% / 19.8% | 1.4% | 0.27 / 0.61 |
| zara1 | 390 | 1,439 | 4.3% / 4.5% | 0.0% | 0.25 / 0.46 |
| zara2 | 841 | 4,832 | 10.3% / 14.0% | 0.0% | 0.25 / 0.47 |

Collision rates are means over the five seeds, and forward-pass times medians
over them, from `test.py`'s per-checkpoint rows.

How to read these numbers:

- **The relative path fixed what it was meant to fix.** With the robot branch
  on world coordinates (the version before this change, one run, seed 0), the
  robot-aware model scored 1.27 / 2.12 m on average. Hotel, whose test scenes
  lie outside every training scene, scored 3.35 / 5.68. The robot-aware model
  now scores 0.554 / 0.942 on average and 0.526 / 0.933 on hotel, and shifting a scene by
  a constant changes no prediction (`tests/`). The baseline, which never sees
  the robot, does as well.
- **Single seeds swing widely on the small splits.** eth has 73 test
  pedestrians and hotel 659.
  - eth: the baseline ranges from 0.74 to 1.03 m ADE across seeds, the
    robot-aware model from 0.82 to 1.12.
  - hotel: the baseline ranges from 0.42 to 0.74.

  Five seeds steady the means, but on these two splits the spread is still
  larger than the gap.
- **The seeds are not paired across the models.** Building the robot encoder
  draws from the random number generator. The same seed therefore gives the
  two models different initial weights and a different shuffling order. The
  comparison rests on the means and spreads, not on seed-by-seed differences.
- **Some runs were still improving.** 8 of the 50 runs had their best
  validation loss in the last ten epochs, three of them univ's robot-aware
  runs. Both
  models had the same budget, the default 250 epochs; a longer one might
  narrow univ's gap.
- **The robot-aware model does not keep its predictions further from the
  robot.** Its predicted futures put someone within 0.2 m of the robot about
  as often as the baseline's do. Both do so far more often than the ground
  truth, where the robot is itself a pedestrian. zara2's higher rate comes
  from one seed, at 21%.
- **The forward pass** is the median over the test scenes. The robot-aware
  model encodes the robot's path once per pedestrian, which almost doubles the
  time, and more on univ's crowds. Building a scene's graph in Python comes on
  top: a median of 1.1 ms for zara1's test scenes (three people, median),
  growing with the square of the crowd size.
- The test sets differ from Social-STGCNN's (see Limitations), so these
  numbers are not comparable with the paper's. Expect small differences on
  other machines and library versions.

## Tests

```bash
pytest
```

- `tests/test_model.py`:
  - the model's shapes;
  - that the robot encoder runs over time and keeps scenes apart;
  - that shifting the whole scene leaves the prediction unchanged;
  - that the prediction depends on where each pedestrian is relative to the
    robot;
  - that sequence lengths come from the config;
  - that every parameter is trained;
  - that the baseline ignores the robot and keeps every other layer.
- `tests/test_collision.py`: the collision check, on paths that do and do not
  collide.
- `tests/test_evaluation.py`:
  - the evaluation on hand-made scenes with known answers: a perfect predictor
    scores zero, and a robot walking beside someone collides every time;
  - that shifting a whole scene leaves the evaluation unchanged;
  - the robot stand-in rule, and that the stand-in is never a prediction
    target;
  - that the robot model and the baseline score the same pedestrians;
  - that checkpoints trained on world coordinates are refused;
  - the summary over seeds, on known numbers.
- `tests/test_end_to_end.py`: `train.py` then `test.py` on a toy scene with 6
  observed and 10 predicted steps, for each robot encoder and for the baseline.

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
