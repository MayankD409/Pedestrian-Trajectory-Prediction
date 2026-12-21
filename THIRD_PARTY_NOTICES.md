# Third-party notices

This repository builds on the projects below. Their copyright and license
notices are reproduced here, as their licenses require. Everything else in the
repository is under the MIT License in [LICENSE](LICENSE).

## Social-STGCNN

<https://github.com/abduallahmohamed/Social-STGCNN>. Mohamed, Qian, Elhoseiny
and Claudel, "Social-STGCNN: A Social Spatio-Temporal Graph Convolutional
Neural Network for Human Trajectory Prediction", CVPR 2020.

Used in `metrics.py` (unchanged), in `model.py`, `utils.py`, `utils_newds.py`,
`train.py` and `test.py` (adapted), and for the trajectory files in
`datasets/` (unchanged copies).

```text
MIT License

Copyright (c) 2020 Abduallah Mohamed

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ST-GCN

<https://github.com/yysijie/st-gcn>. Yan, Xiong and Lin, "Spatial Temporal
Graph Convolutional Networks for Skeleton-Based Action Recognition", AAAI 2018.

Used in `ConvTemporalGraphical` and `st_gcn` in `model.py`, which
Social-STGCNN adapted from ST-GCN's `net/utils/tgcn.py` and `net/st_gcn.py`.

```text
Copyright (c) 2018, Multimedia Laboratary, The Chinese University of Hong Kong
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Social GAN

<https://github.com/agrimgupta92/sgan>. Gupta, Johnson, Fei-Fei, Savarese and
Alahi, "Social GAN: Socially Acceptable Trajectories with Generative
Adversarial Networks", CVPR 2018.

Used in `read_file`, `poly_fit` and the windowing in `TrajectoryDataset`
(`utils.py`, `utils_newds.py`), which Social-STGCNN adapted from Social GAN's
`sgan/data/trajectories.py`.

```text
The MIT License (MIT)

Copyright (c) 2018 Agrim Gupta, Justin Johnson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ETH and UCY trajectory data

The files in `datasets/` are the ETH (`eth`, `hotel`) and UCY (`univ`,
`zara1`, `zara2`) pedestrian trajectories in the leave-one-out train/val/test
splits that Social GAN and Social-STGCNN evaluate on, byte-identical to the
copies in the Social-STGCNN repository.
They are not covered by this repository's license: the terms of the original
datasets apply. Work that uses them should cite:

- Pellegrini, Ess, Schindler and Van Gool, "You'll Never Walk Alone: Modeling
  Social Behavior for Multi-target Tracking", ICCV 2009 (ETH).
- Lerner, Chrysanthou and Lischinski, "Crowds by Example", Computer Graphics
  Forum (Eurographics) 2007 (UCY).
