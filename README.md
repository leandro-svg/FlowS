<h1 align="center">FlowS: One-Step Motion Prediction via Local Transport Conditioning</h1>

<p align="center">
  Leandro Di Bella · Bruno Cornelis · Adrian Munteanu<br>
  Vrije Universiteit Brussel (ETRO) and imec<br>
  <b>IEEE Robotics and Automation Letters (RA-L), 2026</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/IEEE%20RA--L-2026-00629B" alt="IEEE RA-L 2026">
  <a href="https://arxiv.org/abs/2604.26065"><img src="https://img.shields.io/badge/arXiv-2604.26065-b31b1b" alt="arXiv"></a>
  <a href="https://leandro-svg.github.io/FlowS/"><img src="https://img.shields.io/badge/Project-page-F47B2A" alt="Project page"></a>
  <a href="https://leandro-svg.github.io/FlowS/#video"><img src="https://img.shields.io/badge/Video-100%20s-151B28" alt="Video"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4D7CFE" alt="MIT License"></a>
</p>

<p align="center">
  <img src="docs/static/img/teaser.gif" width="100%" alt="FlowS on real Waymo scenes: learned anchors move to their predictions in one step">
  <br>
  <sub>Real WOMD validation scenes. <b>Blue:</b> the 64 learned anchors per agent. <b>Orange:</b> FlowS after one step, with 6 trajectories kept per agent. <b>Dashed:</b> ground truth.</sub>
</p>

FlowS predicts the future motion of traffic agents with a single network evaluation. One-step integration is accurate when the transport problem is local, and FlowS makes it local with two parts:

- **Learned prior.** A scene-conditioned network proposes *K* anchor trajectories per agent, each already close to a plausible future.
- **Step-consistent displacement field.** A field *s(X, t, d, c)* predicts the displacement over a step of size *d*. Two small steps must agree with one large step, so a single step at *d* = 1 keeps the accuracy of many.

<p align="center"><img src="docs/static/img/arch.png" width="100%" alt="FlowS pipeline: scene, scene encoder, learned prior with 64 anchors, one step, 6 predictions"></p>

| **0.4703** | **0.4804** | **13 ms** | **1 step** |
|:---:|:---:|:---:|:---:|
| mAP, WOMD test (ensemble) | Soft mAP, WOMD test (ensemble) | per scene on one A100 | within 0.002 mAP of 16 steps |

## How it works

From scene-agnostic Gaussian noise, one step has to find the right behaviour and then travel a long way. The learned prior starts each prediction near a plausible future, which shortens the mean distance to the true future by 36%. The single step is then a short correction.

<p align="center"><img src="docs/static/img/prior.png" width="88%" alt="Gaussian start versus learned prior on a forking road"></p>

The displacement field is trained along the straight path from anchor to future, so that two steps of size *d* land where one step of size 2*d* lands. At inference, one step with *d* = 1 maps each anchor to its prediction.

<p align="center"><img src="docs/static/img/consistency.png" width="100%" alt="A straight anchored path, two half steps equal one step, inference in one step"></p>

## Results

On the WOMD test set, the FlowS ensemble has the best Soft mAP and mAP among the published methods compared in the paper. The ensemble combines 6 independently trained models; the ring marks the single model.

<p align="center"><img src="docs/static/img/leaderboard.png" width="100%" alt="WOMD test leaderboard: Soft mAP and mAP"></p>

Waymo Open Motion Dataset (WOMD), one inference step:

| Split | Model | mAP | Soft mAP | minADE | minFDE | Miss rate |
|---|---|---|---|---|---|---|
| Validation | FlowS | 0.4508 | – | 0.5751 | 1.1702 | – |
| Test | FlowS | 0.4512 | 0.4658 | 0.5756 | 1.1715 | 0.1182 |
| Test | FlowS, ensemble | 0.4703 | 0.4804 | 0.5558 | 1.1294 | 0.1117 |

The validation row is the mean over independently trained runs. A single run varies by about ±0.002 mAP.

One step keeps FlowS fast: about 13 ms per scene on one A100, against 20 ms for MTR under the same protocol. Sixteen steps instead of one change mAP by only 0.0017.

<p align="center"><img src="docs/static/img/speed.png" width="100%" alt="Latency: MTR versus FlowS per scene, and FlowS with 16 steps versus 1 step"></p>

<p align="center"><img src="docs/static/img/scenes.png" width="100%" alt="Six Waymo validation scenes with one-step FlowS predictions and ground truth"><br>
<sub>Hand-picked WOMD validation scenes. <b>Orange:</b> the 6 FlowS trajectories per agent, from one network evaluation. <b>Dashed:</b> ground truth.</sub></p>

## Installation

Tested with Python 3.11, PyTorch 2.1.2, CUDA 12.1 and TensorFlow 2.13 (needed by the Waymo metrics), on A100 and RTX 4090 GPUs.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install tensorflow==2.13.0
pip install -r setup/requirements.txt

# compile the CUDA operators: 8.0 = A100, 8.9 = RTX 4090
TORCH_CUDA_ARCH_LIST="8.0;8.9" bash runner/scripts/build_ops.sh
```

If pip reports a version conflict with `waymo-open-dataset-tf-2-12-0`, install that package with `--no-deps`.

The scripts in `runner/scripts` activate `.venv` on their own. They read two optional variables: `FLOWS_VENV` for another environment, and `FLOWS_MODULES` for the modules to load on a cluster with Lmod.

## Data

1. Download the WOMD v1.3.0 scenario files from the [Waymo website](https://waymo.com/open/download/) into `data/waymo/scenario/`, with the folders `training`, `validation`, `testing`, `validation_interactive` and `testing_interactive`.
2. Convert them:

   ```bash
   bash runner/scripts/preprocess.sh
   ```

This writes the `processed_scenarios_*` folders and index files to `data/waymo/`. Evaluation needs only the validation split.

The anchor files `data/waymo/cluster_{16,32,64}_center_dict.pkl` are included. The 64-anchor file comes from [MTR](https://github.com/sshaoshuai/MTR); the other two are made from it with `setup/make_cluster_centers.py`.

## Evaluation

A run folder contains `*_updated.yaml` and `ckpt/best_model.pth`.

```bash
RUN=output/waymo/flows/<run>

bash runner/scripts/eval.sh $RUN                  # one step, full validation set
bash runner/scripts/eval.sh $RUN --interactive    # interactive split, joint metrics
bash runner/scripts/sweep_steps.sh $RUN           # 1, 2, 4, 8 and 16 steps
bash runner/scripts/sweep_anchors.sh $RUN         # 3 to 64 anchors at inference
bash runner/scripts/ensemble.sh val <run> <run> ...
```

The last metric line reads `minADE & minFDE & MissRate & mAP`. Leave `--nms_radius`, `--prior_tau` and `--score_temperature` at their defaults to match the single-model results.

### Choosing the outputs by coverage

By default the 6 outputs come from endpoint NMS for one model and from weighted trajectory fusion for an ensemble, as in the paper. `--output_selection coverage` picks them differently: it samples endpoints from the predicted mixture and keeps the 6 trajectories that together cover the most probability. The share that a trajectory adds is its score. This needs no training, and the idea follows [TraDiE](https://arxiv.org/abs/2607.01133).

```bash
bash runner/scripts/eval.sh $RUN --output_selection coverage
SELECTION=coverage bash runner/scripts/ensemble.sh val <run> <run> ...
```

| Validation, one step | mAP | minADE | minFDE | Miss rate |
|---|---|---|---|---|
| One run, default | 0.4507 | 0.5802 | 1.1937 | 0.1215 |
| One run, coverage | 0.4774 | 0.5945 | 1.2381 | 0.1083 |
| Ensemble of 9, default | 0.4699 | 0.5504 | 1.1210 | 0.1117 |
| Ensemble of 9, coverage | 0.5064 | 0.5917 | 1.2255 | 0.0908 |

Coverage improves mAP and miss rate, and costs a little minADE and minFDE. It works on single agents only, so it does not support `--interactive`.

<p align="center"><img src="docs/static/img/coverage.png" width="100%" alt="Validation mAP with the paper's selection and with coverage selection, for motion and joint prediction"></p>

The joint-prediction rows in this figure come from an experimental version of coverage selection that is not in this release yet.

To write a leaderboard submission for the test split:

```bash
EMAIL=<waymo account> METHOD=FlowS bash runner/scripts/ensemble.sh test <run> <run> ...
```

## Training

```bash
bash runner/scripts/train.sh                                          # main model: 4 GPUs, batch size 80, 50 epochs
CONFIG=flows_K32 bash runner/scripts/train.sh                         # another config
CONFIG=flows_K16 NGPUS=3 BATCH_SIZE=60 bash runner/scripts/train.sh   # K = 16
```

Start training with `train.sh`, not with `train.py` directly: the script turns on the self-consistency loss, which is off by default in the code. Weights & Biases runs offline unless you set `WANDB_MODE=online`.

| Config in `runner/cfgs/waymo` | Purpose |
|---|---|
| `flows.yaml` | Main model, 64 anchors |
| `flows_K32.yaml`, `flows_K16.yaml` | Fewer anchors, retrained |
| `flows_no_prior.yaml` | Ablation: Gaussian noise instead of the learned prior |
| `flows_no_displacement.yaml` | Ablation: no self-consistency training |
| `flows_no_prior_no_displacement.yaml` | Ablation: neither |
| `flows_ensemble.yaml` | Base config of the ensemble members |

The ablation configs also differ from `flows.yaml` in some training settings, such as the path schedule.

On a Slurm cluster, submit the same scripts from the repository root, for example `sbatch -p <partition> runner/scripts/eval.sh $RUN`.

## Code and paper

| Paper | Code |
|---|---|
| Learned prior, anchors *A_k* | `flows/models/prior_network_v2.py` |
| Displacement field *s*, self-teacher targets | `flows/denoising/displacement_field.py` |
| Flow matching and consistency losses | `flows/denoising/flow_matching_core.py` |
| Scene encoder | `flows/models/context_encoder/` |
| Multi-shot decoder | `flows/models/denoising_decoder/` |
| How often a batch is used for self-consistency | `CONSISTENCY_EVERY` |
| Number of inference steps | `--num_steps` |

## Citation

```bibtex
@article{dibella2026flows,
  title   = {FlowS: One-Step Motion Prediction via Local Transport Conditioning},
  author  = {Di Bella, Leandro and Cornelis, Bruno and Munteanu, Adrian},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026}
}
```

## License and acknowledgements

Released under the [MIT License](LICENSE).

The learned prior, the displacement field and their training are new in FlowS. The encoder, the decoder layers and the data pipeline build on [Motion Transformer (MTR)](https://github.com/sshaoshuai/MTR) by Shaoshuai Shi et al., and the attention operators on [DeepVision3D](https://github.com/dvlab-research/DeepVision3D). The topology module is inspired by BeTop. Some of the training and evaluation code is adapted from MIT-licensed code by Qi Yan. Each source file keeps its original copyright notices.
