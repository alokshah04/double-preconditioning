# MuJoCo Imitation-Learning Experiments

Code used to train and evaluate the behavior-cloning policies on continuous-control MuJoCo benchmarks (Walker2d, HalfCheetah, Humanoid, plus a synthetic `hard_stable` linear environment).

## Contents

| File | Purpose |
|---|---|
| `train.py` | Main training driver — runs the right-preconditioning BC sweep (AdamW / Muon / SGD / Signum / SPlus, with optional DoPe preconditioning), EMA, validation, hyperparameter tuning. |
| `eval.py` | Rolls out expert and learned policies and computes imitation/trajectory/reward statistics. |
| `rollout.py` | Trajectory collection from SB3 / sb3-contrib experts and the custom `hard_stable` env, plus the PyTorch `Dataset` / `DataLoader` wrappers. |
| `hard_stable.py` | Custom 2-D piecewise-linear "challenging-pair" gym environment with a learned perturbation model. |
| `experts/` | Pretrained expert policies (Stable-Baselines3 `.zip` files) for Ant, HalfCheetah, Humanoid (SAC + TQC), Walker2d, Swimmer, plus the `hard_stable_perturb.pt` perturbation weights. |
| `requirements.txt` | Pinned pip dependencies. |
| `environment.yml` | Equivalent conda environment spec. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

or with conda:

```bash
conda env create -f environment.yml
conda activate dope_mujoco
```

### Optional: Muon optimizer

`train.py` imports `muon.SingleDeviceMuonWithAuxAdam` lazily; install it if you want to run the Muon / AdaMuon variants:

```bash
pip install git+https://github.com/KellerJordan/Muon.git
```

The rest of the script runs fine without it (a warning is printed and Muon-based variants are skipped).

## Running

Train with the default tuned sweep on a single task:

```bash
python train.py --tasks halfcheetah --mode tune
python train.py --tasks humanoid    --mode tune
python train.py --tasks walker      --mode tune
```

Direct (skip tuning, use fixed hparams):

```bash
python train.py --tasks halfcheetah --mode direct --epochs-run 1500
```

Evaluate a saved learner against its expert:

```bash
python eval.py \
  --env HalfCheetah-v5 \
  --expert experts/HalfCheetah-v5 \
  --learner path/to/learner.pt \
  --num_traj 100
```

See `python train.py --help` for the full CLI (modes: `tune`, `direct`, `dfw_humanoid`, `splus_lr_sweep`, `dfw_splus_sweep`).
