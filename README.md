# DDOI: Decomposed Skill Discovery for Object Interaction

Reference implementation for

> **DDOI: Decomposed Skill Discovery for Object Interaction**
> Hyeyun Kim\*, Junyong Seo\*, Shinsuk Park (\*equal contribution)
> *Neural Processing Letters*, 2026. https://doi.org/10.1007/s11063-026-11881-y

DDOI decomposes the MI-based latent skill into an **object skill** `z_o` and a **robot skill** `z_r`.

This repository contains DDOI and all skill-discovery baselines reported in the paper (CSD, LSD, and their x–y prior variants). 

The code is based on 
[CSD-manipulation](https://github.com/seohongpark/CSD-manipulation).

---

## 1. Installation

MuJoCo 2.1 (`mujoco-py`) is required. Install MuJoCo 210 under `~/.mujoco/mujoco210`
first, then:

```bash
conda env create -f environment.yml
conda activate ddoi
```

## 2. Repository layout

```
train*.py                                     training entry point: builds the env and the
                                              agent, runs the epoch loop, evaluates
utils.py                                      plotting / video / evaluation helpers
baselines/                                    OpenAI-Baselines HER fork
  her/agent.py, agent_decomposed.py           two-level actor-critic agent
  her/actor_critic*.py                        squashed-Gaussian policy and Q networks
  her/discriminator*.py                       skill discriminators and the dual distance
                                              constraint that separates CSD from LSD
  her/rollout*.py                             rollout workers and evaluation statistics
  her/replay_buffer*.py                       episode buffers
  her/her*.py                                 hindsight goal relabelling
  her/normalizer.py                           running observation / goal normalizer
  her/util.py                                 network builders, MPI, weight loading
  her/experiment/config*.py                   default hyperparameters, agent construction
  common/                                     MPI and TensorFlow helpers from Baselines
  logger.py                                   csv / tensorboard / stdout logging
envs/                                         MuJoCo environments
  ant/ant*.py                                 Ant and Ant-Box
  humanoid/humanoid*.py                       Humanoid
```

Every `*_decomposed.py` is the factorized-skill variant used by DDOI and the x-y prior
baselines; the file without the suffix is the single-skill one used by vanilla CSD / LSD.

Training artifacts are written to
`logs/<run_group>/<timestamp>_<config>/`.

## 3. Environments

`--env_name` takes the paper's task names. 

| `--env_name` | Paper name | Robot | Object | Object skill space |
|---|---|---|---|---|
| `Humanoid` | Humanoid | 17-DoF humanoid | sphere | x, y |
| `Ant` | Ant | 8-DoF ant | sphere | x, y |
| `AntBox` | Ant-Box | 8-DoF ant | box | x, y, yaw |

## 4. Training

Training has two stages, both run by the same script:

1. **Skill discovery** (low-level policy): from epoch `train_start_epoch` to epoch
   `train_hl_start_epoch - 1`.
2. **Downstream goal reaching** (high-level policy over the frozen skill space): from epoch
   `train_hl_start_epoch` on.

### 4.1 Skills and reward weights

`--num_skills_object` is `dim(z_o)` and `--num_skills_robot` is `dim(z_r)`;
`train.py` takes the single `--num_skills` = `dim(z)` instead. Skills are continuous: `z`
is sampled from a standard normal.

Reward weights, in the notation of the paper:

| Paper | Flag | Value |
|---|---|---|
| `w_intr` | `--sk_r_scale` | 2500 (Humanoid), 5000 (Ant, Ant-Box) |
| `w_stab` | `r_scale` in `config_decomposed.py` | 10 |
| `w_d` | `--robot_disc_weight` | 0.1 (Humanoid), 0.001 (Ant), 0.05 (Ant-Box) |

### 4.2 Switching between the six methods

Each method is the command of [§4.3](#43-training-commands) run with the script and the
flags below. Nothing else changes, in any environment:

| Method | Script | Flags |
|---|---|---|
| DDOI (CSD) | `train_decomposed.py` | `--algo_name csd --num_skills_object <dim z_o> --num_skills_robot <dim z_r>` |
| DDOI (LSD) | `train_decomposed.py` | `--algo_name lsd --num_skills_object <dim z_o> --num_skills_robot <dim z_r>` |
| CSD (w/ x–y prior) | `train_decomposed.py` | `--algo_name csd --num_skills_object <dim z_o> --num_skills_robot 0` |
| LSD (w/ x–y prior) | `train_decomposed.py` | `--algo_name lsd --num_skills_object <dim z_o> --num_skills_robot 0` |
| CSD (vanilla) | `train.py` | `--algo_name csd --num_skills <dim z_o + dim z_r>` |
| LSD (vanilla) | `train.py` | `--algo_name lsd --num_skills <dim z_o + dim z_r>` |

`--num_skills_robot 0` drops the robot skill discriminator (`robot_disc`) from the
objective, so `--robot_disc_weight` has no effect there.

### 4.3 Training commands

The commands below are DDOI (CSD).

**Humanoid**:

```bash
python train_decomposed.py --run_group Humanoid \
  --env_name Humanoid --n_epochs 3050 --num_cpu 1 --logging True \
  --hidden 1024 --layers 2 \
  --num_skills_object 2 --num_skills_robot 2 --n_cycles 20 --hl_n_cycles 40 \
  --plot_freq 1999 --max_path_length 50 \
  --n_batches 10 --hl_n_batches 5 --rollout_batch_size 2 --sk_clip 0 --et_clip 1 --seed 0 \
  --buffer_size 50000 --hl_buffer_size 100000 --polyak 0.995 --algo_name csd --inner 1 \
  --dual_lam_opt adam --dual_init_lambda 3000 \
  --dual_slack 1e-06 --train_start_epoch 50 --train_hl_start_epoch 2550 \
  --sk_r_scale 2500 --robot_disc_weight 0.1 \
  --et_r_scale 0.5 --hl_et_r_scale 0.2 \
  --batch_size 1024 --hl_batch_size 2048 \
  --lr 0.0003 --hl_lr 0.0001
```

**Ant**:

```bash
python train_decomposed.py --run_group Ant \
  --env_name Ant --n_epochs 2550 --num_cpu 1 --logging True \
  --hidden 512 --layers 2 \
  --num_skills_object 2 --num_skills_robot 2 --n_cycles 20 --hl_n_cycles 40 \
  --plot_freq 1999 --max_path_length 150 \
  --n_batches 10 --hl_n_batches 5 --rollout_batch_size 2 --sk_clip 0 --et_clip 1 --seed 0 \
  --buffer_size 10000 --hl_buffer_size 20000 --polyak 0.995 --algo_name csd --inner 1 \
  --dual_lam_opt adam --dual_init_lambda 3000 \
  --dual_slack 1e-06 --train_start_epoch 50 --train_hl_start_epoch 2050 \
  --sk_r_scale 5000 --robot_disc_weight 0.001 \
  --et_r_scale 0.1 --hl_et_r_scale 0.02 \
  --batch_size 256 --hl_batch_size 512 \
  --lr 0.001 --hl_lr 0.0001
```

**Ant-Box**:

```bash
python train_decomposed.py --run_group AntBox \
  --env_name AntBox --n_epochs 700 --num_cpu 1 --logging True \
  --hidden 512 --layers 2 \
  --num_skills_object 3 --num_skills_robot 2 --n_cycles 20 --hl_n_cycles 40 \
  --max_path_length 150 --n_batches 10 --hl_n_batches 5 \
  --rollout_batch_size 2 --sk_clip 0 --et_clip 1 --seed 0 --buffer_size 10000 \
  --hl_buffer_size 20000 --polyak 0.995 --algo_name csd --inner 1 \
  --dual_lam_opt adam --dual_init_lambda 3000 --dual_slack 1e-06 \
  --train_start_epoch 50 --train_hl_start_epoch 550 \
  --sk_r_scale 5000 --robot_disc_weight 0.05 \
  --et_r_scale 0.1 --hl_et_r_scale 0.02 \
  --batch_size 256 --hl_batch_size 512 --lr 0.001 --hl_lr 0.0001 \
  --plot_freq 100
```

### 4.4 Saving and resuming

Add to a command of [§4.3](#43-training-commands) to save the weights:

```bash
  --save_weights True --policy_save_interval 50
```

and to a later one to start from them:

```bash
  --load_weight logs/AntBox/<run>/weights/epoch_550/
```

## 5. License

Released under the MIT license; see [LICENSE](LICENSE).
