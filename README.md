<div align="center">

# WarmPrior for Prior-Space RL (DSRL-WP)

### Straightening Flow-Matching Policies with Temporal Priors

[[paper](https://arxiv.org/abs/2605.13959)] &nbsp; [[main WarmPrior repo](https://github.com/sinnnj/warmprior-robomimic)]

Sinjae Kang, Chanyoung Kim, Kaixin Wang, Li Zhao, Kimin Lee

*Under Review | SPIGMw@ICML2026*

</div>

---

## Overview

**WarmPrior** replaces the uninformative $\mathcal{N}(0, I)$ source distribution of a flow-matching
policy with a *temporally grounded* Gaussian centered on the action chunk the policy already
forecast at the previous inference step. Because the source starts close to the target, the learned
velocity field has less endpoint ambiguity to resolve, and the flow it must learn is shorter and
straighter.

This repository contains the **prior-space reinforcement learning** experiments of the paper
(Section 5.2). It answers a question separate from behavior cloning: if the frozen backbone is a
WarmPrior policy, does RL in its prior space become easier?

The answer in the paper is yes. **DSRL-WP**, DSRL fine-tuning on a WarmPrior backbone with a
residual prior parameterization, learns faster, converges more stably, and reaches a higher
asymptote than both DSRL-SAC and DSRL-NA on Robomimic `SQUARE` and `TRANSPORT` (Figure 6), while
attaining higher $Q^W$ at the actor's deterministic output and roughly an order of magnitude lower
critic MSE TD-error (Figure 7).

For the behavior-cloning results (Robomimic / MimicGen / real Franka; Tables 1 to 2, Figures 2 to 5), see
the [main WarmPrior repository](https://github.com/sinnnj/warmprior-robomimic).

### Relation to DSRL

[DSRL](https://diffusion-steering.github.io) (Wagenmaker et al., 2025) fine-tunes a *frozen*
diffusion or flow policy by acting in its prior space: the agent chooses the initial sample
$a^0 \in \mathbb{R}^{H \times d_a}$, and the frozen policy's ODE integrator maps it deterministically
to an executed action $a^1$. This sidesteps backpropagation through the integrator. DSRL has two
variants, both of which this repo builds on:

- **DSRL-SAC**: SAC applied directly to the prior-space MDP.
- **DSRL-NA**: an action-space critic $Q^A$ is distilled into a prior-space critic $Q^W$ by
  exploiting the noise-to-action aliasing of the frozen policy. More sample-efficient; the default.

WarmPrior is orthogonal to that choice: it changes *what the prior space is*. Under a WarmPrior
backbone, the prior sample is no longer arbitrary noise but an offset from a plausible action
sequence, so the region the RL agent searches already decodes to good actions.

### DSRL-WP: residual parameterization

We reparameterize the prior sample as a bounded residual $\Delta$ around the WarmPrior mean $\mu$
(the forecast reserved from the previous chunk), and condition the RL policy on that mean by
augmenting the observation to $\tilde{o} = [o, \mu]$:

$$a^0 = \mu + \Delta, \qquad \Delta = \pi_{\text{RL}}(\tilde{o}) \in [-\delta, \delta]^{H \times d_a}$$

Conditioning on $\mu$ lets $\Delta$ adapt to the current anchor and keeps the MDP Markovian.
DSRL-NA instantiated with this parameterization is what the paper calls **DSRL-WP**.

In this codebase $\delta$ is the config key `train.action_magnitude`, $\mu$ is maintained by
`WarmPriorManager` in `warm_prior_utils.py`, and the observation augmentation is done by
`WPConditionedEnvWrapper` in `env_utils.py`.

---

## Installation

Verified on Linux with Python 3.10, CUDA 12.x, and MuJoCo 2.1.0. The `d4rl` / `mujoco_py` stack in
this dependency set does not work under NumPy 2.x, so the NumPy pin below is not optional.

**0. Clone with submodules.** `dppo` and `stable-baselines3` are submodules; the code will not run
without them.

```bash
git clone --recurse-submodules https://github.com/sinnnj/warmprior-dsrl.git ~/dsrl
cd ~/dsrl
# if you forgot --recurse-submodules:
# git submodule update --init --recursive
```

**1. System packages.** Install these *before* the first `import mujoco_py`. Its Cython extension
is compiled on first import and needs these headers.

```bash
sudo apt-get update
sudo apt-get install -y libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev patchelf
```

**2. Conda environment and Python packages.**

```bash
conda create -n dsrl python=3.10 -y
conda activate dsrl

# fork of DPPO: flow-matching backbones + robomimic envs.
# the [robomimic] extra already pulls in d4rl, cython<3 and patchelf.
cd ~/dsrl/dppo
pip install -e .
pip install -e ".[robomimic]"
# add ".[gym]" only if you also want the gym/d4rl locomotion tasks
cd ..

# fork of Stable Baselines3: contains the DSRL / DSRL-WP algorithm.
# skipping this, or having upstream sb3 from PyPI shadow it, is the most common setup failure.
cd ~/dsrl/stable-baselines3
pip install -e .
cd ..

pip install "numpy<2"
```

**3. MuJoCo 2.1.0**, required by `mujoco_py` / `d4rl`.

```bash
mkdir -p ~/.mujoco && cd ~/.mujoco
wget https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz
tar -xzf mujoco210-linux-x86_64.tar.gz
cd ~/dsrl
```

**4. Environment variables.** Put these in `~/.bashrc` or a conda activate hook.

```bash
cat >> ~/.bashrc << 'EOF'
export MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia
export MJLIB_PATH=$HOME/.mujoco/mujoco210/bin/libmujoco210.so
EOF
source ~/.bashrc && conda activate dsrl
```

**5. Verify.** Each line below fails loudly if the corresponding step went wrong.

```bash
python -c "import numpy; print(numpy.__version__)"                    # must be 1.26.x
python -c "import mujoco_py; print(mujoco_py.utils.discover_mujoco())"  # compiles Cython on first run
python -c "import robosuite, robomimic; print(robosuite.__version__, robomimic.__version__)"
python -c "import stable_baselines3 as sb3; from stable_baselines3 import DSRL; print(sb3.__file__)"
```

The last line must print a path inside `~/dsrl/stable-baselines3/`. If it points at
`site-packages/stable_baselines3`, the PyPI package is shadowing the fork and `DSRL` will not
exist. Run `pip uninstall stable-baselines3` and reinstall the fork with `pip install -e .`.

`train_dsrl.py` imports `d4rl.gym_mujoco` unconditionally at module scope, so `d4rl` must import
cleanly even for robomimic-only runs.

If the machine has a user-site NumPy 2.x that leaks into the environment, prefix runs with
`PYTHONNOUSERSITE=1`.

Finally, log in to Weights & Biases (configs default to `use_wandb: True`; pass `use_wandb=False` to
skip):

```bash
wandb login
```

### Checkpoints

Download the frozen backbones and the normalization statistics from the Hub. The paths mirror
`dppo/log/`, so the download drops straight into place:

```bash
pip install huggingface_hub
hf download SinjaeKang/warmprior-dsrl --local-dir /tmp/wp_ckpt
mkdir -p dppo/log && cp -r /tmp/wp_ckpt/robomimic* dppo/log/
```

That covers `SQUARE` and `TRANSPORT`, each with a baseline backbone, a WarmPrior backbone, and the
normalization statistics every config reads at runtime. Nothing else needs to be downloaded, and the
gym locomotion configs under `cfg/gym/` are not part of this release.

---

## Running

The single entry point is `train_dsrl.py`, configured with Hydra. These four commands reproduce
Figure 6: the DSRL-NA baseline and DSRL-WP on each of the two tasks. Every hyperparameter is already
set in the configs; nothing needs to be passed on the command line.

```bash
CFG="--config-path=cfg/robomimic --config-name"

# Robomimic SQUARE
python train_dsrl.py $CFG=dsrl_square_fm.yaml           # DSRL-NA baseline
python train_dsrl.py $CFG=dsrl_square_fm_wp_ac.yaml     # DSRL-WP

# Robomimic TRANSPORT
python train_dsrl.py $CFG=dsrl_transport_fm.yaml        # DSRL-NA baseline
python train_dsrl.py $CFG=dsrl_transport_fm_wp_ac.yaml  # DSRL-WP
```

`dsrl_transport_fm_sac.yaml` is the DSRL-SAC baseline, the third curve in Figure 6.

Reported results average three seeds; pass `seed=1|2|3`. Any config value can be overridden the same
way, e.g. `use_wandb=False` to skip logging.

To place a run on a specific GPU, pin the device with `CUDA_VISIBLE_DEVICES` and leave
`device=cuda:0`. Passing `device=cuda:N` alone leaves the frozen policy on `cuda:0` and the run dies
with a device mismatch:

```bash
CUDA_VISIBLE_DEVICES=3 python train_dsrl.py $CFG=dsrl_transport_fm_wp_ac.yaml seed=1
```

### What the configs select

A config differs from the baseline in exactly two places: which frozen backbone it loads, and
whether it carries a `warm_prior` block (`train_dsrl.py:68-92`).

| Config | Backbone | `warm_prior` | RL action means |
|---|---|---|---|
| `dsrl_{task}_fm.yaml` | `*_pre_fm_mlp_*` | absent | the prior sample $a^0$ itself |
| `dsrl_{task}_fm_wp_ac.yaml` | `*_pre_fm_warm_ac_*` | `enabled`, `mode: ac` | a residual $\Delta$ around $\mu$, with $\mu$ appended to the observation |

With a `warm_prior` block the environment is wrapped in `WPConditionedEnvWrapper`, which appends the
warm prior mean to the observation and receives the policy's full prediction back to form the next
mean. The DSRL model then reads $\mu$ out of the extended observation and adds its own bounded
action to it. Without the block, none of that machinery is constructed and the run is plain DSRL.

### Key hyperparameters

| Key | Meaning | Value used |
|---|---|---|
| `train.action_magnitude` | the residual bound $\delta$ | 1.5 (`lift`, `can`, `square`), 1.0 (`transport`) |
| `train.utd` | gradient steps per env step | ~20 |
| `train.noise_critic_grad_steps` | distillation steps for $Q^W$ (DSRL-NA / WP) | 10 |
| `train.layer_size` / `train.num_layers` | actor & critic MLP | 2048 x 3 (robomimic) |
| `act_steps` | executed action chunk length $H$ | 4 (`square`), 8 (`transport`) |

DSRL-WP uses the same $\delta$ as vanilla DSRL on each task.

---

## Acknowledgements

This code is built on [DSRL](https://github.com/ajwagen/dsrl) (Wagenmaker et al., 2025), which in
turn builds on [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3) and
[DPPO](https://github.com/irom-princeton/dppo). We thank the authors for releasing their code.

## Citation

```bibtex
@inproceedings{kang2026warmprior,
  title     = {WarmPrior: Straightening Flow-Matching Policies with Temporal Priors},
  author    = {Kang, Sinjae and Kim, Chanyoung and Wang, Kaixin and Zhao, Li and Lee, Kimin},
  booktitle = {ICML Workshop on Structured Probabilistic Inference \& Generative Modeling},
  year      = {2026},
  eprint    = {2605.13959},
  archivePrefix = {arXiv},
}

@article{wagenmaker2025steering,
  title   = {Steering Your Diffusion Policy with Latent Space Reinforcement Learning},
  author  = {Wagenmaker, Andrew and Nakamoto, Mitsuhiko and Zhang, Yunchu and Park, Seohong and
             Yagoub, Waleed and Nagabandi, Anusha and Gupta, Abhishek and Levine, Sergey},
  journal = {Conference on Robot Learning (CoRL)},
  year    = {2025},
}
```
