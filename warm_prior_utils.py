"""
WarmPriorManager for DSRL RL finetuning.

Maintains per-environment warm prior state (previous predictions)
and constructs informed noise for the base flow matching policy.

Two modes:
  - AC (Action Chunk): uses the tail [act_steps:] of the previous prediction
  - PA (Previous Action): uses the full previous prediction
"""

import torch
import numpy as np


class WarmPriorManager:
    """Manages warm prior state across environments for DSRL RL finetuning.

    During RL, instead of passing pure random noise to the flow matching policy,
    the noise is centered around the warm prior:
        noise_for_policy = warm_prior + rl_noise * noise_scale

    This allows the RL agent to learn small corrections on top of a good initial guess.
    """

    def __init__(self, n_envs, act_steps, action_dim, horizon_steps, mode="pa",
                 device="cuda:0"):
        """
        Args:
            n_envs: number of parallel environments
            act_steps: action chunk size (executed actions per step)
            action_dim: action dimension
            horizon_steps: total prediction horizon
            mode: "ac" or "pa"
            device: torch device
        """
        self.n_envs = n_envs
        self.act_steps = act_steps
        self.action_dim = action_dim
        self.horizon_steps = horizon_steps
        self.mode = mode
        self.device = device

        # Per-environment warm prior state
        # None means no prior available (episode start)
        self.prev_predictions = [None for _ in range(n_envs)]

    def reset(self, env_indices=None):
        """Reset warm prior for specified environments (e.g., on episode reset).

        Args:
            env_indices: list of env indices to reset. If None, reset all.
        """
        if env_indices is None:
            self.prev_predictions = [None for _ in range(self.n_envs)]
        else:
            for idx in env_indices:
                self.prev_predictions[idx] = None

    def update(self, predictions, dones=None):
        """Update warm prior state with new predictions.

        Args:
            predictions: (n_envs, horizon_steps, action_dim) numpy or tensor
                         The full predicted action sequence from the base policy.
            dones: (n_envs,) boolean array. Reset warm prior for done envs.
        """
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.detach().cpu().numpy()

        for env_idx in range(self.n_envs):
            if dones is not None and dones[env_idx]:
                self.prev_predictions[env_idx] = None
            else:
                if self.mode == "ac":
                    # Store tail for next warm prior
                    self.prev_predictions[env_idx] = predictions[env_idx, self.act_steps:].copy()
                else:
                    # Store full prediction
                    self.prev_predictions[env_idx] = predictions[env_idx].copy()

    def get_noise_horizon(self):
        """Return the noise dimension the diffusion model expects.

        For AC mode, the model predicts horizon_steps (2x act_steps).
        For PA mode, the model predicts act_steps.
        """
        if self.mode == "ac":
            return self.horizon_steps
        return self.act_steps

    def construct_noise(self, rl_noise):
        """Construct noise for the base policy by combining warm prior with RL noise.

        The RL agent's output (bounded by action_magnitude) is added directly to the
        warm prior. action_magnitude alone controls how far the agent can deviate.

        For AC mode, the output is expanded to (n_envs, horizon_steps, action_dim)
        because the model predicts the full horizon. The RL noise covers the first
        act_steps; the warm prior tail fills the rest.

        Args:
            rl_noise: (n_envs, act_steps, action_dim) tensor from the RL agent
                      Values in [-action_magnitude, action_magnitude]

        Returns:
            noise: (n_envs, horizon, action_dim) tensor where horizon is
                   horizon_steps for AC mode, act_steps for PA mode.
        """
        if self.mode == "ac":
            # Expand noise to full horizon: first act_steps from RL + warm prior,
            # remaining steps are random (no prior info for that far ahead)
            noise = torch.randn(
                self.n_envs, self.horizon_steps, self.action_dim,
                device=self.device, dtype=torch.float32
            )
            # Default: first act_steps get RL noise, rest is random
            noise[:, :self.act_steps] = rl_noise

            for env_idx in range(self.n_envs):
                prev = self.prev_predictions[env_idx]
                if prev is not None:
                    # prev shape: (horizon_steps - act_steps, action_dim)
                    # This is the tail of the previous prediction, representing
                    # anticipated actions for the current act_steps window
                    warm_prior = torch.tensor(prev, device=self.device, dtype=torch.float32)
                    fill_len = min(warm_prior.shape[0], self.act_steps)
                    noise[env_idx, :fill_len] = warm_prior[:fill_len] + rl_noise[env_idx, :fill_len]

            return noise
        else:
            # PA mode: same shape as rl_noise
            noise = rl_noise.clone()
            for env_idx in range(self.n_envs):
                prev = self.prev_predictions[env_idx]
                if prev is not None:
                    warm_prior = torch.tensor(prev, device=self.device, dtype=torch.float32)
                    fill_len = min(warm_prior.shape[0], self.act_steps)
                    noise[env_idx, :fill_len] = warm_prior[:fill_len] + rl_noise[env_idx, :fill_len]
            return noise

    def get_warm_prior_tensor(self):
        """Get the current warm prior as a tensor for all environments.

        Returns:
            (n_envs, horizon_steps, action_dim) tensor. Zeros for envs without prior.
        """
        result = torch.zeros(
            self.n_envs, self.horizon_steps, self.action_dim,
            device=self.device, dtype=torch.float32
        )
        for env_idx in range(self.n_envs):
            prev = self.prev_predictions[env_idx]
            if prev is not None:
                prev_t = torch.tensor(prev, device=self.device, dtype=torch.float32)
                fill_len = min(prev_t.shape[0], self.horizon_steps)
                result[env_idx, :fill_len] = prev_t[:fill_len]
        return result
