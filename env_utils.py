import os
import numpy as np
from omegaconf import OmegaConf
import torch
import hydra
import sys
import gym
import gymnasium
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnvWrapper
import json

from dppo.env.gym_utils.wrapper import wrapper_dict
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils


def make_robomimic_env(render=False, env='square', normalization_path=None, low_dim_keys=None, dppo_path=None):
	wrappers = OmegaConf.create({
		'robomimic_lowdim': {
			'normalization_path': normalization_path,
			'low_dim_keys': low_dim_keys,
		},
	})
	obs_modality_dict = {
		"low_dim": (
			wrappers.robomimic_image.low_dim_keys
			if "robomimic_image" in wrappers
			else wrappers.robomimic_lowdim.low_dim_keys
		),
		"rgb": (
			wrappers.robomimic_image.image_keys
			if "robomimic_image" in wrappers
			else None
		),
	}
	if obs_modality_dict["rgb"] is None:
		obs_modality_dict.pop("rgb")
	ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)
	robomimic_env_cfg_path = f'{dppo_path}/cfg/robomimic/env_meta/{env}.json'
	with open(robomimic_env_cfg_path, "r") as f:
		env_meta = json.load(f)
	env_meta["reward_shaping"] = False
	env = EnvUtils.create_env_from_metadata(
		env_meta=env_meta,
		render=False,
		render_offscreen=render,
		use_image_obs=False,
	)
	env.env.hard_reset = False
	for wrapper, args in wrappers.items():
		env = wrapper_dict[wrapper](env, **args)
	return env


class ObservationWrapperRobomimic(gym.Env):
	def __init__(
		self,
		env,
		reward_offset=1,
	):
		self.env = env
		self.action_space = env.action_space
		self.observation_space = env.observation_space
		self.reward_offset = reward_offset

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, **kwargs):
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		raw_obs = self.env.reset()
		obs = raw_obs['state'].flatten()
		return obs

	def step(self, action):
		raw_obs, reward, done, info = self.env.step(action)
		reward = (reward - self.reward_offset)
		obs = raw_obs['state'].flatten()
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render()
	

class ObservationWrapperGym(gym.Env):
	def __init__(
		self,
		env,
		normalization_path,
	):
		self.env = env
		self.action_space = env.action_space
		self.observation_space = env.observation_space
		normalization = np.load(normalization_path)
		self.obs_min = normalization["obs_min"]
		self.obs_max = normalization["obs_max"]
		self.action_min = normalization["action_min"]
		self.action_max = normalization["action_max"]

	def seed(self, seed=None):
		if seed is not None:
			np.random.seed(seed=seed)
		else:
			np.random.seed()

	def reset(self, **kwargs):
		options = kwargs.get("options", {})
		new_seed = options.get("seed", None)
		if new_seed is not None:
			self.seed(seed=new_seed)
		raw_obs = self.env.reset()
		obs = self.normalize_obs(raw_obs)
		return obs

	def step(self, action):
		raw_action = self.unnormalize_action(action)
		raw_obs, reward, done, info = self.env.step(raw_action)
		obs = self.normalize_obs(raw_obs)
		return obs, reward, done, info

	def render(self, **kwargs):
		return self.env.render()
	
	def normalize_obs(self, obs):
		return 2 * ((obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)

	def unnormalize_action(self, action):
		action = (action + 1) / 2
		return action * (self.action_max - self.action_min) + self.action_min
	

class ActionChunkWrapper(gymnasium.Env):
	def __init__(self, env, cfg, max_episode_steps=300):
		self.max_episode_steps = max_episode_steps
		self.env = env
		self.act_steps = cfg.act_steps
		self.action_space = spaces.Box(
			low=np.tile(env.action_space.low, cfg.act_steps),
			high=np.tile(env.action_space.high, cfg.act_steps),
			dtype=np.float32
		)
		self.observation_space = spaces.Box(
			low=-np.ones(cfg.obs_dim),
			high=np.ones(cfg.obs_dim),
			dtype=np.float32
		)
		self.count = 0

	def reset(self, seed=None):
		obs = self.env.reset(seed=seed)
		self.count = 0
		return obs, {}
	
	def step(self, action):
		if len(action.shape) == 1:
			action = action.reshape(self.act_steps, -1)
		obs_ = []
		reward_ = []
		done_ = []
		info_ = []
		done_i = False
		for i in range(action.shape[0]):
			self.count += 1
			obs_i, reward_i, done_i, info_i = self.env.step(action[i])
			obs_.append(obs_i)
			reward_.append(reward_i)
			done_.append(done_i)
			info_.append(info_i)
		obs = obs_[-1]
		reward = sum(reward_)
		done = np.max(done_)
		info = info_[-1]
		if self.count >= self.max_episode_steps:
			done = True
		if done:
			info['terminal_observation'] = obs
		return obs, reward, done, False, info

	def render(self):
		return self.env.render()
	
	def close(self):
		return
	

class DiffusionPolicyEnvWrapper(VecEnvWrapper):
	"""Replaces the action space with the prior space of the frozen policy (DSRL-SAC).

	The agent's action is the prior sample; this wrapper denoises it through the base
	policy and plays the resulting action on the underlying env.
	"""
	def __init__(self, env, cfg, base_policy):
		super().__init__(env)
		self.action_horizon = cfg.act_steps
		self.action_dim = cfg.action_dim
		self.action_space = spaces.Box(
			low=-cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			high=cfg.train.action_magnitude*np.ones(self.action_dim*self.action_horizon),
			dtype=np.float32
		)
		self.obs_dim = cfg.obs_dim
		self.observation_space = spaces.Box(
			low=-np.ones(self.obs_dim),
			high=np.ones(self.obs_dim),
			dtype=np.float32
		)
		self.env = env
		self.device = cfg.model.device
		self.base_policy = base_policy
		self.obs = None

	def step_async(self, actions):
		actions = torch.tensor(actions, device=self.device, dtype=torch.float32)
		actions = actions.view(-1, self.action_horizon, self.action_dim)
		diffused_actions = self.base_policy(self.obs, actions)
		# Truncate to act_steps if the model returns a longer horizon
		diffused_actions = diffused_actions[:, :self.action_horizon, :]
		self.venv.step_async(diffused_actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		return self.obs.detach().cpu().numpy(), rewards, dones, infos

	def reset(self):
		obs = self.venv.reset()
		self.obs = torch.tensor(obs, device=self.device, dtype=torch.float32)
		return self.obs.detach().cpu().numpy()


class WPConditionedEnvWrapper(VecEnvWrapper):
	"""DSRL-WP: appends the warm prior mean to observations so the RL agent can condition on it.

	obs_extended = [obs, warm_prior_flat]
	where warm_prior_flat is act_steps * action_dim zeros (if no prior) or the warm prior.

	The RL agent sees the warm prior as part of the state, making the MDP Markovian.
	"""
	def __init__(self, env, cfg, base_policy, warm_prior_manager):
		super().__init__(env)
		self.act_steps = cfg.act_steps
		self.action_dim = cfg.action_dim
		self.obs_dim = cfg.obs_dim
		self.wp_dim = self.act_steps * self.action_dim  # flattened warm prior size
		self.device = cfg.device
		self.base_policy = base_policy
		self.warm_prior_manager = warm_prior_manager

		# Extended observation space: original obs + flattened warm prior
		extended_dim = self.obs_dim + self.wp_dim
		self.observation_space = spaces.Box(
			low=-np.inf * np.ones(extended_dim),
			high=np.inf * np.ones(extended_dim),
			dtype=np.float32
		)

	def _get_extended_obs(self, obs):
		"""Append warm prior to observations."""
		n_envs = obs.shape[0]
		wp_flat = np.zeros((n_envs, self.wp_dim), dtype=np.float32)
		for i in range(n_envs):
			prev = self.warm_prior_manager.prev_predictions[i]
			if prev is not None:
				fill_len = min(prev.shape[0], self.act_steps)
				wp_flat[i, :fill_len * self.action_dim] = prev[:fill_len].flatten()
		return np.concatenate([obs, wp_flat], axis=1)

	def step_async(self, actions):
		self.venv.step_async(actions)

	def step_wait(self):
		obs, rewards, dones, infos = self.venv.step_wait()
		# Extend terminal_observation in infos for done envs
		for i in range(len(infos)):
			if 'terminal_observation' in infos[i]:
				term_obs = infos[i]['terminal_observation']
				wp_flat = np.zeros(self.wp_dim, dtype=np.float32)
				infos[i]['terminal_observation'] = np.concatenate([term_obs, wp_flat])
		# Reset warm prior for done environments
		done_indices = [idx for idx in range(len(dones)) if dones[idx]]
		if done_indices:
			self.warm_prior_manager.reset(done_indices)
		return self._get_extended_obs(obs), rewards, dones, infos

	def update_warm_prior(self, predictions):
		"""Called externally after diffusion policy produces full predictions."""
		self.warm_prior_manager.update(predictions)

	def reset(self):
		obs = self.venv.reset()
		self.warm_prior_manager.reset()
		return self._get_extended_obs(obs)

