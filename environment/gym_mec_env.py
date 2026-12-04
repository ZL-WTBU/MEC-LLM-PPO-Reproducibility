"""Gymnasium-facing V2 adapter. Requires optional gymnasium installation."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import config
from environment.mec_env import MECEnvironment
from environment.observation import to_observation


class MECGymEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, config_module=None):
        super().__init__()
        self.config = config_module if config_module is not None else config
        self.mec = MECEnvironment(self.config)
        self.num_users = int(self.config.NUM_USERS)
        self.observation_dim = 7*self.num_users + 2
        self.observation_space = spaces.Box(0., 1., shape=(self.observation_dim,), dtype=np.float32)
        self.action_space = spaces.Box(0., 1., shape=(self.num_users+2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        raw_state = self.mec.reset(seed=seed)
        return to_observation(raw_state, self.config), {}

    def step(self, action):
        raw_state, reward, info = self.mec.step(action)
        terminated = False
        truncated = self.mec.current_step >= self.mec.max_steps
        return to_observation(raw_state, self.config), float(reward), terminated, truncated, info

    def close(self):
        return None
