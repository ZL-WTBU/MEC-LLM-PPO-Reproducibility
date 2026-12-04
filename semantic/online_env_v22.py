"""Deploy *frozen* semantic student for online PPO; no cloud LLM dependencies.

Numeric-only control has identical 99-dimensional physical/history inputs.
Semantic-augmented control has 99 numeric + 13 teacher-distilled features.
Both are derived from observations available before the chosen action.
"""
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box
from environment.gym_mec_env import MECGymEnv
from semantic.features_v22 import model_input, sample_from_raw, history_entry
from semantic.student_v22 import load_student,predict_semantics,SEMANTIC_DIMS


class SemanticMECEnv(gym.Env):
    metadata={'render_modes': []}

    def __init__(self, student_path=None, config_module=None):
        super().__init__()
        self.base=MECGymEnv(config_module=config_module)
        self.cfg=self.base.config
        self.numeric_only=student_path is None
        self.student,self.student_meta=(load_student(student_path) if student_path else (None,None))
        self.history=deque(maxlen=5)
        self.action_space=self.base.action_space
        self.observation_space=Box(low=0.,high=1.,shape=(99+(0 if self.numeric_only else SEMANTIC_DIMS),),dtype=np.float32)

    def _state(self):
        # Both teacher sampling and student infer the arrival probability of the
        # *upcoming* slot, avoiding the prior V2 reset/transition stale-rate view.
        raw=self.base.mec._get_state(self.base.mec.get_arrival_rate())
        return raw

    def _encode(self,raw):
        x=model_input(sample_from_raw(raw,self.cfg,self.history))
        if self.student is not None:
            z=predict_semantics(self.student,x)
            x=np.concatenate((x,z)).astype(np.float32)
        if x.shape!=self.observation_space.shape or not np.isfinite(x).all():
            raise RuntimeError('online semantic observation mismatch')
        return x

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.history.clear()
        self.base.reset(seed=seed,options=options)
        return self._encode(self._state()),{}

    def step(self,action):
        prior_raw=self._state()
        # Add a *past* observation before receiving the post-action state.
        _,reward,terminated,truncated,info=self.base.step(action)
        self.history.append(history_entry(prior_raw))
        new_obs=self._encode(self._state())
        return new_obs,float(reward),terminated,truncated,info

    def close(self):
        self.base.close()
