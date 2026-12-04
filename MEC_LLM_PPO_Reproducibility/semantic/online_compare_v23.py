"""Causal 99D/112D PPO observation adapter for controlled comparisons.

Modes are intentionally explicit. The rule/hybrid trend is never described
as learned from the LLM. No API call is performed online.
"""
from gymnasium.spaces import Box
import numpy as np
from semantic.online_env_v22 import SemanticMECEnv
from semantic.features_v22 import model_input,sample_from_raw
from semantic.student_v22 import load_student,predict_semantics,SEMANTIC_DIMS
from semantic.student_v23 import load_student_v23
from semantic.physical_semantics_v23 import rule_semantics

MODES=('numeric99','zero112','rule112','student_v22','student_v23','hybrid_rule_trend')


class ComparisonMECEnv(SemanticMECEnv):
    def __init__(self,mode,student_v22=None,student_v23=None,config_module=None):
        if mode not in MODES:
            raise ValueError('unknown comparison mode')
        super().__init__(student_path=None,config_module=config_module)
        self.comparison_mode=mode
        self.comparison_student=None
        if mode in ('student_v22','hybrid_rule_trend'):
            if not student_v22:raise ValueError('v22 real student checkpoint required')
            self.comparison_student,_=load_student(student_v22)
        elif mode=='student_v23':
            if not student_v23:raise ValueError('v23 real student checkpoint required')
            self.comparison_student,_=load_student_v23(student_v23)
        self.observation_space=Box(0.,1.,shape=(99 if mode=='numeric99' else 99+SEMANTIC_DIMS,),dtype=np.float32)

    def _encode(self,raw):
        state=sample_from_raw(raw,self.cfg,self.history)
        x=model_input(state)
        mode=self.comparison_mode
        if mode=='numeric99':
            result=x
        elif mode=='zero112':
            result=np.concatenate((x,np.zeros(SEMANTIC_DIMS,np.float32)))
        elif mode=='rule112':
            result=np.concatenate((x,rule_semantics(state)))
        else:
            z=predict_semantics(self.comparison_student,x)
            if mode=='hybrid_rule_trend':
                # A priori physics reference replaces ONLY the trend slice;
                # any improvement is explicitly credited to the rule.
                rz=rule_semantics(state)
                z[3:7]=rz[3:7]
            result=np.concatenate((x,z))
        result=np.asarray(result,dtype=np.float32)
        if result.shape!=self.observation_space.shape or not np.isfinite(result).all():
            raise RuntimeError('invalid online comparison observation')
        return result
