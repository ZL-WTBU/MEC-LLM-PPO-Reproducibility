"""V2.5.4 independent, reproducible MEC burst/heterogeneous-workload scenarios.

This module does not change reward, system capacities, action or observation dimensions.
All scenarios are synthetic stress conditions (NOT measured field traces).
Each trajectory's exogenous arrivals/task types are policy independent for a given seed.
"""
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
import config as base_config
from environment.mec_env import MECEnvironment

# One scene is an untouched default reference. The others are deliberately
# challenging, and must ALL be reported -- not chosen after seeing PPO rewards.
SCENARIOS = {
    'reference': {
        'description':'Original staged-load reference; homogeneous tasks',
        'schedule':((0,0.10),(100,0.20),(200,0.50),(300,0.10),(400,0.20)),
        'mix':{'reference':1.0}, 'noise':1.0,
    },
    'rush_double_peak': {
        'description':'Two correlated burst peaks followed by backlog recovery',
        'schedule':((0,0.15),(80,0.85),(160,0.20),(235,0.75),(320,0.12)),
        'mix':{'reference':0.4,'video':0.30,'inference':0.30}, 'noise':1.0,
    },
    'uplink_video_surge': {
        'description':'Large uplink payloads during a burst; shared 20MHz bandwidth',
        'schedule':((0,0.18),(110,0.78),(300,0.28),(390,0.10)),
        'mix':{'video':0.70,'reference':0.20,'inference':0.10}, 'noise':2.3,
    },
    'compute_inference_surge': {
        'description':'Small-payload compute-heavy inference/analytics requests',
        'schedule':((0,0.15),(80,0.70),(270,0.48),(370,0.13)),
        'mix':{'inference':0.72,'reference':0.20,'video':0.08}, 'noise':1.0,
    },
    'bottleneck_switch': {
        'description':'Shift from video/uplink pressure to high-cycle compute pressure',
        'schedule':((0,0.18),(90,0.68),(200,0.25),(260,0.78),(390,0.15)),
        'phase_mix':((0,{'reference':0.7,'video':0.15,'inference':0.15}),
                     (90,{'video':0.75,'reference':0.20,'inference':0.05}),
                     (260,{'inference':0.82,'reference':0.13,'video':0.05})),
        'noise':1.35,
    },
    'flash_crowd_recovery': {
        'description':'Sudden flash crowd then longer recovery; burst versus residual queue',
        'schedule':((0,0.12),(95,0.95),(155,0.70),(205,0.12)),
        'mix':{'reference':0.35,'video':0.35,'inference':0.30}, 'noise':1.0,
    },
    # Hold out the full scenario during training; test only after locking policy.
    'unseen_joint_stress': {
        'description':'Held-out joint congestion with mixed heavy jobs and severe uplink noise',
        'schedule':((0,0.14),(120,0.86),(250,0.54),(390,0.15)),
        'mix':{'video':0.45,'inference':0.45,'reference':0.10}, 'noise':2.8,
        'holdout':True,
    },
}
TRAIN_SCENARIOS=tuple(x for x,s in SCENARIOS.items() if not s.get('holdout'))
REPORT_SCENARIOS=tuple(SCENARIOS)

# Task type labels here describe GENERATED workload classes, not observed
# application IDs. They are deliberately NOT passed to the current 99D policy.
TASK_RANGES = {
    'reference':((0.5e6,2.0e6),(0.2e9,0.8e9)),
    'video':((2.0e6,6.0e6),(0.3e9,0.9e9)),
    'inference':((0.15e6,0.65e6),(0.85e9,1.9e9)),
}


def phase_value(schedule,t):
    if not schedule or schedule[0][0]!=0:raise ValueError('schedule must start at slot zero')
    val=schedule[0][1]
    for start,x in schedule:
        if t<start:break
        val=x
    return val


def make_config():
    cfg={k:getattr(base_config,k) for k in dir(base_config) if k.isupper() and not k.startswith('_')}
    # V2.2's 72D arrival feature scales by ARRIVAL_HIGH. Extend the scale to 1
    # so high-burst arrival probabilities are not all clipped to 1.
    cfg['ARRIVAL_HIGH']=1.0
    return SimpleNamespace(**cfg)


class PeakTaskGenerator:
    def __init__(self,env,seed):
        self.env=env
        self.rng=np.random.default_rng(int(seed)+23)

    def generate(self,arrival_rate):
        n=self.env.num_users
        s=SCENARIOS[self.env.scenario]
        p=float(arrival_rate)
        arrival=self.rng.random(n)<p
        # A deterministic fraction of devices are busy at peak; still same
        # exogenous demand for every policy and seed.
        if self.env.scenario=='flash_crowd_recovery' and 95<=self.env.current_step<205:
            user_bias=np.r_[np.repeat(1.0,n//2), np.repeat(0.70,n-n//2)]
            arrival=self.rng.random(n)<np.minimum(0.99,p*user_bias)
        mix=(phase_value(s['phase_mix'],self.env.current_step)
             if 'phase_mix' in s else s['mix'])
        names=list(mix);probs=np.asarray([mix[k] for k in names],float)
        probs=probs/probs.sum()
        typ=self.rng.choice(len(names),size=n,p=probs)
        data=np.zeros(n,float);cyc=np.zeros(n,float)
        for i,name in enumerate(names):
            ids=(typ==i)&arrival
            (dl,du),(cl,cu)=TASK_RANGES[name]
            count=int(ids.sum())
            if count:
                data[ids]=self.rng.uniform(dl,du,count)
                cyc[ids]=self.rng.uniform(cl,cu,count)
        return {'arrival':arrival.astype(int),'data_size':data,'cpu_cycles':cyc}


class PeakMECEnvironment(MECEnvironment):
    def __init__(self,scenario='reference'):
        if scenario not in SCENARIOS:raise ValueError('unknown scenario '+str(scenario))
        self.scenario=scenario
        cfg=make_config()
        cfg.NOISE_DENSITY *= SCENARIOS[scenario]['noise']
        super().__init__(cfg)

    def _initialize_rng(self,seed):
        super()._initialize_rng(seed)
        # Reference uses original TaskGenerator to guarantee identical outcomes
        # with the original V2 environment for the same seed and actions.
        if self.scenario!='reference':
            self.task_generator=PeakTaskGenerator(self,seed)

    def get_arrival_rate(self):
        return float(phase_value(SCENARIOS[self.scenario]['schedule'],self.current_step))


def fixed_action(policy,raw,n=10):
    if policy=='all_local':return np.r_[np.zeros(n),1.,1.]
    if policy=='quarter':return np.r_[np.full(n,0.25),1.,1.]
    if policy=='half_offload':return np.r_[np.full(n,0.5),1.,1.]
    if policy=='three_quarter':return np.r_[np.full(n,0.75),1.,1.]
    if policy=='all_edge':return np.r_[np.ones(n),1.,1.]
    if policy=='queue_aware_rule':
        # This heuristic is fixed before evaluations; rule has no access to
        # unarrived jobs, future demands or hidden scenario/task-type labels.
        local=np.asarray(raw['local_queue'],float)
        tx=np.asarray(raw['transmission_queue'],float)
        edge=np.asarray(raw['edge_compute_queue'],float)
        rate=np.maximum(np.asarray(raw['rate'],float),1.)
        # Local CPU per-device: 0.5-1.5GHz; use nominal 1GHz because local CPU
        # frequencies are NOT observed by the current policy state.
        local_wait=local/1e9
        link_wait=tx/rate
        edge_wait=np.mean(edge)/max(2e9,1.)
        advantage=np.clip(local_wait-(link_wait+edge_wait),-10.,10.)
        offload=np.clip(.25+.18*advantage,0.,.65)
        return np.r_[offload,1.,1.]
    raise ValueError('unknown policy '+policy)


FIXED_POLICIES=('all_local','quarter','half_offload','three_quarter','all_edge','queue_aware_rule')
