"""Supplementary multi-policy state sampling for later stronger LLM experiments.

No API calls. Split by seed across ALL policies to prevent seed-level leakage.
Existing 250 V2.1 samples remain intact. Samples here are UNLABELED.
"""
import argparse
from collections import deque,Counter
import json
from pathlib import Path
import numpy as np
import config
from environment.mec_env import MECEnvironment
from semantic.features_v22 import sample_from_raw,history_entry

POLICIES=('random','local','partial','edge')


def collect_diverse(seeds,policies=POLICIES,steps=500,stride=10):
    if len(set(seeds))!=len(seeds):
        raise ValueError('seeds must be unique')
    if stride<1 or steps<1:
        raise ValueError('stride and steps must be positive')
    if any(p not in POLICIES for p in policies):
        raise ValueError('unsupported sampling policy')
    collected=[]
    for seed_index,seed in enumerate(seeds):
        split=('train' if seed_index%5<3 else 'validation' if seed_index%5==3 else 'test')
        for policy in policies:
            env=MECEnvironment(config)
            env.reset(seed=int(seed))
            rng=np.random.default_rng(int(seed)+700001)
            history=deque(maxlen=5)
            for step in range(min(steps,env.max_steps)):
                raw=env._get_state(env.get_arrival_rate())
                if step%stride==0:
                    row=sample_from_raw(raw,config,history)
                    row.update({
                        'sample_id':f'policy{policy}_run{seed}_step{step:04d}',
                        'trajectory_seed':int(seed),
                        'sampling_policy':policy,
                        'dataset_split':split,
                        'time_slot':int(step),
                        'time_slot_duration_s':float(config.TIME_SLOT),
                    })
                    collected.append(row)
                history.append(history_entry(raw))
                if policy=='random':
                    action=np.r_[rng.uniform(0,1,config.NUM_USERS),rng.uniform(.2,1,2)]
                else:
                    ratio={'local':0.,'partial':.5,'edge':1.}[policy]
                    action=np.r_[np.full(config.NUM_USERS,ratio),1.,1.]
                env.step(action)
    return collected


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(42,57)))
    p.add_argument('--policies',nargs='+',choices=POLICIES,default=list(POLICIES))
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--stride',type=int,default=10)
    p.add_argument('--out',default='datasets/diverse_semantic_states.jsonl')
    args=p.parse_args()
    rows=collect_diverse(args.seeds,args.policies,args.steps,args.stride)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print('Unlabeled states:',len(rows),'split:',dict(Counter(x['dataset_split'] for x in rows)))
    print('Policies:',dict(Counter(x['sampling_policy'] for x in rows)))
    print('Output:',out,'No LLM calls.')

if __name__=='__main__':main()
