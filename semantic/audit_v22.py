"""Audit generated numerical MEC samples and their original V2.1 prompts.
This checks inputs, not validity of nonexistent LLM labels.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from semantic.label_offline_v22 import read_jsonl
from semantic.features_v22 import model_input


def audit(states,prompts):
    errors=[];warnings=[]
    if len(states)!=len(prompts):errors.append('mismatched state/prompt counts')
    ids=[r.get('sample_id') for r in states]
    if len(set(ids))!=len(ids):errors.append('duplicate IDs')
    pids=[r.get('sample_id') for r in prompts]
    if ids!=pids:errors.append('state/prompt ID order differs')
    arr=np.stack([model_input(r) for r in states])
    raw=np.stack([np.asarray(r['observation_72d']) for r in states])
    splits=Counter(r['dataset_split'] for r in states)
    seeds=Counter(r['trajectory_seed'] for r in states)
    split_by_trajectory={}
    for r in states:
        split_by_trajectory.setdefault(r['trajectory_seed'],set()).add(r['dataset_split'])
    if any(len(s)!=1 for s in split_by_trajectory.values()):
        errors.append('split leakage: identical trajectory seed in multiple splits')
    if len(split_by_trajectory)<10:
        warnings.append('only '+str(len(split_by_trajectory))+' independent trajectories: insufficient robust generalization evidence')
    if splits['train']<200:
        warnings.append('only '+str(splits['train'])+' train states: preliminary knowledge-distillation scale')
    counts=Counter(str(r['arrival_probability']) for r in states)
    if len(counts)<3:
        warnings.append('fewer than 3 load levels')
    if all(r.get('recent_state_history',[])==[] for r in states):
        warnings.append('no history available')
    # No same seed in train and test, even if strides yield correlated neighbors.
    for i,prompt in enumerate(prompts):
        try:
            u=json.loads(prompt['user_prompt'])
            if len(u['normalized_observation_72d'])!=72:
                errors.append(f'old prompt {i} observation dimension mismatch')
        except (KeyError,ValueError,TypeError) as exc:
            errors.append(f'old prompt {i} invalid: {type(exc).__name__}')
    return {
        'state_rows':len(states),'original_prompt_rows':len(prompts),
        'split_counts':dict(splits),'seed_counts':{str(k):v for k,v in seeds.items()},
        'load_counts':dict(counts),
        'raw_state_shape':list(raw.shape),
        'enhanced_encoder_state_shape':list(arr.shape),
        'raw_state_range':[float(raw.min()),float(raw.max())],
        'enhanced_state_range':[float(arr.min()),float(arr.max())],
        'nonfinite_count':int(np.sum(~np.isfinite(arr))),
        'constant_raw_state_features':np.flatnonzero(raw.std(axis=0)<1e-12).tolist(),
        'errors':errors,'warnings':warnings,
        'status':'PASS' if not errors else 'FAIL',
        'caution':'No LLM API labels have been produced. Data coverage is not evidence of PPO performance.',
    }


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--states',default='datasets/semantic_states.jsonl')
    p.add_argument('--original-prompts',default='datasets/semantic_states_teacher_prompts.jsonl')
    p.add_argument('--out',default='reports/v22_data_audit.json')
    a=p.parse_args()
    result=audit(read_jsonl(a.states),read_jsonl(a.original_prompts))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['errors']:raise SystemExit(1)

if __name__=='__main__':main()
