"""Build unlabeled, heterogeneous burst/recovery states for REAL Qwen annotation.

Output is an auditable candidate pool only. Never generates teacher labels.
Trajectory split by independent seeds; all sampled observations precede actions.
"""
import argparse,hashlib,json
from collections import Counter,defaultdict,deque
from pathlib import Path
import numpy as np
from semantic.peak_scenarios_v254 import PeakMECEnvironment,SCENARIOS,TRAIN_SCENARIOS,fixed_action
from semantic.features_v22 import sample_from_raw,model_input,history_entry


def _pool(scene,seed,policy,split,steps=500,stride=10):
    env=PeakMECEnvironment(scene)
    env.reset(seed=seed);hist=deque(maxlen=5);rows=[]
    for t in range(min(steps,env.max_steps)):
        raw=env._get_state(env.get_arrival_rate())
        if t%stride==0:
            state=sample_from_raw(raw,env.config,hist)
            state.update({'sample_id':f'peak_{scene}_{policy}_seed{seed}_t{t:04d}',
                          'trajectory_id':f'{scene}/{policy}/{seed}',
                          'trajectory_seed':int(seed),'dataset_split':split,
                          'scenario':scene,'sampling_policy':policy,
                          'time_slot':t,'time_slot_duration_s':env.time_slot,
                          'source_type':'synthetic_observed_mec_state_unlabeled'})
            # Numeric input is exactly 99 dims, before the current action.
            model_input(state)
            row=state['raw_queue_means'];
            lc=row['local_cycles']/1e9;tx=row['uplink_bytes']/1e6;ec=row['edge_cycles']/1e9
            if lc+tx+ec<.05:bucket='near_empty'
            elif sorted((lc,tx,ec))[-2]>0.60*max(lc,tx,ec):bucket='mixed'
            else:bucket=['local','uplink','edge'][int(np.argmax((lc,tx,ec)))]
            state['sampling_stratum']=bucket
            rows.append(state)
        hist.append(history_entry(raw))
        env.step(fixed_action(policy,raw,env.num_users))
    return rows


def _select(rows,n,seed):
    # Balance several physical states by observed pressure; they are NOT labels.
    if len(rows)<n:raise ValueError(f'insufficient samples {len(rows)} for {n}')
    rng=np.random.default_rng(int(seed));groups=defaultdict(list)
    for row in rows:groups[row['sampling_stratum']].append(row)
    for v in groups.values():rng.shuffle(v)
    keys=sorted(groups,key=lambda x:len(groups[x]),reverse=True)
    picked=[];last_by_trajectory=defaultdict(list)
    for _ in range(n):
        best=None
        for k in sorted(keys,key=lambda k:(sum(x['sampling_stratum']==k for x in picked),-len(groups[k]))):
            for idx,x in enumerate(groups[k]):
                # At least 10 slots between selected states of one trajectory.
                hist=last_by_trajectory[x['trajectory_id']]
                if not any(abs(int(x['time_slot'])-z)<10 for z in hist):
                    best=k,idx,x;break
            if best:break
        if not best:raise ValueError('pool exhausted after stratification')
        k,ix,x=best;groups[k].pop(ix);picked.append(x)
        last_by_trajectory[x['trajectory_id']].append(int(x['time_slot']))
    return sorted(picked,key=lambda x:x['sample_id'])


def _write(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out,per_scene_train=160,per_scene_val=32,per_scene_test=32,
          steps=500,stride=10):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Five training trajectories per scenario; 2 each for validation/test.
    split_seeds={'train':[111,112,113,114,115],
                 'validation':[211,212],
                 'test':[311,312]}
    policies=['all_local','quarter','half_offload','all_edge','queue_aware_rule']
    manifest={}
    result=[]
    for split,seeds in split_seeds.items():
        scenes=list(TRAIN_SCENARIOS)
        if split=='test':scenes.append('unseen_joint_stress')
        for scene in scenes:
            pool=[]
            for ix,seed in enumerate(seeds):
                # One behavior policy per independent trajectory; across the
                # train seeds all five behaviors are represented.
                pol=policies[ix % len(policies)]
                pool.extend(_pool(scene,seed,pol,split,steps,stride))
            quota={'train':per_scene_train,'validation':per_scene_val,'test':per_scene_test}[split]
            selected=_select(pool,quota,sum(seeds)+len(scene)*31)
            result.extend(selected)
            manifest[split+'/'+scene]={'sampled':len(selected),'available':len(pool),
                'sampling_strata':dict(Counter(x['sampling_stratum'] for x in selected))}
    if len({x['sample_id'] for x in result})!=len(result):raise RuntimeError('duplicate samples')
    byseed=defaultdict(set)
    for x in result:byseed[x['trajectory_seed']].add(x['dataset_split'])
    if any(len(s)>1 for s in byseed.values()):raise RuntimeError('trajectory split leakage')
    dest=out/'peak_states_v254.jsonl';sha=_write(dest,result)
    counts=dict(Counter(x['dataset_split'] for x in result))
    report={'state_file':str(dest),'sha256':sha,'counts':counts,
            'target_paid_qwen_calls_train_and_val':counts['train']+counts['validation'],
            'train_scenarios':list(TRAIN_SCENARIOS),'whole_scenario_holdout':'unseen_joint_stress',
            'metadata':manifest,'source':'synthetic MEC simulator observations, NOT Qwen labels',
            'note':'Stratum is sampling aid only; never substitute for teacher response.'}
    (out/'peak_pool_manifest_v254.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='datasets/peak_teacher_pool_v254')
    p.add_argument('--train-per-scene',type=int,default=160)
    p.add_argument('--val-per-scene',type=int,default=32)
    p.add_argument('--test-per-scene',type=int,default=32)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--stride',type=int,default=10)
    a=p.parse_args();r=build(a.out,a.train_per_scene,a.val_per_scene,a.test_per_scene,a.steps,a.stride)
    print(json.dumps({'counts':r['counts'],'paid_qwen_label_target':r['target_paid_qwen_calls_train_and_val'],
                      'state_file':r['state_file']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
