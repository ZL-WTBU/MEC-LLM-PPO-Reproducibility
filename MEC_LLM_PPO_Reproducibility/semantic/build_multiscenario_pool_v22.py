"""Reproducible, *unlabeled* multi-scenario MEC sampling and 200-state selection.

100% local. No OpenAI/Qwen imports or network requests.
No simulator physics is modified. Scenario parameters change only task demand,
arrival schedule, radio noise and the data-collection behavior policy. Total
bandwidth, edge capacity, local CPU ranges and slot duration remain fixed to
match the existing v2.2 physics teacher prompt and 99D student input.

IMPORTANT: proxy_stage is a descriptive sampling stratum, not a true label,
not a Qwen answer and not an optimized action. The simulator is deliberately
independent of any claimed performance advantage of LLM-based methods.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import config
from environment.mec_env import MECEnvironment
from semantic.features_v22 import sample_from_raw, history_entry, model_input
from semantic.physics_qc_v22 import physical_evidence

SPLITS = ('train', 'validation', 'test')
DEFAULT_SEEDS = {'train': (101, 102, 103, 104, 105),
                 'validation': (201, 202), 'test': (301, 302)}
DEFAULT_QUOTAS = {'train': 140, 'validation': 30, 'test': 30}
SCHEMA = 'mec-multiscenario-unlabeled-states-v2.2-1'


@dataclass(frozen=True)
class Scenario:
    name: str
    purpose: str
    policy: str
    overrides: dict


# Each physical parameter is within a transparent simulated workload regime;
# there are no fabricated queues or hand-assigned semantic labels.
SCENARIOS = (
    Scenario('baseline', 'Reference stochastic traffic and resource control', 'random', {}),
    Scenario('uplink_constrained', 'Radio-impaired, data-heavy offloading', 'offload_heavy', {
        'NOISE_DENSITY': 5e-17, 'MIN_TASK_DATA': 1.5e6, 'MAX_TASK_DATA': 3e6,
        'MIN_TASK_CYCLES': .4e9, 'MAX_TASK_CYCLES': .9e9,
    }),
    Scenario('local_compute_constrained', 'CPU-intensive local task processing', 'all_local', {
        'MIN_TASK_CYCLES': .8e9, 'MAX_TASK_CYCLES': 1.4e9,
    }),
    Scenario('edge_compute_constrained', 'Small-data CPU-heavy tasks with edge offloading', 'all_edge', {
        'MIN_TASK_DATA': .05e6, 'MAX_TASK_DATA': .18e6,
        'MIN_TASK_CYCLES': .9e9, 'MAX_TASK_CYCLES': 1.7e9,
        'NOISE_DENSITY': 3e-18,
        'ARRIVAL_LOW': .12, 'ARRIVAL_NORMAL': .28,
    }),
    Scenario('coupled_constraints', 'Simultaneous local, edge and wireless pressure', 'partial', {
        'MIN_TASK_DATA': .3e6, 'MAX_TASK_DATA': .8e6,
        'MIN_TASK_CYCLES': .8e9, 'MAX_TASK_CYCLES': 1.6e9,
        'ARRIVAL_LOW': .15, 'ARRIVAL_NORMAL': .30,
    }),
    Scenario('light_resources', 'Task arrivals sparse relative to physical capacity', 'partial', {
        'MIN_TASK_DATA': .2e6, 'MAX_TASK_DATA': .5e6,
        'MIN_TASK_CYCLES': .1e9, 'MAX_TASK_CYCLES': .25e9,
        'ARRIVAL_LOW': .01, 'ARRIVAL_NORMAL': .03, 'ARRIVAL_HIGH': .08,
    }),
    Scenario('burst_and_recovery', 'Early burst followed by an extended drain period', 'partial', {
        'LOAD_STAGE_1': 40, 'LOAD_STAGE_2': 80,
        'LOAD_STAGE_3': 190, 'LOAD_STAGE_4': 440,
        'ARRIVAL_LOW': .01, 'ARRIVAL_NORMAL': .08,
        'MIN_TASK_DATA': .4e6, 'MAX_TASK_DATA': 1.0e6,
        'MIN_TASK_CYCLES': .3e9, 'MAX_TASK_CYCLES': .6e9,
    }),
    Scenario('residual_backlog', 'Low current arrivals after an earlier high-load period', 'offload_heavy', {
        'LOAD_STAGE_1': 50, 'LOAD_STAGE_2': 80,
        'LOAD_STAGE_3': 210, 'LOAD_STAGE_4': 440,
        'ARRIVAL_LOW': .03, 'ARRIVAL_NORMAL': .12,
        'MIN_TASK_DATA': 1.2e6, 'MAX_TASK_DATA': 2.2e6,
        'NOISE_DENSITY': 2e-17,
    }),
)

# These values also occur literally inside teacher_prompt_v22.py. Altering
# them without updating the prompt would misdescribe the physics to Qwen.
FROZEN_TEACHER_CAPACITY = {
    'NUM_USERS': 10, 'TIME_SLOT': .1, 'TOTAL_BANDWIDTH': 20e6,
    'EDGE_CPU_CAPACITY': 20e9, 'LOCAL_CPU_MIN': .5e9, 'LOCAL_CPU_MAX': 1.5e9,
}


def scenario_config(scenario):
    defaults={key:getattr(config,key) for key in dir(config) if key.isupper()}
    defaults.update(scenario.overrides)
    for k,v in FROZEN_TEACHER_CAPACITY.items():
        if not math.isclose(float(defaults[k]), v, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Qwen prompt capacity mismatch: '+k)
    assert .0 <= defaults['ARRIVAL_LOW'] <= 1
    assert .0 <= defaults['ARRIVAL_NORMAL'] <= 1
    assert .0 <= defaults['ARRIVAL_HIGH'] <= 1
    # Fixed normalization denominator of 0.5 in existing 99D features.
    if max(defaults['ARRIVAL_LOW'], defaults['ARRIVAL_NORMAL'], defaults['ARRIVAL_HIGH']) > .5:
        raise ValueError('arrival > 0.5 would clip existing 99D features')
    return SimpleNamespace(**defaults)


def choose_action(policy, cfg, rng, time_slot):
    n=cfg.NUM_USERS
    if policy=='random':
        return np.r_[rng.uniform(0,1,n),rng.uniform(.2,1,2)]
    if policy=='all_local': return np.r_[np.zeros(n),1.,1.]
    if policy=='all_edge': return np.r_[np.ones(n),1.,1.]
    if policy=='partial': return np.r_[np.full(n,.5),1.,1.]
    if policy=='offload_heavy': return np.r_[np.full(n,.85),1.,1.]
    raise ValueError('unsupported sampling policy '+policy)


def proxy_stratum(state):
    """Loose *sampling signature*, NOT a physical ground-truth classification.

    Mean-queue/mean-service proxies can obscure per-user heterogeneity and
    scheduling differences. This is useful for selecting diverse states only.
    """
    p=physical_evidence(state)
    uplink=p['uplink_clearance_proxy_s_ratio_of_means']
    local=max(p['local_clearance_reference_range_s'])
    edge=p['edge_clearance_proxy_s_equal_cpu_share']
    if uplink is None:
        return 'undefined_radio_rate'
    values=sorted([('communication',uplink),('local',local),('edge',edge)],
                  key=lambda x:(-x[1],x[0]))
    highest=values[0][1]
    if highest<.10: return 'nearly_empty'
    if highest<.30: return 'low_pressure'
    if values[1][1]>=.30 and highest/ max(values[1][1],1e-9) <1.8:
        return 'coupled_proxy'
    return values[0][0]+'_proxy_dominant'


def stage_name(step,cfg):
    """Load-schedule stage differs by scenario; not hardcoded time bins."""
    cuts=[cfg.LOAD_STAGE_1,cfg.LOAD_STAGE_2,cfg.LOAD_STAGE_3,cfg.LOAD_STAGE_4]
    return next((f'stage{i+1}' for i,x in enumerate(cuts) if step<x),'stage5')


def collect_scenario_states(scenario, seed, split, steps=500, stride=10):
    if not isinstance(scenario,Scenario):raise TypeError('Scenario expected')
    if steps<1 or steps>500 or stride<1:raise ValueError('steps 1..500, stride >=1')
    cfg=scenario_config(scenario)
    env=MECEnvironment(cfg)
    env.reset(seed=seed)
    # Per-scenario action RNG; random policies reproducible without sharing
    # accidental action traces across different scenario profiles.
    hsh=int(hashlib.sha256(scenario.name.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed*10007+hsh)
    history=deque(maxlen=5)
    result=[]
    previous_info=None
    for t in range(steps):
        current=env._get_state(env.get_arrival_rate())
        if t%stride==0:
            item=sample_from_raw(current,cfg,history)
            item.update({
                'sample_id':f'msp_{scenario.name}_run{seed}_step{t:04d}',
                'sampling_schema':SCHEMA,
                'trajectory_seed':int(seed), 'trajectory_id':f'{scenario.name}_run{seed}',
                'dataset_split':split, 'scenario_id':scenario.name,
                'scenario_purpose':scenario.purpose,'sampling_policy':scenario.policy,
                'scenario_overrides':scenario.overrides,
                'time_slot':int(t),'time_slot_duration_s':float(cfg.TIME_SLOT),
                'load_stage':stage_name(t,cfg),
                'last_action_edge_cpu_allocation_cycles_per_s':(
                    np.asarray(previous_info['edge_cpu']).astype(float).tolist()
                    if previous_info is not None else None),
                'last_action_bandwidth_allocation_Hz':(
                    np.asarray(previous_info['bandwidth']).astype(float).tolist()
                    if previous_info is not None else None),
            })
            item['sampling_proxy_stratum']=proxy_stratum(item)
            item['sampling_trend_reference']=physical_evidence(item)['recent_pending_workload_trend_10pct_reference']
            # Exact common 99D input contract. No change to teacher, PPO or student.
            model_input(item)
            result.append(item)
        history.append(history_entry(current))
        _,_,previous_info=env.step(choose_action(scenario.policy,cfg,rng,t))
        # Audit the real simulator's conservation law, not just output format.
        if t%max(1,stride)==0:
            for residual in previous_info['conservation'].values():
                if np.max(np.abs(residual))>1e-2:
                    raise RuntimeError(f'queue/workload conservation failure in {scenario.name} {seed} {t}')
    return result


def collect_all(scenarios=SCENARIOS,seeds_by_split=DEFAULT_SEEDS,steps=500,stride=10):
    seen={}
    output=[]
    for split in SPLITS:
        if split not in seeds_by_split or not seeds_by_split[split]:
            raise ValueError('all splits must have trajectory seeds')
        for seed in seeds_by_split[split]:
            if seed in seen:
                raise ValueError(f'seed leakage: {seed} is in {split} and {seen[seed]}')
            seen[seed]=split
    for scenario in scenarios:
        for split in SPLITS:
            for seed in seeds_by_split[split]:
                output.extend(collect_scenario_states(scenario,int(seed),split,steps,stride))
    return output


def select_pool(rows, quotas=None, min_gap_slots=20):
    """Greedy coverage of scenarios, proxy strata, trends, load stages & seeds.

    Splits are inherited from unique simulation seeds. Different splits never
    share a seed or a trajectory. No teacher labels are needed for selection.
    """
    quotas=quotas or DEFAULT_QUOTAS
    if set(quotas)!=set(SPLITS) or any(not isinstance(quotas[s],int) or quotas[s]<0 for s in SPLITS):
        raise ValueError('invalid split quotas')
    if min_gap_slots<0:raise ValueError('min_gap_slots must be >= 0')
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('duplicate sample ids')
    seed_split={}
    for r in rows:
        s=r['dataset_split'];seed=int(r['trajectory_seed'])
        if s not in SPLITS:raise ValueError('unexpected split')
        if seed in seed_split and seed_split[seed]!=s:
            raise ValueError('seed leakage across splits')
        seed_split[seed]=s
        if len(r['observation_72d'])!=72:raise ValueError('invalid observation length')
    selection=[]
    for split in SPLITS:
        available=sorted((r for r in rows if r['dataset_split']==split),
                         key=lambda r:(r['scenario_id'],r['trajectory_seed'],r['time_slot']))
        if len(available)<quotas[split]:raise ValueError(f'not enough states in {split}')
        picked=[]
        # Initialization can contribute many nearly identical empty-queue
        # states; cap these before using expensive teacher label budgets.
        cap_nearly_empty=max(1,math.ceil(0.15*quotas[split]))
        cap_unknown=max(1,math.ceil(0.08*quotas[split]))
        counters={k:Counter() for k in ['scenario_id','sampling_proxy_stratum',
                                        'sampling_trend_reference','load_stage','trajectory_id']}
        while len(picked)<quotas[split]:
            # Give rare stratum/phase balanced per-split representation without
            # hand-labelling 'bottleneck' categories. Restrict nearby samples.
            pool=[r for r in available if all(
                r['trajectory_id']!=p['trajectory_id'] or
                abs(r['time_slot']-p['time_slot'])>=min_gap_slots for p in picked)]
            if not pool:
                raise ValueError('selection capacity exhausted: reduce min_gap_slots or generate more trajectories')
            limited=[r for r in pool if (
                r['sampling_proxy_stratum']!='nearly_empty' or
                counters['sampling_proxy_stratum']['nearly_empty']<cap_nearly_empty
            ) and (
                r['sampling_trend_reference']!='unknown' or
                counters['sampling_trend_reference']['unknown']<cap_unknown
            )]
            if limited:pool=limited
            def score(r):
                c=counters
                # Lexicographic balanced coverage. Physical-state bin counts
                # influence only diversity, not any ground-truth label.
                return (c['scenario_id'][r['scenario_id']],
                        c['sampling_proxy_stratum'][r['sampling_proxy_stratum']],
                        c['sampling_trend_reference'][r['sampling_trend_reference']],
                        c['load_stage'][r['load_stage']],
                        c['trajectory_id'][r['trajectory_id']],
                        r['time_slot'],r['sample_id'])
            chosen=min(pool,key=score)
            picked.append(chosen)
            available.remove(chosen)
            for k in counters:counters[k][chosen[k]]+=1
        selection.extend(picked)
    if len(selection)!=sum(quotas.values()):raise AssertionError('selection size error')
    return sorted(selection,key=lambda r:(SPLITS.index(r['dataset_split']),
                                          r['scenario_id'],r['trajectory_seed'],r['time_slot']))


def coverage_report(all_states,selected,quotas,steps,stride):
    counts=lambda field,rs:dict(sorted(Counter(str(r[field]) for r in rs).items()))
    out={
        'status':'UNLABELED simulation states; not teacher API responses or ground-truth bottleneck labels',
        'sampling_schema':SCHEMA,
        'total_generated':len(all_states),'total_selected':len(selected),
        'parameters':{'steps_per_trajectory':steps,'stride':stride,
                      'teacher_reference_capacities_frozen':FROZEN_TEACHER_CAPACITY},
        'seeds_by_split':{split:sorted({r['trajectory_seed'] for r in selected
                                       if r['dataset_split']==split}) for split in SPLITS},
        'selected_by_split':counts('dataset_split',selected),
        'selected_by_scenario':counts('scenario_id',selected),
        'selected_by_proxy_stratum':counts('sampling_proxy_stratum',selected),
        'selected_by_trend_reference':counts('sampling_trend_reference',selected),
        'selected_by_load_stage':counts('load_stage',selected),
        'full_pool_by_proxy_stratum':counts('sampling_proxy_stratum',all_states),
        'full_pool_by_trend_reference':counts('sampling_trend_reference',all_states),
        'scenarios':[{ 'name':s.name,'purpose':s.purpose,'policy':s.policy,
                       'overrides':s.overrides} for s in SCENARIOS],
        'warnings':[],
    }
    if out['selected_by_split']!={k:int(v) for k,v in quotas.items()}:
        raise AssertionError('split allocation mismatch')
    for required in ('communication_proxy_dominant','local_proxy_dominant',
                     'edge_proxy_dominant','coupled_proxy','nearly_empty'):
        if required not in out['selected_by_proxy_stratum']:
            out['warnings'].append('Missing selected evidence pattern: '+required)
    n=len(selected)
    if out['selected_by_proxy_stratum'].get('nearly_empty',0)>math.ceil(.15*n)+3:
        out['warnings'].append('Near-empty initialization states exceed 15% of selection')
    if out['selected_by_trend_reference'].get('unknown',0)>math.ceil(.08*n)+3:
        out['warnings'].append('Unknown-history states exceed 8% of selection')
    if 'decreasing' not in out['selected_by_trend_reference']:
        out['warnings'].append('No decreasing short-window backlog trend selected')
    if len(out['selected_by_scenario'])!=len(SCENARIOS):
        out['warnings'].append('Not all scenarios selected')
    return out


def save_jsonl(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def validate_selected(selected, quotas=DEFAULT_QUOTAS, min_gap_slots=20):
    if len(selected)!=sum(quotas.values()):raise AssertionError('not 200 states')
    if len({r['sample_id'] for r in selected})!=len(selected):raise AssertionError('duplicate ID')
    by_seed=defaultdict(set);by_track=defaultdict(list)
    for row in selected:
        by_seed[row['trajectory_seed']].add(row['dataset_split'])
        by_track[row['trajectory_id']].append(row['time_slot'])
        if not np.isfinite(model_input(row)).all():raise AssertionError('invalid 99D')
    if any(len(ss)!=1 for ss in by_seed.values()):raise AssertionError('cross-split seed leakage')
    for tid,steps in by_track.items():
        if any(b-a<min_gap_slots for a,b in zip(sorted(steps),sorted(steps)[1:])):
            raise AssertionError('adjacent sample leakage within trajectory: '+tid)
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-dir',default='datasets/multiscenario_v22')
    ap.add_argument('--steps',type=int,default=500)
    ap.add_argument('--stride',type=int,default=10)
    ap.add_argument('--train',type=int,default=140)
    ap.add_argument('--validation',type=int,default=30)
    ap.add_argument('--test',type=int,default=30)
    ap.add_argument('--min-gap-slots',type=int,default=20)
    args=ap.parse_args()
    quotas={s:getattr(args,s) for s in SPLITS}
    states=collect_all(steps=args.steps,stride=args.stride)
    chosen=select_pool(states,quotas,min_gap_slots=args.min_gap_slots)
    validate_selected(chosen,quotas,args.min_gap_slots)
    out=Path(args.out_dir)
    all_path=out/'unlabeled_all_states_v22.jsonl'
    pool_path=out/'unlabeled_candidate_states_200_v22.jsonl'
    report_path=out/'candidate_coverage_v22.json'
    save_jsonl(all_path,states)
    save_jsonl(pool_path,chosen)
    report=coverage_report(states,chosen,quotas,args.steps,args.stride)
    report['file_sha256']={
        'all_states':hashlib.sha256(all_path.read_bytes()).hexdigest(),
        'candidate_states_200':hashlib.sha256(pool_path.read_bytes()).hexdigest(),
    }
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print('Generated',len(states),'UNLABELED states; selected',len(chosen),'UNLABELED candidates.')
    for key in ['selected_by_split','selected_by_scenario','selected_by_proxy_stratum',
                'selected_by_trend_reference','warnings']:
        print(key,json.dumps(report[key],ensure_ascii=False))
    print('Data files:',all_path,pool_path,report_path)
    print('No API calls. No pseudo-labels assigned.')

if __name__=='__main__': main()
