"""Compare existing real PPO pilot JSON against fixed-action MEC controls.

This compares *descriptive* results from already seen pilot seeds. It does not
retroactively infer action distributions from an evaluation summary or claim
statistical significance from 3 independently trained agents.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

PPO_FIELDS=('total_reward','mean_completed_delay_s','mean_queue_cycles_per_user',
            'mean_slot_energy_joules_per_user','completed_task_count',
            'unfinished_task_count_at_end')


def analyze(paired,probe):
    records=paired['records'];probes=probe['records']
    eval_seeds=set(probe['seeds'])
    grouped=defaultdict(list)
    for r in records:
        if r['eval_seed'] in eval_seeds:grouped[r['mode']].append(r)
    if not grouped:raise ValueError('no overlapping evaluation seeds')
    by_probe=defaultdict(list)
    for r in probes:by_probe[r['policy']].append(r)
    if 'half_offload' not in by_probe:raise ValueError('missing halfway fixed control')
    means={}
    for mode,grp in grouped.items():
        if len({(r['train_seed'],r['eval_seed']) for r in grp})!=len(grp):
            raise ValueError('duplicate PPO evaluation')
        means[mode]={k:float(np.mean([r[k] for r in grp])) for k in PPO_FIELDS}
        means[mode]['mean_queue_gcycles_per_user']=means[mode]['mean_queue_cycles_per_user']/1e9
    fixed={}
    for policy,grp in by_probe.items():
        fixed[policy]={k:float(np.mean([r[k] for r in grp])) for k in (
            'total_reward','mean_completed_delay_s','mean_queue_gcycles_per_user',
            'mean_slot_energy_joules_per_user','completed_task_count',
            'unfinished_task_count_at_end')}
    reference=fixed['half_offload']
    diffs={}
    for mode,values in means.items():
        diffs[mode]={
            'ppo_minus_fixed_half_total_reward':values['total_reward']-reference['total_reward'],
            'ppo_minus_fixed_half_completed_tasks':values['completed_task_count']-reference['completed_task_count'],
            'ppo_minus_fixed_half_queue_gcycles_per_user':values['mean_queue_gcycles_per_user']-reference['mean_queue_gcycles_per_user'],
            'ppo_minus_fixed_half_observed_delay_s':values['mean_completed_delay_s']-reference['mean_completed_delay_s'],
        }
    return {'evaluation_seeds':sorted(eval_seeds),'train_seeds':sorted({r['train_seed'] for r in records}),
            'ppo_means':means,'fixed_control_means':fixed,
            'ppo_minus_fixed_half':diffs,'warnings':[
            'Fixed controls evaluated once per evaluation seed; PPO policies evaluated for multiple trained seed instances.',
            'This comparison uses already-seen pilot seeds and is exploratory, NOT final held-out inference.',
            'Same random exogenous trajectories were verified only within fixed-action probe; compare settings before causal claims.',
            'Reward depends on dense estimated delay, not the same quantity as observed completed-task delay.',
            'No trained PPO action trace was uploaded; inspect PPO saved models to diagnose action collapse.']}


def main():
    p=argparse.ArgumentParser();p.add_argument('--paired',required=True);p.add_argument('--probe',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    r=analyze(json.loads(Path(a.paired).read_text(encoding='utf8')),json.loads(Path(a.probe).read_text(encoding='utf8')))
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8');print('Saved',out)

if __name__=='__main__':main()
