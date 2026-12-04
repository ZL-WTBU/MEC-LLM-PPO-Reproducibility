"""Combine actual matched MEC evaluations into a compact five-method result table.

The analyzer does not filter scenarios or training seeds, generate values, or
refit models. Full, matched results are saved for review and figure preparation.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

METHODS = {
    'student_v23': 'LLM-PPO',
    'numeric99': 'Raw-PPO',
    'rule112': 'SimpleFeature-PPO',
    'learned112': 'LearnedEncoder-PPO',
    'sac_numeric99': 'SAC',
}
METRICS = ('total_reward', 'completion_rate', 'mean_completed_delay_s',
           'mean_queue_gcycles_per_user', 'mean_energy_joules_per_user_slot',
           'mean_offload')


def read_records(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(obj.get('records'), list) or not obj['records']:
        raise ValueError('Missing records in '+str(path))
    return obj['records']


def compile_comparison(ppo, sac, learned):
    indexed = {}
    for records in (ppo, sac, learned):
        for row in records:
            mode = row['mode']
            if mode not in METHODS:
                continue
            key = (mode, str(row['scenario']), int(row['train_seed']), int(row['eval_seed']))
            if key in indexed:
                raise ValueError('Duplicate result record: '+str(key))
            indexed[key] = row
    modes = set(k[0] for k in indexed)
    if modes != set(METHODS):
        raise ValueError('Missing/extraneous method(s): found '+str(sorted(modes)))
    observations = {mode: {k[1:] for k in indexed if k[0] == mode} for mode in METHODS}
    common = next(iter(observations.values()))
    if any(keys != common for keys in observations.values()):
        raise ValueError('Method records have different scenarios/seeds; refuse incomplete merge')
    summary = []
    paired = []
    for scene in sorted({x[0] for x in common}):
        scene_keys = sorted(x for x in common if x[0] == scene)
        for mode in METHODS:
            rr = [indexed[(mode,)+key] for key in scene_keys]
            line = {'scenario': scene, 'method': METHODS[mode],
                    'mode': mode, 'training_seed_count': len({x[1] for x in scene_keys}),
                    'evaluation_records': len(rr)}
            for metric in METRICS:
                v = [float(r[metric]) for r in rr if r.get(metric) is not None]
                line[metric] = float(np.mean(v)) if v else None
            summary.append(line)
        for baseline in ('numeric99','rule112','learned112','sac_numeric99'):
            for scene_key in scene_keys:
                ours = indexed[('student_v23',)+scene_key]
                other = indexed[(baseline,)+scene_key]
                paired.append({
                    'scenario': scene, 'baseline': METHODS[baseline],
                    'train_seed': scene_key[1], 'eval_seed': scene_key[2],
                    'reward_delta': float(ours['total_reward'])-float(other['total_reward']),
                    'completion_delta': float(ours['completion_rate'])-float(other['completion_rate']),
                    'queue_reduction': float(other['mean_queue_gcycles_per_user'])-float(ours['mean_queue_gcycles_per_user']),
                    'delay_reduction': float(other['mean_completed_delay_s'])-float(ours['mean_completed_delay_s'])
                })
    return summary, paired


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo-eval',required=True)
    p.add_argument('--sac-eval',required=True)
    p.add_argument('--learned-eval',required=True)
    p.add_argument('--out', default='runs/v256_paper_comparison')
    args=p.parse_args(argv)
    summary, paired = compile_comparison(read_records(args.ppo_eval),
                                         read_records(args.sac_eval),
                                         read_records(args.learned_eval))
    root=Path(args.out)
    write_csv(root/'all_methods_scenario_means.csv',summary)
    write_csv(root/'all_methods_paired_differences.csv',paired)
    (root/'coverage.json').write_text(json.dumps({
        'methods': list(METHODS.values()),
        'scenarios': sorted(set(r['scenario'] for r in summary)),
        'train_seeds': sorted(set(r['train_seed'] for r in paired)),
        'eval_seeds': sorted(set(r['eval_seed'] for r in paired)),
        'comparison_scope': 'Real matched evaluations; no synthetic performance numbers',
        'status': 'descriptive summaries only',
    },ensure_ascii=False, indent=2),encoding='utf8')
    print('Wrote',root.resolve(),'\n',len(summary),'scenario-means,',len(paired),'paired contrasts')

if __name__=='__main__':main()
