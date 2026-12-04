"""Paired analysis on actual PPO episode outcomes, never on teacher labels.

Bootstrap clusters complete TRAIN seeds to keep evaluation replicates paired.
With fewer than ~5 independent training seeds, CI is descriptive only.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

MEASURES={
    'total_reward':+1,
    'mean_completed_delay_s':-1,
    'mean_queue_cycles_per_user':-1,
    'mean_slot_energy_joules_per_user':-1,
    'completed_task_count':+1,
    'unfinished_task_count_at_end':-1,
}


def analyze(path,reference='rule112',resamples=2000):
    rows=json.loads(Path(path).read_text(encoding='utf8'))['records']
    maps={}
    for r in rows:
        key=(int(r['train_seed']),int(r['eval_seed']))
        mk=(r['mode'],key)
        if mk in maps:raise ValueError(f'duplicate mode x trajectory: {mk}')
        maps[mk]=r
    modes=sorted({r['mode'] for r in rows})
    if reference not in modes:raise ValueError('reference mode missing')
    expected={key for mode,key in maps if mode==reference}
    if len(expected)<2:raise ValueError('not enough paired evaluation runs')
    for mode in modes:
        if {key for m,key in maps if m==mode} != expected:
            raise ValueError('missing pairing: '+mode)
    rng=np.random.default_rng(202311)
    train_seeds=sorted({s for s,e in expected})
    out={}
    for mode in modes:
        if mode==reference:continue
        data={}
        for metric,direction in MEASURES.items():
            diffs=[];by_train=defaultdict(list)
            for key in sorted(expected):
                a=maps[(mode,key)][metric];b=maps[(reference,key)][metric]
                if a is None or b is None:
                    raise ValueError(f'undefined metric {metric} for {mode} vs {reference}; inspect zero completions')
                benefit=direction*(float(a)-float(b))
                diffs.append(benefit);by_train[key[0]].append(benefit)
            # Both methods evaluated on the same seeds. Resampling TRAIN seeds
            # keeps evaluation runs within one trained policy together.
            cluster_means=np.array([np.mean(by_train[s]) for s in train_seeds])
            bootstrap=np.mean(rng.choice(cluster_means,size=(resamples,len(train_seeds)),replace=True),axis=1)
            data[metric]={
                'benefit_mean_paired':float(np.mean(diffs)),
                'benefit_ci_95_cluster_bootstrap':np.percentile(bootstrap,[2.5,97.5]).tolist(),
                'win_fraction':float(np.mean(np.asarray(diffs)>0)),
                'benefit_direction':'positive means candidate better',
            }
        out[mode]=data
    return {
        'reference_mode':reference,'train_seeds':train_seeds,
        'evaluation_pairs_per_mode':len(expected),'comparisons':out,
        'caveats':['With small numbers of train seeds, cluster-bootstrap CIs are descriptive only.',
                   'Do not claim semantic information gain: every 13D semantic vector is a deterministic function of 99D inputs.',
                   'Beware less completed work: mean completed-task delay alone is insufficient.',
                   'Before publication run same-budget multi-seed, multi-scenario evaluation with held-out seeds and check physical conservation.']}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--infile',required=True)
    ap.add_argument('--reference',default='rule112')
    ap.add_argument('--out',required=True)
    a=ap.parse_args();r=analyze(a.infile,a.reference)
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
