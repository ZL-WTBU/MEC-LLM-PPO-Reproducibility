"""Deterministically select 10-20 diverse TRAIN-only states, with old-case anchors.

Select by backlog clearance instead of just current arrivals, to catch old
backlog under a new low-load arrival regime.  No API calls whatsoever.
"""
import argparse
import json
import math
from pathlib import Path
from semantic.physics_qc_v22 import read_jsonl,physical_evidence

ANCHORS=('run42_step0050','run42_step0150','run42_step0250')


def select_probes(states,count=18,anchors=ANCHORS):
    if not 10<=count<=20:
        raise ValueError('count must be between 10 and 20')
    eligible=[s for s in states if s.get('dataset_split')=='train']
    if len({s['sample_id'] for s in eligible})!=len(eligible):
        raise ValueError('duplicate sample_id in training data')
    if len(eligible)<count:
        raise ValueError('not enough train samples')
    groups=sorted({float(s['arrival_probability']) for s in eligible})
    # Fairly distribute query budget across distinct current arrival load levels.
    selected=[]; used=set()
    byid={s['sample_id']:s for s in eligible}
    counts={g:0 for g in groups}
    for sid in anchors:
        if sid in byid and len(selected)<count:
            s=byid[sid];g=float(s['arrival_probability'])
            selected.append(s);used.add(sid);counts[g]+=1
    def signature(s):
        ev=physical_evidence(s)
        up=ev['uplink_clearance_proxy_s_ratio_of_means']
        if up is None:up=1e3
        return (math.log1p(up),math.log1p(ev['local_clearance_reference_range_s'][1]),
                math.log1p(ev['edge_clearance_proxy_s_equal_cpu_share']),
                float(s['mean_rate_bytes_per_s'])/1e6)
    signatures={s['sample_id']:signature(s) for s in eligible}
    def normalized_distance(a,b):
        return sum(((x-y)/scale)**2 for x,y,scale in zip(a,b,(2.,1.,0.25,1.5)))
    while len(selected)<count:
        g=min(groups,key=lambda x:(counts[x],x))
        candidates=[s for s in eligible if s['sample_id'] not in used and float(s['arrival_probability'])==g]
        if not candidates:
            counts[g]=count+1
            continue
        same_group=[s for s in selected if float(s['arrival_probability'])==g]
        # Prefer data from distinct seeds where diversity scores are comparable.
        seed_counts={k:sum(z.get('trajectory_seed')==k for z in same_group)
                     for k in {s.get('trajectory_seed') for s in eligible}}
        if not same_group:
            # start near lowest-queue state of that group
            s=min(candidates,key=lambda x:(signatures[x['sample_id']][0],x['sample_id']))
        else:
            s=max(candidates,key=lambda x:(min(normalized_distance(signatures[x['sample_id']],signatures[y['sample_id']])
                                         for y in same_group) - 0.1*seed_counts.get(x.get('trajectory_seed'),0),
                                           x['sample_id']))
        selected.append(s);used.add(s['sample_id']);counts[g]+=1
    # Keep anchors first, then other samples; preserve deterministic order.
    return selected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--states',default='datasets/semantic_states.jsonl')
    p.add_argument('--count',type=int,default=18)
    p.add_argument('--out',default='datasets/physics_probe_states_v22.jsonl')
    args=p.parse_args()
    rows=select_probes(read_jsonl(args.states),args.count)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    print(f'Selected {len(rows)} TRAIN-only states; no API calls')
    for r in rows:
        p=physical_evidence(r)
        print(r['sample_id'],f'arrival={r["arrival_probability"]}',
              f'uplink_proxy_s={p["uplink_clearance_proxy_s_ratio_of_means"]}',
              f'trend_reference={p["recent_pending_workload_trend_10pct_reference"]}')
    print('Saved:',out)

if __name__=='__main__':main()
