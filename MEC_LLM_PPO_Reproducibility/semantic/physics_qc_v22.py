"""Conservative, non-destructive QC for real API semantic labels.

All service-time figures are proxies from MEAN queue / MEAN rate and reference
capacities, not measured task sojourn times or a ground-truth bottleneck label.
No API calls, and no automatic replacement of LLM labels.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
from pathlib import Path

REFERENCE_LOCAL_CPU_MIN=0.5e9
REFERENCE_LOCAL_CPU_MAX=1.5e9
REFERENCE_EDGE_TOTAL_CPU=20e9
REFERENCE_USERS=10
TREND_MIN_REL=0.10


def safe_nonnegative(x, name):
    x=float(x)
    if not math.isfinite(x) or x<0:
        raise ValueError(f'invalid nonnegative {name}: {x}')
    return x


def ratio_or_none(numerator, denominator):
    return (numerator/denominator) if denominator>0 else (0.0 if numerator==0 else None)


def physical_evidence(state):
    """Generate context at the current time, using only current and past states."""
    q=state['raw_queue_means']
    local=safe_nonnegative(q['local_cycles'],'local_cycles')
    uplink_b=safe_nonnegative(q['uplink_bytes'],'uplink_bytes')
    uplink_work=safe_nonnegative(q['uplink_workload_cycles'],'uplink_workload_cycles')
    edge=safe_nonnegative(q['edge_cycles'],'edge_cycles')
    rate=safe_nonnegative(state['mean_rate_bytes_per_s'],'mean_rate_bytes_per_s')
    n=int(state.get('user_count',REFERENCE_USERS))
    if n<1:
        raise ValueError('user_count must be >=1')
    current_pending=local+uplink_work+edge
    hist=state.get('recent_state_history') or []
    history_delta=None
    if len(hist)>=3:
        oldest=safe_nonnegative(hist[0]['mean_pending_cycles'],'oldest.mean_pending_cycles')
        # Relatively tiny backlogs cannot yield meaningful percentage trend.
        if oldest>=1e7:
            history_delta=(current_pending-oldest)/oldest
    trend_ref='unknown'
    if history_delta is not None:
        trend_ref=('increasing' if history_delta>=TREND_MIN_REL else
                   'decreasing' if history_delta<=-TREND_MIN_REL else 'stable')
    return {
        'mean_local_queue_Gcycles_per_user':round(local/1e9,6),
        'mean_uplink_pending_workload_Gcycles_per_user':round(uplink_work/1e9,6),
        'mean_edge_queue_Gcycles_per_user':round(edge/1e9,6),
        'mean_total_pending_Gcycles_per_user':round(current_pending/1e9,6),
        'mean_uplink_queue_MB_per_user':round(uplink_b/1e6,6),
        'mean_uplink_rate_MB_per_s_per_user':round(rate/1e6,6),
        'uplink_clearance_proxy_s_ratio_of_means':_rounded(ratio_or_none(uplink_b,rate)),
        'local_clearance_reference_range_s':[round(local/REFERENCE_LOCAL_CPU_MAX,6),round(local/REFERENCE_LOCAL_CPU_MIN,6)],
        'edge_clearance_proxy_s_equal_cpu_share':round(edge/(REFERENCE_EDGE_TOTAL_CPU/n),6),
        'recent_pending_workload_relative_change':_rounded(history_delta),
        'recent_pending_workload_trend_10pct_reference':trend_ref,
    }


def _rounded(x):
    return None if x is None else round(float(x),6)


def audit_one(state, label):
    from semantic.prompting import validate_label
    validate_label(label)
    p=physical_evidence(state)
    warnings=[]
    def flag(code, severity, detail):
        warnings.append({'code':code,'severity':severity,'message':detail})
    up=p['uplink_clearance_proxy_s_ratio_of_means']
    local_lo,local_hi=p['local_clearance_reference_range_s']
    edge=p['edge_clearance_proxy_s_equal_cpu_share']
    b=label['bottleneck_type']
    if up is None:
        flag('unknown_uplink_rate','review','uplink queue exists but current mean transmission rate is zero; proxy undefined')
    elif up>1.0 and up>3.0*max(local_hi,1e-6) and b=='local_computation':
        flag('local_vs_uplink_contradiction','high',
             'uplink clearance proxy >3x even the slowest local CPU reference; local-only bottleneck needs explanation')
    elif up>1.0 and up>3.0*max(edge,1e-6) and b=='edge_computation':
        flag('edge_vs_uplink_contradiction','high',
             'uplink clearance proxy >3x equal-share edge CPU reference; edge-only bottleneck needs explanation')
    if up is not None and up>5.0 and label['communication_pressure']<=0.15:
        flag('low_communication_pressure_with_backlog','review',
             'uplink clearance proxy exceeds 5 seconds but communication pressure was <=0.15')
    if max(local_lo,edge)>1.0 and label['computation_pressure']<=0.10:
        flag('low_compute_pressure_with_backlog','review',
             'reference compute backlog exceeds 1 second but computation pressure was <=0.10')
    if up is not None and max(up,local_lo,edge)>5.0 and b=='none':
        flag('none_with_substantial_backlog','high','a clearance proxy exceeds 5 seconds but bottleneck is none')
    expected=p['recent_pending_workload_trend_10pct_reference']
    delta=p['recent_pending_workload_relative_change']
    if expected in ('increasing','decreasing') and label['load_trend']=='stable' and abs(delta)>=0.15:
        flag('trend_stable_with_large_pending_change','review',
             'current pending workload changed >=15% from oldest of at least 3 past states')
    if expected in ('increasing','decreasing') and label['load_trend'] not in (expected,'stable','unknown'):
        flag('trend_opposite_recent_pending_change','review',
             'LLM trend direction conflicts with recent total pending-workload change')
    return {'sample_id':state['sample_id'],'label':label,'physical_evidence':p,
            'warnings':warnings,'status':('review_required' if warnings else 'no_automatic_warning')}


def read_jsonl(path):
    with open(path,encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def audit_files(states_path,labels_path):
    states=read_jsonl(states_path)
    labels=read_jsonl(labels_path)
    index={}
    for s in states:
        if s['sample_id'] in index:
            raise ValueError('duplicate state sample_id '+s['sample_id'])
        index[s['sample_id']]=s
    rows=[]
    for rec in labels:
        sid=rec['sample_id']
        if sid not in index:
            raise ValueError('label without matching state: '+sid)
        # Validate real-label provenance; audit does not read or modify a teacher label.
        if rec.get('source')!='api_response':
            raise ValueError('this audit expects authentic API responses; source != api_response')
        rows.append(audit_one(index[sid],rec['label']))
    counts=Counter(w['code'] for r in rows for w in r['warnings'])
    return {
        'interpretation':'heuristic physical consistency screen; NOT ground truth, performance proof, or automatic label correction',
        'states_path':str(states_path),'labels_path':str(labels_path),
        'counts':{'audited':len(rows),'with_warnings':sum(bool(r['warnings']) for r in rows),
                  'warnings_by_code':dict(counts)},'rows':rows,
    }


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--states',required=True)
    ap.add_argument('--labels',required=True)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    report=audit_files(args.states,args.labels)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print('Audited real LLM labels:',report['counts']['audited'])
    print('Samples requiring human review:',report['counts']['with_warnings'])
    print('Warning types:',report['counts']['warnings_by_code'])
    for row in report['rows']:
        print(row['sample_id'],row['status'],','.join(w['code'] for w in row['warnings']) or '-')
    print('Saved diagnostic report:',out)

if __name__=='__main__':
    main()
