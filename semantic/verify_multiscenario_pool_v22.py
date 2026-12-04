"""Independent, completely offline integrity check for multiscenario MEC states."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from semantic.features_v22 import model_input
from semantic.build_multiscenario_pool_v22 import (
    DEFAULT_QUOTAS, SCENARIOS, validate_selected, proxy_stratum,
    SCHEMA, SPLITS,
)
from semantic.physics_qc_v22 import physical_evidence


def load_rows(path):
    with open(path,encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def verify_dataset(candidate_path, report_path, full_pool_path=None):
    pool=load_rows(candidate_path)
    report=json.loads(Path(report_path).read_text(encoding='utf8'))
    expected=dict(DEFAULT_QUOTAS)
    if len(pool)!=200 or report['total_selected']!=200:
        raise AssertionError('not exactly 200 states')
    if report['sampling_schema']!=SCHEMA:
        raise AssertionError('incorrect schema version')
    if Counter(r['dataset_split'] for r in pool)!=expected:
        raise AssertionError('split allocation mismatch')
    validate_selected(pool,expected,min_gap_slots=20)
    if not {r['scenario_id'] for r in pool} == {s.name for s in SCENARIOS}:
        raise AssertionError('some scenario types are missing')
    if report['warnings']:
        raise AssertionError('unresolved coverage warnings: '+str(report['warnings']))
    if hashlib.sha256(Path(candidate_path).read_bytes()).hexdigest()!=report['file_sha256']['candidate_states_200']:
        raise AssertionError('candidate SHA256 mismatch')
    sc,trend,stage=Counter(),Counter(),Counter()
    for r in pool:
        if r.get('sampling_schema')!=SCHEMA:
            raise AssertionError('schema mismatch in row')
        forbidden=('label','source','teacher_model_reported','response_text','usage')
        if any(k in r for k in forbidden):
            raise AssertionError('API/semantic teacher field found in unlabeled states')
        vec=model_input(r)
        if vec.shape!=(99,) or np.min(vec)<0 or np.max(vec)>1:
            raise AssertionError('99D normalized student input invalid')
        if len(r['observation_72d'])!=72:
            raise AssertionError('invalid 72D observation')
        if any(int(h['step'])>=r['time_slot'] for h in r['recent_state_history']):
            raise AssertionError('noncausal history')
        if proxy_stratum(r)!=r['sampling_proxy_stratum']:
            raise AssertionError('physics proxy changed')
        if physical_evidence(r)['recent_pending_workload_trend_10pct_reference']!=r['sampling_trend_reference']:
            raise AssertionError('trend reference changed')
        sc[r['scenario_id']]+=1;trend[r['sampling_trend_reference']]+=1;stage[r['load_stage']]+=1
    if dict(sorted(sc.items()))!=report['selected_by_scenario']:
        raise AssertionError('scenario coverage report mismatch')
    if dict(sorted(trend.items()))!=report['selected_by_trend_reference']:
        raise AssertionError('trend coverage report mismatch')
    if dict(sorted(stage.items()))!=report['selected_by_load_stage']:
        raise AssertionError('stage coverage report mismatch')
    if full_pool_path:
        full=load_rows(full_pool_path)
        if len(full)!=report['total_generated']:
            raise AssertionError('full pool count mismatch')
        if hashlib.sha256(Path(full_pool_path).read_bytes()).hexdigest()!=report['file_sha256']['all_states']:
            raise AssertionError('full pool SHA256 mismatch')
        lookup={r['sample_id']:r for r in full}
        if len(lookup)!=len(full):
            raise AssertionError('full pool has duplicate sample IDs')
        for r in pool:
            if lookup.get(r['sample_id'])!=r:
                raise AssertionError('selected state not an unmodified member of full pool')
    return {'pass':True,'checked_unlabeled_states':len(pool),
            'split_counts':dict(Counter(r['dataset_split'] for r in pool)),
            'scenario_counts':dict(sorted(sc.items())),
            'proxy_counts':dict(Counter(r['sampling_proxy_stratum'] for r in pool)),
            'trend_counts':dict(sorted(trend.items())),
            'api_calls':0,
            'limitation':'Proxy classes are not true labels; independent scenario generalization still needs a separately held-out profile.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dir',default='datasets/multiscenario_v22')
    args=ap.parse_args()
    root=Path(args.dir)
    candidate=root/'unlabeled_candidate_states_200_v22.jsonl'
    report=root/'candidate_coverage_v22.json'
    full=root/'unlabeled_all_states_v22.jsonl'
    result=verify_dataset(candidate,report,full if full.exists() else None)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print('VERIFICATION PASS: all checks local, no Qwen calls.')

if __name__=='__main__':main()
