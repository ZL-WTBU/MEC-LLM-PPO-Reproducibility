"""All tests are offline: no paid API calls or fabricated teacher labels."""
import json
from copy import deepcopy
import pytest
from semantic.physics_qc_v22 import physical_evidence,audit_one,audit_files
from semantic.teacher_prompt_v22 import make_teacher_query_v22,prompt_hash,PROMPT_VERSION
from semantic.select_physics_probe_v22 import select_probes


def state(step=250,arr=0.5,local=1.689e9,up=16.94e6,up_work=6.725e9,edge=0.179e9,rate=1.115e6):
    return {'sample_id':f'run42_step{step:04d}','trajectory_seed':42,'dataset_split':'train',
            'time_slot':step,'time_slot_duration_s':0.1,'arrival_probability':arr,
            'observation_72d':[0.2]*72,
            'raw_queue_means':{'local_cycles':local,'uplink_bytes':up,'uplink_workload_cycles':up_work,'edge_cycles':edge},
            'mean_channel_gain':1e-7,'mean_rate_bytes_per_s':rate,
            'recent_state_history':[{'step':step-i,'arrival_probability':arr,'mean_pending_cycles':5e9,'mean_rate_bytes_per_s':rate} for i in range(5,0,-1)]}


def label(b='communication',trend='increasing',comm=0.8,comp=0.4):
    return {'congestion_score':0.8,'communication_pressure':comm,'computation_pressure':comp,
            'load_trend':trend,'bottleneck_type':b}


def test_physical_units_and_trend():
    p=physical_evidence(state())
    assert p['uplink_clearance_proxy_s_ratio_of_means']==pytest.approx(16.94/1.115,rel=1e-5)
    assert p['local_clearance_reference_range_s']==pytest.approx([1.689/1.5,1.689/.5])
    assert p['edge_clearance_proxy_s_equal_cpu_share']==pytest.approx(.179/2)
    assert p['mean_total_pending_Gcycles_per_user']==pytest.approx(8.593)
    assert p['recent_pending_workload_trend_10pct_reference']=='increasing'


def test_low_arrival_not_zero_pressure_and_no_history():
    s=state(arr=0.1)
    p=physical_evidence(s)
    assert p['uplink_clearance_proxy_s_ratio_of_means']>15
    s['recent_state_history']=[]
    assert physical_evidence(s)['recent_pending_workload_trend_10pct_reference']=='unknown'


def test_zero_rates_without_invalid_float():
    s=state(rate=0)
    assert physical_evidence(s)['uplink_clearance_proxy_s_ratio_of_means'] is None
    s['raw_queue_means']['uplink_bytes']=0
    assert physical_evidence(s)['uplink_clearance_proxy_s_ratio_of_means']==0


def test_prompt_is_new_version_and_hash_changes():
    q=make_teacher_query_v22(state())
    j=json.loads(q['user_prompt'])
    assert 'physics' in PROMPT_VERSION
    assert j['physical_evidence_estimates_not_oracle_labels']['uplink_clearance_proxy_s_ratio_of_means']>15
    assert 'LOCAL' in q['system_prompt']
    assert len(prompt_hash(q,'qwen3.8-max'))==64
    assert 'future states' in q['user_prompt']


def test_high_load_local_bottleneck_requires_review():
    result=audit_one(state(),label(b='local_computation'))
    assert 'local_vs_uplink_contradiction' in {w['code'] for w in result['warnings']}
    assert result['status']=='review_required'


def test_audit_flags_stable_trend_vs_backlog():
    s=state(local=.12e9,up=.999e6,up_work=.413e9,edge=.026e9,rate=.932e6)
    # Oldest history is .45Gcycles; current .559Gcycles, >20% increase
    for h in s['recent_state_history']:
        h['mean_pending_cycles']=.45e9
    result=audit_one(s,label(trend='stable'))
    assert 'trend_stable_with_large_pending_change' in {w['code'] for w in result['warnings']}


def test_audit_conservative_not_auto_relabel():
    l=label(b='local_computation')
    old=deepcopy(l)
    audit_one(state(),l)
    assert l==old
    assert audit_one(state(),label())['status']=='no_automatic_warning'


def test_select_no_data_leakage_and_anchors():
    states=[]
    for seed in (42,43,44,45):
        for p in (0.1,0.2,0.5):
            for t in range(12):
                step=int(p*1000)+t*10
                s=state(step=step,arr=p,up=(t+1)*1e6,rate=1e6+seed*1e3)
                s['trajectory_seed']=seed
                s['sample_id']=f'synthetic_run{seed}_load{p}_step{step:04d}'
                s['dataset_split']='test' if seed==45 else 'train'
                states.append(s)
    # include the legacy anchor sample_id as a real train row
    for st in (50,150,250):
        states.append(dict(state(step=st),sample_id=f'run42_step{st:04d}',arrival_probability={50:.1,150:.2,250:.5}[st]))
    chosen=select_probes(states,count=18)
    assert len(chosen)==18
    assert len({s['sample_id'] for s in chosen})==18
    assert all(s['dataset_split']=='train' for s in chosen)
    assert {s['sample_id'] for s in chosen}>={'run42_step0050','run42_step0150','run42_step0250'}
    assert chosen==select_probes(states,count=18)
    assert set(s['arrival_probability'] for s in chosen)=={0.1,0.2,0.5}


def test_reject_non_api_claims(tmp_path):
    s=state();a=tmp_path/'states.jsonl';b=tmp_path/'labels.jsonl'
    a.write_text(json.dumps(s)+'\n',encoding='utf8')
    b.write_text(json.dumps({'sample_id':s['sample_id'],'source':'hand_rule','label':label()})+'\n',encoding='utf8')
    with pytest.raises(ValueError,match='authentic API'):
        audit_files(a,b)
