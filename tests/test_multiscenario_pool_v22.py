"""Local-only sampling tests. Never call Qwen or any cloud API."""
from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

from semantic.build_multiscenario_pool_v22 import (
    SCENARIOS, DEFAULT_QUOTAS, DEFAULT_SEEDS, Scenario, scenario_config,
    collect_scenario_states, collect_all, proxy_stratum,
    select_pool, validate_selected, coverage_report, save_jsonl,
)
from semantic.features_v22 import model_input
from semantic.teacher_prompt_v22 import make_teacher_query_v22


def test_all_scenarios_keep_prompt_compatible_physical_capacities():
    assert len(SCENARIOS) == 8
    for scene in SCENARIOS:
        cfg = scenario_config(scene)
        assert cfg.NUM_USERS == 10
        assert cfg.TOTAL_BANDWIDTH == 20e6
        assert cfg.EDGE_CPU_CAPACITY == 20e9
        assert cfg.LOCAL_CPU_MIN == .5e9
        assert cfg.LOCAL_CPU_MAX == 1.5e9
        assert cfg.TIME_SLOT == .1


def test_reject_teacher_capacity_drift():
    with pytest.raises(ValueError, match='capacity mismatch'):
        scenario_config(Scenario('bad', 'bad', 'partial', {'EDGE_CPU_CAPACITY': 1e9}))
    with pytest.raises(ValueError, match='arrival > 0.5'):
        scenario_config(Scenario('bad', 'bad', 'partial', {'ARRIVAL_HIGH': 0.8}))


def test_short_trajectory_deterministic_and_prompt_compatible():
    scene=SCENARIOS[0]
    a=collect_scenario_states(scene,101,'train',steps=50,stride=10)
    b=collect_scenario_states(scene,101,'train',steps=50,stride=10)
    assert a==b and len(a)==5
    for row in a:
        assert 'label' not in row and 'source' not in row
        assert len(row['observation_72d'])==72
        assert model_input(row).shape==(99,)
        assert np.all((model_input(row)>=0)&(model_input(row)<=1))
        assert all(h['step']<row['time_slot'] for h in row['recent_state_history'])
        q=make_teacher_query_v22(row)
        assert q['sample_id']==row['sample_id']
        assert q['prompt_version'].endswith('physics')
        assert json.loads(q['user_prompt'])['user_count']==10


def test_simulated_local_edge_and_low_pressure_are_distinct():
    all_strata={}
    for scene in (SCENARIOS[2],SCENARIOS[3],SCENARIOS[5]):
        rows=collect_scenario_states(scene,101,'train',steps=340,stride=10)
        all_strata[scene.name]=Counter(r['sampling_proxy_stratum'] for r in rows)
    assert all_strata['local_compute_constrained']['local_proxy_dominant']>0
    assert all_strata['edge_compute_constrained']['edge_proxy_dominant']>0
    assert all_strata['light_resources']['nearly_empty']>0


def test_selection_seed_isolation_and_spacing():
    seeds={'train':(41,42),'validation':(71,),'test':(91,)}
    samples=collect_all(scenarios=(SCENARIOS[0],SCENARIOS[2],SCENARIOS[3]),
                        seeds_by_split=seeds,steps=120,stride=10)
    quotas={'train':12,'validation':6,'test':6}
    selected=select_pool(samples,quotas,min_gap_slots=10)
    assert len(selected)==24
    assert validate_selected(selected,quotas,min_gap_slots=10)
    assert Counter(x['dataset_split'] for x in selected)==quotas
    assert len({x['sample_id'] for x in selected})==24
    assert all('label' not in x for x in selected)
    assert selected==select_pool(samples,quotas,min_gap_slots=10)
    report=coverage_report(samples,selected,quotas,120,10)
    assert report['total_selected']==24
    assert report['selected_by_split']==quotas


def test_bad_leakage_or_duplicate_ids_rejected():
    samples=collect_scenario_states(SCENARIOS[0],101,'train',steps=40,stride=10)
    other=dict(samples[0],sample_id='different',dataset_split='test')
    with pytest.raises(ValueError,match='seed leakage'):
        select_pool(samples+[other],{'train':1,'validation':0,'test':1})
    with pytest.raises(ValueError,match='duplicate'):
        select_pool(samples+[samples[0]],{'train':1,'validation':0,'test':0})


def test_atomic_jsonl_sample_roundtrip(tmp_path):
    r=collect_scenario_states(SCENARIOS[1],121,'validation',steps=20,stride=10)
    p=tmp_path/'samples.jsonl'
    save_jsonl(p,r)
    assert [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]==r
