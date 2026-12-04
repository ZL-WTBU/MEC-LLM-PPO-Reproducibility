import json
import math
import numpy as np
import pytest
from experiment_utils import summarize_episode, confidence_summary, write_json
from semantic.prompting import make_teacher_query, validate_label
from semantic.prepare_state_data import sample_states


def test_teacher_prompt_has_full_state_and_no_fabricated_response():
    sample = {
        'sample_id':'run42_step0000', 'time_slot':0,
        'arrival_probability':.1, 'observation_72d':[0.2]*72,
        'raw_queue_means':{}, 'mean_channel_gain':0.001,
        'mean_rate_bytes_per_s':1e6, 'time_slot_duration_s':0.1,
    }
    p = make_teacher_query(sample)
    assert 'LLM' not in p['sample_id']
    assert len(json.loads(p['user_prompt'])['normalized_observation_72d']) == 72
    assert 'response' not in p


def test_rejects_invalid_prompt_dimensions_and_label_range():
    sample = {
        'sample_id':'a', 'time_slot':0, 'arrival_probability':0.1,
        'observation_72d':[0.] * 71, 'raw_queue_means':{},
        'mean_channel_gain':0.1, 'mean_rate_bytes_per_s':1.,
        'time_slot_duration_s':0.1,
    }
    with pytest.raises(ValueError):
        make_teacher_query(sample)
    label = {'congestion_score':.5, 'communication_pressure':.2,
             'computation_pressure':.4, 'load_trend':'unknown',
             'bottleneck_type':'mixed'}
    assert validate_label(label)==label
    with pytest.raises(ValueError):
        validate_label(dict(label, congestion_score=float('nan')))
    with pytest.raises(ValueError):
        validate_label(dict(label, bottleneck_type='madeup'))


def test_episode_statistics_completion_weighting():
    base = dict(completed_task_count=2, completed_task_delays_s=np.array([1.,3.]),
                task_arrival=np.array([1,1,1,0]), unfinished_task_count=1,
                average_energy=0.2, queue_length=2e9,
                edge_cpu_busy_fraction=.1, edge_cpu_reserved_fraction=1.,
                bandwidth_busy_fraction=.2, bandwidth_reserved_fraction=1.,
                offload_ratio=np.ones(4)*.5,
                reward_terms={'backlog':.2, 'estimated_delay':1.0})
    r = summarize_episode([base], [-1.2], 1)
    assert r['completed_tasks']==2 and r['unfinished_tasks']==1
    assert r['mean_completed_delay_s']==2.0
    assert r['completion_fraction']==pytest.approx(2/3)
    with pytest.raises(AssertionError):
        summarize_episode([dict(base, unfinished_task_count=2)], [-1.2],1)


def test_multiple_seed_sd_not_invented_for_single_test():
    assert confidence_summary([{'score':2.}], 'score')['sd'] is None
    assert confidence_summary([{'score':2.},{'score':4.}], 'score')['sd']==pytest.approx(2**.5)


def test_local_semantic_sampler_reproducible_and_split_by_trajectory():
    a=sample_states([42,43,44,45,46],stride=5,steps=11)
    b=sample_states([42,43,44,45,46],stride=5,steps=11)
    assert a==b
    assert len(a)==15
    assert len({x['sample_id'] for x in a})==15
    assert {x['dataset_split'] for x in a}=={'train','validation','test'}
    assert all(len(x['observation_72d'])==72 for x in a)
    split_by_seed={s:{x['dataset_split'] for x in a if x['trajectory_seed']==s}
                   for s in [42,43,44,45,46]}
    assert all(len(v)==1 for v in split_by_seed.values())
