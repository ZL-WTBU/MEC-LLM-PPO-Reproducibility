import json
import numpy as np
from semantic.peak_scenarios_v254 import (SCENARIOS,TRAIN_SCENARIOS,PeakMECEnvironment,
                                         phase_value,fixed_action,TASK_RANGES)
from semantic.peak_benchmark_v254 import run_one
from semantic.build_peak_teacher_pool_v254 import build
from semantic.features_v22 import sample_from_raw,model_input


def test_scenario_holdout_is_separate():
    assert 'unseen_joint_stress' not in TRAIN_SCENARIOS
    assert all(s in SCENARIOS for s in TRAIN_SCENARIOS)


def test_phase_schedule_has_peak_and_recovery():
    s=SCENARIOS['flash_crowd_recovery']['schedule']
    assert phase_value(s,120)>.9
    assert phase_value(s,320)<.2


def test_synthetic_task_ranges_consistent():
    assert TASK_RANGES['video'][0][0]>TASK_RANGES['inference'][0][1]
    assert TASK_RANGES['inference'][1][0]>TASK_RANGES['video'][1][1]*.8


def test_seed_exogenous_task_stream_identical_across_actions():
    envs=[PeakMECEnvironment('bottleneck_switch') for _ in (0,1)]
    for env in envs:env.reset(seed=633)
    for _ in range(35):
        _,_,a=envs[0].step(fixed_action('all_local',None))
        _,_,b=envs[1].step(fixed_action('half_offload',None))
        for key in ('task_arrival','task_data','task_cycles'):
            assert np.array_equal(a[key],b[key]),key


def test_observation_99d_and_causal_state():
    env=PeakMECEnvironment('rush_double_peak');env.reset(seed=73)
    raw=env._get_state(env.get_arrival_rate())
    inp=model_input(sample_from_raw(raw,env.config,[]))
    assert len(inp)==99 and np.all((inp>=0)&(inp<=1))


def test_no_spurious_qwen_labels_in_candidate_pool(tmp_path):
    r=build(tmp_path,per_scene_train=1,per_scene_val=1,per_scene_test=1,
            steps=20,stride=10)
    assert r['counts']['train']==len(TRAIN_SCENARIOS)
    assert r['counts']['validation']==len(TRAIN_SCENARIOS)
    assert r['counts']['test']==len(SCENARIOS)
    lines=(tmp_path/'peak_states_v254.jsonl').read_text().splitlines()
    rows=[json.loads(s) for s in lines]
    assert all('label' not in s and 'source' not in s for s in rows)
    assert not set(x['trajectory_seed'] for x in rows if x['dataset_split']=='train') & set(x['trajectory_seed'] for x in rows if x['dataset_split']=='test')


def test_real_physical_job_conservation():
    for scene in ('reference','uplink_video_surge','compute_inference_surge'):
        x=run_one(scene,81,'half_offload',steps=40)
        assert x['completed_task_count']+x['unfinished_task_count']==x['arrived_task_count']
        assert 0<=x['completion_rate']<=1


def test_unseen_has_no_training_metadata():
    assert SCENARIOS['unseen_joint_stress']['holdout'] is True
    assert all(not SCENARIOS[s].get('holdout') for s in TRAIN_SCENARIOS)
