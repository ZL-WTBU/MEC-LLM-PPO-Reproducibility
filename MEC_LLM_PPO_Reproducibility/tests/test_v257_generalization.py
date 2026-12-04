"""No trained weights / SB3 required for the physical OOD regression tests."""
from types import SimpleNamespace
import json
import numpy as np
import pytest

from semantic.peak_scenarios_v254 import PeakMECEnvironment, TRAIN_SCENARIOS
from semantic.ood_generalization_v257 import (CONDITIONS, METHODS, METRICS,
    ConditionMECEnvironment, report, read_jsonl)


def test_reference_environment_exactly_matches_existing_physics():
    original = PeakMECEnvironment('reference')
    adapted = ConditionMECEnvironment('reference_control')
    raw1 = original.reset(seed=1601)
    raw2 = adapted.reset(seed=1601)
    assert np.allclose(raw1['positions'], raw2['positions'])
    actions = np.r_[np.linspace(0.05, 0.95, 10), 0.85, 0.9]
    for _ in range(30):
        s1, r1, info1 = original.step(actions)
        s2, r2, info2 = adapted.step(actions)
        assert r1 == pytest.approx(r2, abs=1e-10)
        assert np.array_equal(info1['task_arrival'], info2['task_arrival'])
        assert np.allclose(info1['rate'], info2['rate'])
        assert np.allclose(info1['local_queue'], info2['local_queue'])
        assert np.allclose(info1['edge_compute_queue'], info2['edge_compute_queue'])
        assert info1['completed_task_count'] == info2['completed_task_count']


def test_heldout_not_in_training_schedule():
    assert 'unseen_joint_stress' not in TRAIN_SCENARIOS
    assert CONDITIONS['unseen_joint_stress']['base_scene'] == 'unseen_joint_stress'


def test_channel_and_mobility_change_only_expected_settings():
    base = ConditionMECEnvironment('reference_control')
    noisy = ConditionMECEnvironment('channel_noise_x4')
    moving = ConditionMECEnvironment('high_mobility')
    assert noisy.config.NOISE_DENSITY == pytest.approx(4 * base.config.NOISE_DENSITY)
    assert noisy.config.MAX_SPEED == base.config.MAX_SPEED
    assert moving.config.MIN_SPEED == 8.0
    assert moving.config.MAX_SPEED == 15.0
    assert moving.config.NOISE_DENSITY == base.config.NOISE_DENSITY
    moving.reset(seed=1601)
    assert np.all(moving.mobility.speeds >= 8.0)
    assert np.all(moving.mobility.speeds <= 15.0)


@pytest.mark.parametrize('active', [6, 8])
def test_active_user_masks_preserve_fixed_shapes_and_task_conservation(active):
    env = ConditionMECEnvironment(f'active_users_{active}')
    raw = env.reset(seed=1601)
    assert env.num_users == 10
    assert raw['positions'].shape == (10, 2)
    assert env.task_generator.mask.sum() == active
    for _ in range(30):
        _, _, info = env.step(np.r_[np.zeros(10), 1, 1])
        assert (info['task_arrival'][~env.task_generator.mask] == 0).all()
    assert info['unfinished_task_count'] >= 0


def test_jsonl_duplicate_guard(tmp_path):
    f = tmp_path / 'records.jsonl'
    row = {'condition': 'reference_control', 'mode': 'numeric99', 'train_seed': 42, 'eval_seed': 1601}
    f.write_text(json.dumps(row) + '\n' + json.dumps(row) + '\n', encoding='utf8')
    with pytest.raises(ValueError, match='Duplicate'):
        read_jsonl(f)


def test_reporting_complete_design(tmp_path):
    conditions = ['reference_control', 'unseen_joint_stress']
    seeds = [42, 43]
    eval_seeds = [1601, 1602]
    rows = []
    for cond in conditions:
        for method in METHODS:
            for seed in seeds:
                for ev in eval_seeds:
                    row = {'condition': cond, 'mode': method,
                           'train_seed': seed, 'eval_seed': ev}
                    for name in METRICS:
                        row[name] = 0.5
                    rows.append(row)
    with (tmp_path/'records.jsonl').open('w', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')
    args = SimpleNamespace(out=str(tmp_path), conditions=conditions,
                           train_seeds=seeds, eval_seeds=eval_seeds)
    report(args)
    coverage = json.loads((tmp_path/'coverage.json').read_text(encoding='utf8'))
    assert coverage['n_records'] == 40
    assert len((tmp_path/'condition_method_summary.csv').read_text(encoding='utf-8-sig').splitlines()) == 11
