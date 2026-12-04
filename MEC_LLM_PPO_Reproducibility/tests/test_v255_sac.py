import tempfile
from pathlib import Path

import pytest

from semantic.peak_sac_v255 import merge_report, model_path, write_csv


def fake(mode, seed, scene='reference', es=1301, rew=-100, done=10):
    return dict(mode=mode, train_seed=seed, scenario=scene, eval_seed=es,
                total_reward=rew, completion_rate=done/20,
                completed_task_count=done, mean_completed_delay_s=3.0,
                mean_queue_gcycles_per_user=1.1,
                mean_energy_joules_per_user_slot=0.01,
                p95_completed_delay_s=4.0,
                peak_queue_gcycles_per_user=1.2, mean_offload=.1)


def test_path():
    assert model_path('/foo', 42) == Path('/foo/models/sac_numeric99/seed42')


def test_matched_comparison():
    ppo = [fake('student_v23', 41, rew=-90), fake('numeric99', 41, rew=-100)]
    sac = [fake('sac_numeric99', 41, rew=-120)]
    means, pairs = merge_report(ppo, sac)
    assert len(means) == 3
    assert len(pairs) == 2
    assert pairs[0]['reward_gain'] in (10.0, 30.0)


def test_incomplete_not_silently_dropped():
    ppo = [fake('student_v23', 41, rew=-90),fake('student_v23', 42, rew=-110),
           fake('numeric99', 41, rew=-100)]
    sac = [fake('sac_numeric99', 41, rew=-120)]
    with pytest.raises(ValueError, match='Incomplete'):
        merge_report(ppo, sac)


def test_duplicate_rejected():
    ppo = [fake('student_v23', 41),fake('student_v23', 41),fake('numeric99', 41)]
    with pytest.raises(ValueError, match='Duplicate'):
        merge_report(ppo, [fake('sac_numeric99', 41)])


def test_write_csv():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'test.csv'
        write_csv(path, [{'x': 4}, {'x': 5}])
        assert 'x' in path.read_text(encoding='utf-8-sig')
