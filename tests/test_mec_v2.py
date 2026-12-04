"""Physics and reproducibility checks; no RL training and no LLM usage."""
from types import SimpleNamespace
import importlib.util
import math
import numpy as np
import pytest
import config
from environment.channel import ChannelModel
from environment.mec_env import MECEnvironment
from environment.observation import to_observation


def setup_env(seed=99, **overrides):
    values = {key: getattr(config, key) for key in dir(config) if key.isupper()}
    values.update(overrides)
    cfg = SimpleNamespace(**values)
    env = MECEnvironment(cfg)
    env.reset(seed=seed)
    return env


def fixed(env, ratio=0.5, bw=1., cpu=1.):
    return np.r_[np.full(env.num_users, ratio), bw, cpu]


def test_observation_and_action_dimensions():
    env = setup_env()
    obs = to_observation(env._get_state(0.), env.config)
    assert obs.shape == (72,) and np.all(obs >= 0.) and np.all(obs <= 1.)
    _, r, info = env.step(fixed(env))
    assert math.isfinite(r)
    assert info['rate_unit'] == 'bytes/s'


def test_shannon_bits_to_bytes_and_bandwidth_monotonicity():
    gain = np.asarray([1e-5])
    r = ChannelModel.rate_from_gain(gain, [1e6], [0.1], 1e-17)[0]
    snr = 0.1e-5 / (1e-17*1e6)
    assert r == pytest.approx(1e6*np.log2(1+snr)/8)
    assert ChannelModel.rate_from_gain(gain, [2e6], [0.1], 1e-17)[0] > r
    assert ChannelModel.rate_from_gain(gain, [0], [0.1], 1e-17)[0] == 0


def test_bandwidth_action_changes_rate_and_transmitted_bytes():
    low = setup_env(123, ARRIVAL_LOW=1.0)
    high = setup_env(123, ARRIVAL_LOW=1.0)
    _, _, a = low.step(fixed(low, ratio=1., bw=0., cpu=1.))
    _, _, b = high.step(fixed(high, ratio=1., bw=1., cpu=1.))
    np.testing.assert_allclose(a['channel_gain'], b['channel_gain'])
    assert np.sum(b['bandwidth']) > np.sum(a['bandwidth'])
    assert np.all(b['rate'] > a['rate'])
    assert np.sum(b['transmitted_data']) >= np.sum(a['transmitted_data'])


def test_no_jobs_means_zero_busy_fraction_even_if_fully_reserved():
    env = setup_env(ARRIVAL_LOW=0., ARRIVAL_NORMAL=0., ARRIVAL_HIGH=0.)
    _, _, info = env.step(fixed(env, ratio=1., bw=1., cpu=1.))
    assert info['resource_utilization'] == pytest.approx(0)
    assert info['edge_cpu_reserved_fraction'] == pytest.approx(1)
    assert info['bandwidth_reserved_fraction'] == pytest.approx(1)
    assert info['bandwidth_busy_fraction'] == 0
    assert info['average_delay'] == 0 and info['completed_task_count'] == 0
    assert info['average_energy'] == 0


def test_historical_transmission_workload_reaches_edge_without_new_arrivals():
    env = setup_env(ARRIVAL_LOW=1.0, ARRIVAL_NORMAL=0., ARRIVAL_HIGH=0.)
    env.get_arrival_rate = lambda: 1. if env.current_step == 0 else 0.
    _, _, first = env.step(fixed(env, ratio=1., bw=0., cpu=0.))
    assert np.sum(first['transmission_queue_cycles']) > 0.
    _, _, second = env.step(fixed(env, ratio=1., bw=1., cpu=0.))
    assert np.sum(second['task_cycles']) == 0.
    assert np.sum(second['edge_cycles_transferred']) > 0.
    assert np.sum(second['transmitted_data']) > 0.
    assert np.sum(second['edge_compute_queue']) >= 0


def test_pipeline_and_completed_latency_in_seconds():
    env = setup_env(NUM_USERS=1, LOCAL_CPU_MIN=10e9, LOCAL_CPU_MAX=10e9,
                    MIN_TASK_CYCLES=0.2e9, MAX_TASK_CYCLES=0.2e9,
                    MIN_TASK_DATA=0.5e6, MAX_TASK_DATA=0.5e6)
    env.get_arrival_rate = lambda: 1. if env.current_step == 0 else 0.
    env.channel.calculate_channel_gain = lambda positions: np.ones(env.num_users)
    _, _, a = env.step([1., 1., 1.])
    assert a['completed_task_count'] == 0 # cannot compute before uplink completes
    _, _, b = env.step([1., 1., 1.])
    assert b['completed_task_count'] == 1
    assert b['average_delay_s'] == pytest.approx(2*env.time_slot)
    assert b['average_delay_ms'] == pytest.approx(200.)
    assert b['estimated_task_delay_s'].shape == (1,)


def test_local_only_completes_same_slot_if_sufficient_cpu():
    env = setup_env(NUM_USERS=1, LOCAL_CPU_MIN=10e9, LOCAL_CPU_MAX=10e9,
                    MIN_TASK_CYCLES=0.2e9, MAX_TASK_CYCLES=0.2e9, ARRIVAL_LOW=1.)
    _, _, info = env.step([0., 1., 1.])
    assert info['completed_task_count'] == 1
    assert info['average_delay_s'] == pytest.approx(env.time_slot)
    assert info['transmitted_data'][0] == 0


def test_partial_offload_waits_for_both_branches():
    env = setup_env(NUM_USERS=1, LOCAL_CPU_MIN=10e9, LOCAL_CPU_MAX=10e9,
                    MIN_TASK_CYCLES=0.2e9, MAX_TASK_CYCLES=0.2e9,
                    MIN_TASK_DATA=0.5e6, MAX_TASK_DATA=0.5e6)
    env.get_arrival_rate = lambda: 1. if env.current_step == 0 else 0.
    env.channel.calculate_channel_gain = lambda positions: np.ones(env.num_users)
    _, _, a = env.step([0.5, 1., 1.])
    assert a['completed_task_count'] == 0
    _, _, b = env.step([0.5, 1., 1.])
    assert b['completed_task_count'] == 1
    assert b['average_delay_s'] == pytest.approx(2*env.time_slot)


def test_conservation_over_random_actions_and_variable_load():
    env = setup_env(seed=184)
    rg = np.random.default_rng(333)
    for _ in range(180):
        state, rew, info = env.step(rg.uniform(0, 1, env.num_users + 2))
        for name, residual in info['conservation'].items():
            assert float(np.max(np.abs(residual))) < 1e-3, (name, residual)
        assert np.isfinite(rew)
        assert min(info['local_queue']) >= -1e-8
        assert min(info['transmission_queue_data']) >= -1e-8
        assert min(info['transmission_queue_cycles']) >= -1e-8
        assert min(info['edge_compute_queue']) >= -1e-8
        assert np.sum(info['bandwidth']) <= env.config.TOTAL_BANDWIDTH*(1+1e-10)
        assert np.sum(info['edge_cpu']) <= env.config.EDGE_CPU_CAPACITY*(1+1e-10)
        assert info['resource_utilization'] <= 1.000001
        assert info['bandwidth_busy_fraction'] <= 1.000001


def test_energy_used_is_actual_service_not_offered_workload():
    env = setup_env(ARRIVAL_LOW=1.)
    _, _, info = env.step(fixed(env, ratio=1., bw=0., cpu=1.))
    expected_tx = info['power'] * np.divide(
        info['transmitted_data'], info['rate'], out=np.zeros(env.num_users), where=info['rate']>0,
    )
    np.testing.assert_allclose(info['transmission_energy'], expected_tx)
    assert np.all(info['transmission_energy'] <= info['power']*env.time_slot+1e-9)
    assert np.all(info['total_energy'] >= 0)


def test_reward_is_negative_sum_of_explicit_terms():
    env = setup_env(ARRIVAL_LOW=1.)
    _, reward, info = env.step(fixed(env))
    assert reward == pytest.approx(-sum(info['reward_terms'].values()))
    assert set(info['reward_terms']) == {
        'estimated_delay', 'energy', 'backlog', 'positive_edge_growth',
        'bandwidth_reservation', 'cpu_reservation',
    }


def test_seed_reproduces_fading_traffic_and_metrics():
    a, b = setup_env(90), setup_env(90)
    rng = np.random.default_rng(18)
    for _ in range(12):
        action = rng.uniform(0, 1, 12)
        sa, ra, ia = a.step(action)
        sb, rb, ib = b.step(action)
        np.testing.assert_allclose(ia['channel_gain'], ib['channel_gain'])
        np.testing.assert_allclose(ia['task_cycles'], ib['task_cycles'])
        np.testing.assert_allclose(ia['rate'], ib['rate'])
        assert ra == rb
    np.testing.assert_allclose(to_observation(sa, a.config), to_observation(sb, b.config))


def test_invalid_action_and_slot_limit():
    env = setup_env(NUM_STEPS=1)
    with pytest.raises(ValueError): env.step([.5])
    env.step(fixed(env))
    with pytest.raises(RuntimeError): env.step(fixed(env))


def test_zero_channel_does_not_crash_or_create_nonfinite_reward():
    env = setup_env(ARRIVAL_LOW=1.)
    env.channel.calculate_channel_gain = lambda positions: np.zeros(env.num_users)
    _, rew, info = env.step(fixed(env, ratio=1.))
    assert np.all(info['rate'] == 0.)
    assert np.all(info['transmitted_data'] == 0.)
    assert math.isfinite(rew)
    assert np.all(info['transmission_energy'] == 0.)


@pytest.mark.skipif(importlib.util.find_spec('gymnasium') is None,
                    reason='gymnasium not installed in audit runtime')
def test_gymnasium_adapter_contract():
    from environment.gym_mec_env import MECGymEnv
    env = MECGymEnv()
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    obs, reward, terminated, truncated, info = env.step(np.ones(12, np.float32))
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert not terminated and not truncated
    assert info['completed_task_count'] >= 0
    env.close()


def test_edge_cpu_action_changes_processing_under_backlog():
    kw = dict(NUM_USERS=1, ARRIVAL_LOW=1., MIN_TASK_CYCLES=0.8e9,
              MAX_TASK_CYCLES=0.8e9, MIN_TASK_DATA=0.5e6,
              MAX_TASK_DATA=0.5e6)
    low, high = setup_env(991, **kw), setup_env(991, **kw)
    for env in (low, high):
        env.get_arrival_rate = lambda e=env: 1. if e.current_step == 0 else 0.
        env.channel.calculate_channel_gain = lambda positions: np.ones(1)
        env.step([1., 1., 1.]) # upload in first slot; edge starts next slot
    _, _, a = low.step([1., 1., 0.])
    _, _, b = high.step([1., 1., 1.])
    assert b['edge_processed'][0] > a['edge_processed'][0]
    assert b['edge_cpu_reserved_fraction'] > a['edge_cpu_reserved_fraction']


def test_no_task_reward_penalizes_unused_reserved_capacity():
    kw = dict(ARRIVAL_LOW=0., ARRIVAL_NORMAL=0., ARRIVAL_HIGH=0.)
    low, high = setup_env(88, **kw), setup_env(88, **kw)
    _, low_reward, low_info = low.step(fixed(low, bw=0., cpu=0.))
    _, high_reward, high_info = high.step(fixed(high, bw=1., cpu=1.))
    assert low_reward > high_reward
    assert low_info['average_energy'] == high_info['average_energy'] == 0


def test_load_stage_sequence_matches_config():
    env = setup_env()
    stages = {
        0: .1, 99: .1, 100: .2, 199: .2, 200: .5,
        299: .5, 300: .1, 399: .1, 400: .2, 499: .2,
    }
    for k, expectation in stages.items():
        env.current_step = k
        assert env.get_arrival_rate() == pytest.approx(expectation)
