"""Pure-NumPy V2.4 safety/physics tests; no optional Gym/PPO install needed."""
import numpy as np
import pytest

from semantic.action_probe_v24 import action_for, run_probe, conservation_error
from semantic.ppo_diagnostics_v24 import summary_of_records


def test_fixed_controls_shape_and_physical_bounds():
    for p in ('all_local','all_edge','half_offload','low_bandwidth','low_edge_cpu','deterministic_random'):
        a=action_for(p,step=20,n=10,seed=901)
        assert a.shape==(12,)
        assert np.all(a>=0) and np.all(a<=1)
    assert np.all(action_for('all_local',1,10,901)[:10]==0)
    assert np.all(action_for('all_edge',1,10,901)[:10]==1)
    assert action_for('low_bandwidth',1,10,901)[-2]==0.
    assert action_for('low_edge_cpu',1,10,901)[-1]==0.


def test_paired_exogenous_and_conservation_under_control_interventions():
    report=run_probe(seeds=(901,902),steps=110)
    assert all(report['paired_exogenous_trajectories'].values())
    assert len(report['records'])==12
    for row in report['records']:
        assert row['completed_task_count']+row['unfinished_task_count_at_end']==row['total_task_arrivals']
        assert max(row['conservation_max_relative'].values())<1e-8


def test_reward_and_capacity_change_when_controls_change():
    report=run_probe(seeds=(901,902),steps=110)
    p=report['policy_means']
    assert abs(p['half_offload']['total_reward']-p['all_local']['total_reward'])>1e-3
    assert p['half_offload']['completed_task_count'] != p['low_bandwidth']['completed_task_count']
    rows={r['policy']:r for r in report['records'] if r['seed']==901}
    assert rows['low_bandwidth']['mean_bandwidth_reserved_fraction']<rows['half_offload']['mean_bandwidth_reserved_fraction']
    assert rows['low_edge_cpu']['mean_edge_cpu_reserved_fraction']<rows['half_offload']['mean_edge_cpu_reserved_fraction']


def test_paired_ppo_summary_action_separation():
    def rec(mode,seed,trace):
        x=np.asarray(trace,dtype=np.float32)
        return dict(mode=mode,train_seed=seed,eval_seed=901,intervention=None,
                    total_reward=float(seed),mean_queue_gcycles_per_user=2.,
                    mean_slot_energy_joules_per_user=.01,completed_task_count=100,
                    unfinished_task_count_at_end=20,mean_completed_delay_s=3.,
                    offload_mean=.5,offload_std=.1,
                    bandwidth_control_mean=.7,edge_cpu_control_mean=.8,
                    offload_boundary_fraction=.1,estimated_delay_proxy_clip_fraction=.3,
                    reward_terms_fraction_of_total_penalty={k:1/6 for k in (
                        'estimated_delay','energy','backlog','positive_edge_growth',
                        'bandwidth_reservation','cpu_reservation')},
                    action_trace=x)
    rows=[rec('rule112',41,[[.4]*12,[.4]*12]),rec('student_v23',41,[[.7]*12,[.6]*12])]
    r=summary_of_records(rows)
    assert r['paired']['student_v23']['pairs']==1
    assert r['paired']['student_v23']['mean_absolute_action_difference_vs_reference']>0.1


def test_invalid_duplicate_and_bad_conservation():
    with pytest.raises(ValueError):run_probe(seeds=(901,901),steps=2)
    with pytest.raises(RuntimeError):
        conservation_error({'local_workload_residual_cycles':[np.nan]*10,
                            'offloaded_workload_residual_cycles':[0]*10,
                            'transmission_data_residual_bytes':[0]*10},
                           {'local':[1]*10,'edge':[1]*10,'transmission':[1]*10},10)


def test_ppo_evaluation_diagnostic_matches_direct_fixed_action_trajectory(monkeypatch):
    """Fake PPO policy exercises the *full* evaluator without optional SB3."""
    from types import SimpleNamespace
    import config
    import semantic.ppo_diagnostics_v24 as diag
    from environment.mec_env import MECEnvironment

    class FakeGym:
        def __init__(self):
            self.cfg=config
            self.base=SimpleNamespace(num_users=config.NUM_USERS,mec=MECEnvironment(config))
            self.observation_space=SimpleNamespace(shape=(112,))
            self.action_space=SimpleNamespace(shape=(12,))
        def reset(self,seed):
            self.base.mec.reset(seed=seed)
            return np.zeros(112,dtype=np.float32),{}
        def step(self,action):
            _,r,info=self.base.mec.step(action)
            return (np.zeros(112,dtype=np.float32),r,False,
                    self.base.mec.current_step>=config.NUM_STEPS,info)
        def close(self):pass

    class FixedAgent:
        def predict(self,obs,deterministic):
            assert deterministic is True
            return action_for('half_offload',0,10,901),None

    monkeypatch.setattr(diag,'_env_for',lambda mode,args:FakeGym())
    args=SimpleNamespace(max_eval_steps=1000)
    result=diag.evaluate_one(FixedAgent(),'rule112',41,901,args)
    physical=run_probe(seeds=(901,),steps=500,policies=('half_offload',))['records'][0]
    assert result['steps']==500
    assert abs(result['total_reward']-physical['total_reward'])<1e-6
    assert result['completed_task_count']==physical['completed_task_count']
    assert result['mean_queue_gcycles_per_user']==pytest.approx(physical['mean_queue_gcycles_per_user'])
    assert result['action_trace'].shape==(500,12)
    assert result['offload_mean']==pytest.approx(0.5)
