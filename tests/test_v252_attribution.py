import copy
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from semantic.semantic_attribution_v252 import (
    InputInterventionPolicy, SameStateObserver, perturb_observation,
    check_seed_sets, unique_ints, validate_bank, bank_digest,
    summarise_frozen, compare_fixed, parse_args,
)


@pytest.fixture
def bank():
    return np.stack((np.zeros(13), np.ones(13), np.linspace(0, 1, 13)), axis=0).astype(np.float32)


@pytest.fixture
def obs():
    return np.r_[np.linspace(0,1,99), np.linspace(0.1,0.9,13)].astype(np.float32)


def test_intervention_modifies_only_last_13_dimensions(obs, bank):
    for key in ('original','zero','mean','donor'):
        x=perturb_observation(obs,key,bank,eval_seed=921,step=17)
        assert x.shape==(112,)
        assert np.array_equal(x[:99],obs[:99])
        assert x is not obs
    assert np.array_equal(perturb_observation(obs,'original',bank),obs)
    assert np.array_equal(perturb_observation(obs,'zero',bank)[99:],np.zeros(13))
    assert np.allclose(perturb_observation(obs,'mean',bank)[99:],bank.mean(axis=0))


def test_donor_reproducible_and_uses_calibration_samples(obs,bank):
    a=perturb_observation(obs,'donor',bank,eval_seed=913,step=21)
    b=perturb_observation(obs,'donor',bank,eval_seed=913,step=21)
    assert np.array_equal(a,b)
    assert any(np.array_equal(a[99:],candidate) for candidate in bank)


def test_invalid_inputs_and_bank(obs, bank):
    for data in (np.ones((1,13)), np.ones((5,12)),np.full((3,13),np.nan),np.full((4,13),1.8)):
        with pytest.raises(ValueError):validate_bank(data)
    with pytest.raises(ValueError):perturb_observation(obs[:99],'zero',bank)
    with pytest.raises(ValueError):perturb_observation(obs,'donor',None)
    with pytest.raises(ValueError):perturb_observation(obs,'bad',bank)
    with pytest.raises(ValueError):perturb_observation(np.full(112,np.nan),'original',bank)


def test_unique_and_disjoint_sets():
    assert unique_ints([1,2,3],'x')==(1,2,3)
    with pytest.raises(ValueError):unique_ints([1,1],'x')
    with pytest.raises(ValueError):check_seed_sets([701],[921],[701])
    with pytest.raises(ValueError):check_seed_sets([701],[921],[921])
    with pytest.raises(ValueError):check_seed_sets([921],[921],[41])
    check_seed_sets([701],[921],[41])


class FakeModel:
    def predict(self,obs,deterministic=True):
        assert deterministic
        # 10 users, one bandwidth, one cpu, all dependent on semantic value.
        signal=float(np.mean(np.asarray(obs)[99:]))
        return np.full(12,signal,dtype=np.float32),None


def test_frozen_policy_action_attribution(obs,bank):
    model=FakeModel()
    probe=SameStateObserver(model,bank,921)
    original,_=probe.predict(obs)
    assert np.isclose(original[0],float(obs[99:].mean()))
    result=probe.report()
    assert probe.step==1
    assert result['zero']['mean_abs_action_diff_same_state']>0
    assert result['mean']['mean_abs_action_diff_same_state']>=0
    assert result['donor']['mean_abs_action_diff_same_state']>=0
    adapter=InputInterventionPolicy(model,'zero',bank,921)
    intervention,_=adapter.predict(obs)
    assert np.allclose(intervention,0)
    assert adapter.step==1
    assert np.array_equal(obs[:99],np.linspace(0,1,99).astype(np.float32))


def _fake_result(variant,condition,train_seed,eval_seed,reward,queue,completed=100,energy=.01):
    return {'variant':variant,'condition':condition,'mode':'student_v23',
            'train_seed':train_seed,'eval_seed':eval_seed,'total_reward':reward,
            'mean_completed_delay_s':5.,'mean_queue_gcycles_per_user':queue,
            'mean_slot_energy_joules_per_user':energy,'completed_task_count':completed,
            'unfinished_task_count_at_end':50,'total_task_arrivals':150}


def test_frozen_summary_advantage_and_by_seed():
    report={'records':[
        _fake_result('baseline','original',41,921,-100,6),
        _fake_result('baseline','zero',41,921,-130,7),
        _fake_result('baseline','original',42,921,-90,5),
        _fake_result('baseline','zero',42,921,-125,7),
    ],'same_state_action_differences':[{'variant':'baseline','condition':'zero',
          'mean_abs_action_diff_same_state':.1,'mean_abs_offload_diff_same_state':.09,
          'mean_abs_bandwidth_diff_same_state':.2,'mean_abs_cpu_diff_same_state':.3}]}
    s=summarise_frozen(report)
    a=s['paired_original_advantages']['baseline/zero']
    assert np.isclose(a['total_reward']['original_better_mean'],32.5)
    assert a['total_reward']['original_win_fraction']==1.
    assert np.isclose(a['mean_queue_gcycles_per_user']['original_better_mean'],1.5)
    assert a['total_reward']['train_seed_means']=={'41':30.,'42':35.}
    r=copy.deepcopy(report)
    r['records'].pop()
    with pytest.raises(ValueError,match='fully paired'):summarise_frozen(r)


def test_fixed_comparison_correct_sign_and_cluster():
    fixed={'records':[
        {'policy':'all_local','seed':921,'total_reward':-120,'mean_queue_gcycles_per_user':7,
         'mean_completed_delay_s':6,'completed_task_count':99,
         'unfinished_task_count_at_end':51,'mean_slot_energy_joules_per_user':.02},
        {'policy':'half_offload','seed':921,'total_reward':-110,'mean_queue_gcycles_per_user':6,
         'mean_completed_delay_s':5,'completed_task_count':102,
         'unfinished_task_count_at_end':48,'mean_slot_energy_joules_per_user':.022},
    ]}
    ppo={'records':[
      {'variant':'baseline','mode':'student_v23','train_seed':41,'eval_seed':921,
        'total_reward':-100,'mean_queue_gcycles_per_user':5,
        'mean_completed_delay_s':4,'completed_task_count':110,
        'unfinished_task_count_at_end':40,'mean_slot_energy_joules_per_user':.025},
    ]}
    d=compare_fixed(fixed,ppo)
    assert d['baseline/student_v23/half_offload']['metrics']['total_reward']['ppo_better_mean']==10
    assert d['baseline/student_v23/half_offload']['metrics']['mean_completed_delay_s']['ppo_better_mean']==1
    assert d['baseline/student_v23/half_offload']['metrics']['mean_slot_energy_joules_per_user']['ppo_better_mean']<0
    b=copy.deepcopy(ppo);b['records'][0]['eval_seed']=999
    with pytest.raises(ValueError,match='seeds differ'):compare_fixed(fixed,b)


def test_cli_validation():
    with pytest.raises(SystemExit):parse_args(['--stage','bank','--student-v23','student.pt',
      '--calibration-seeds','921','--eval-seeds','921'])
    with pytest.raises(SystemExit):parse_args(['--stage','frozen'])
    with pytest.raises(SystemExit):parse_args(['--stage','fixed','--train-seeds','41','41'])
    parsed=parse_args(['--stage','analyze'])
    assert parsed.stage=='analyze'


def test_checksum_stable(bank):
    assert bank_digest(bank)==bank_digest(bank.copy())
    assert bank_digest(bank)!=bank_digest(bank[::-1].copy())


def test_bank_stage_with_mock_env(tmp_path, monkeypatch):
    from semantic import semantic_attribution_v252 as mod
    from semantic import ppo_diagnostics_v24
    class DummyEnv:
        class Base:
            num_users=10
        base=Base()
        def reset(self,seed=None):
            self.t=0
            return np.r_[np.full(99,0.5),np.full(13,(seed%5)/10)].astype(np.float32),{}
        def step(self,action):
            self.t+=1
            return np.r_[np.full(99,0.5),np.full(13,self.t/10)].astype(np.float32),0.,False,False,{}
        def close(self):pass
    monkeypatch.setattr(ppo_diagnostics_v24,'_env_for', lambda mode,args:DummyEnv())
    checkpoint=tmp_path/'student.pt'; checkpoint.write_bytes(b'fake student checkpoint')
    args=SimpleNamespace(out=str(tmp_path/'output'),student_v23=str(checkpoint),overwrite=False,
        train_seeds=[41],calibration_seeds=[701,702],eval_seeds=[921],
        bank_policies=['all_local','half_offload'],bank_steps=3)
    meta=mod.calibration_bank(args)
    assert meta['rows']==12
    bank, loaded=mod.load_bank(args)
    assert bank.shape==(12,13)
    assert loaded['sha256']==meta['sha256']
    checkpoint.write_bytes(b'changed student checkpoint')
    with pytest.raises(ValueError,match='checkpoint'):mod.load_bank(args)


def test_frozen_stage_mock_and_resume(tmp_path, monkeypatch):
    import sys
    from semantic import semantic_attribution_v252 as mod
    from semantic import ppo_diagnostics_v24 as diag
    checkpoint=tmp_path/'student.pt';checkpoint.write_bytes(b'fake checkpoint')
    folder=tmp_path/'models'/'baseline'/'student_v23'/'seed41'
    folder.mkdir(parents=True)
    (folder/'ppo_model.zip').write_bytes(b'fake PPO')
    args=SimpleNamespace(out=str(tmp_path/'output'),model_root=str(tmp_path/'models'),
        student_v23=str(checkpoint), variants=['baseline'],train_seeds=[41],eval_seeds=[921],
        calibration_seeds=[701],interventions=['zero','mean','donor'],
        device='cpu',overwrite=False,resume=False,max_eval_steps=4)
    output=Path(args.out);output.mkdir()
    bank=np.stack((np.zeros(13),np.ones(13)),axis=0).astype(np.float32)
    np.savez_compressed(output/'semantic_calibration_bank.npz',semantics=bank)
    meta={'sha256':mod.bank_digest(bank),'calibration_seeds':[701],
          'student_checkpoint_sha256':mod.file_digest(checkpoint)}
    (output/'semantic_calibration_bank.json').write_text(json.dumps(meta))
    class StubPPO:
        @staticmethod
        def load(filename,device='cpu'):
            assert Path(filename).exists()
            return FakeModel()
    monkeypatch.setitem(sys.modules,'stable_baselines3',SimpleNamespace(PPO=StubPPO))
    calls=[]
    def fake_evaluate_one(model,mode,train_seed,eval_seed,args):
        # Invoke the frozen policy 4 times and accumulate a stand-in reward.
        observation=np.r_[np.full(99,0.5),np.linspace(.1,.9,13)].astype(np.float32)
        actions=[]
        for t in range(4):
            action,_=model.predict(observation,deterministic=True)
            actions.append(action)
        avg=float(np.mean(actions))
        calls.append(avg)
        return {'mode':mode,'train_seed':train_seed,'eval_seed':eval_seed,'steps':4,
             'total_reward':avg,'mean_queue_gcycles_per_user':5.,
             'mean_completed_delay_s':4.,'completed_task_count':30,
             'unfinished_task_count_at_end':10,'total_task_arrivals':40,
             'mean_slot_energy_joules_per_user':.01,
             'action_trace':np.stack(actions)}
    monkeypatch.setattr(diag,'evaluate_one',fake_evaluate_one)
    first=mod.frozen_probe(args)
    assert len(first['records'])==4
    assert len(first['same_state_action_differences'])==3
    assert first['complete']
    assert len(calls)==4
    args.resume=True
    repeated=mod.frozen_probe(args)
    assert len(calls)==4, 'resume should skip already complete seed-group'
    assert repeated['complete']
    summary=mod.summarise_frozen(repeated)
    assert 'baseline/zero' in summary['paired_original_advantages']
    (output/'frozen_semantic_eval.json').write_text(json.dumps({**repeated,'complete':False}))
    with pytest.raises(ValueError,match='incomplete'):mod.summarise_frozen({**repeated,'complete':False})


def test_bank_cli_v24_env_constructor_compatibility(monkeypatch):
    """Regression for missing student_v22 in V2.5.2 argparse Namespace."""
    import sys
    from types import ModuleType
    from semantic.ppo_diagnostics_v24 import _env_for

    args = parse_args(['--stage', 'bank', '--student-v23', 'student_v23.pt'])
    assert args.student_v22 is None
    assert args.student_v23 == 'student_v23.pt'

    comparison = ModuleType('semantic.online_compare_v23')
    class FakeComparisonMECEnv:
        def __init__(self, mode, student_v22=None, student_v23=None):
            self.mode = mode
            self.student_v22 = student_v22
            self.student_v23 = student_v23

    comparison.ComparisonMECEnv = FakeComparisonMECEnv
    monkeypatch.setitem(sys.modules, 'semantic.online_compare_v23', comparison)
    env = _env_for('student_v23', args)
    assert env.mode == 'student_v23'
    assert env.student_v22 is None
    assert env.student_v23 == 'student_v23.pt'
