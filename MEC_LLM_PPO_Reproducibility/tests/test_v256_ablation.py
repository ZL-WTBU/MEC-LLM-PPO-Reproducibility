import pytest
from pathlib import Path
import torch
from semantic.paper_minimal_v256 import compile_comparison
from semantic.peak_learned_encoder_v256 import path_for, Learned13Extractor


def row(mode, seed=42, eval_seed=1601, scene='reference'):
    return dict(mode=mode,scenario=scene,train_seed=seed,eval_seed=eval_seed,
                total_reward=-110,completion_rate=.3,mean_completed_delay_s=4,
                mean_queue_gcycles_per_user=3,mean_energy_joules_per_user_slot=.01,
                mean_offload=.12)


def test_path():
    assert path_for('runs/x',43) == Path('runs/x/models/learned112/seed43')


def test_analyze_matched():
    ppo=[row(m) for m in ('student_v23','numeric99','rule112')]
    sac=[row('sac_numeric99')]
    learned=[row('learned112')]
    summary,paired=compile_comparison(ppo,sac,learned)
    assert len(summary)==5
    assert len(paired)==4
    assert summary[0]['training_seed_count']==1


def test_analyze_rejects_incomplete():
    ppo=[row(m) for m in ('student_v23','numeric99','rule112')]
    sac=[row('sac_numeric99',eval_seed=1602)]
    learned=[row('learned112')]
    with pytest.raises(ValueError,match='different scenarios'):
        compile_comparison(ppo,sac,learned)


def test_analyze_rejects_duplicate():
    ppo=[row(m) for m in ('student_v23','numeric99','rule112')]+[row('numeric99')]
    sac=[row('sac_numeric99')]
    learned=[row('learned112')]
    with pytest.raises(ValueError,match='Duplicate'):
        compile_comparison(ppo,sac,learned)


def test_encoder_if_sb3_available():
    pytest.importorskip('stable_baselines3')
    from gymnasium.spaces import Box
    e=Learned13Extractor(Box(low=0,high=1,shape=(99,)))
    x=torch.rand(3,99,requires_grad=True)
    y=e(x)
    assert y.shape==(3,112)
    assert torch.allclose(y[:,:99],x)
    y.sum().backward()
    assert sum(float(x.grad.abs().sum()) for x in e.parameters() if x.grad is not None)>0
