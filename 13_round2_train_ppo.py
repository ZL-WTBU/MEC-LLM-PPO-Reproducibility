"""Extend existing PPO runs with training seeds 44, 45 and 46.

Run only after matching student checkpoints have been trained.
"""
import os
os.environ['MEC_MINIMAL_STORAGE'] = '1'
os.environ['WANDB_MODE'] = 'disabled'
from pathlib import Path
from launcher_common import setup, execute
root = setup()
students = root / 'runs/round2_students'
for seed in [44, 45, 46]:
    path = students / f'seed{seed}/student_encoder_v23.pt'
    if not path.exists():
        raise FileNotFoundError(f'Train the additional students first: {path}')
execute('semantic.peak_ppo_v254', [
    '--stage', 'train', '--out', 'runs/round2_ppo',
    '--student-per-seed', str(students),
    '--modes', 'student_v23', 'numeric99', 'rule112',
    '--train-seeds', '44', '45', '46',
    '--timesteps', '512000', '--eval-every', '512000', '--device', 'cpu'])
