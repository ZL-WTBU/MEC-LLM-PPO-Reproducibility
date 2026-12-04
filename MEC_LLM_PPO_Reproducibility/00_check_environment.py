"""Click Run Python File to inspect dependencies, official checkpoints and results."""
import importlib,sys,json
from pathlib import Path
from launcher_common import setup
ROOT=setup()
print('Python:',sys.version.split()[0]);print('Root:',ROOT)
for name in ['numpy','torch','matplotlib','pandas','gymnasium','stable_baselines3','sklearn','pytest']:
    try:
        m=importlib.import_module(name); print('OK',name,getattr(m,'__version__','installed'))
    except Exception as e:print('MISSING',name,str(e).splitlines()[0])
required={
    'LLM-PPO seed42':ROOT/'runs/v254_peak_ppo_512k/models/student_v23/seed42/ppo_model.zip',
    'Raw-PPO seed42':ROOT/'runs/v254_peak_ppo_512k/models/numeric99/seed42/ppo_model.zip',
    'Rule-PPO seed42':ROOT/'runs/v254_peak_ppo_512k/models/rule112/seed42/ppo_model.zip',
    'LearnedEncoder-PPO seed42':ROOT/'runs/v256_learned112_512k/models/learned112/seed42/ppo_model.zip',
    'SAC seed42':ROOT/'runs/v255_sac_512k/models/sac_numeric99/seed42/sac_model.zip',
    'student seed42':ROOT/'runs/v254_students/seed42/student_encoder_v23.pt',
    'V2.5.6 eval':ROOT/'runs/v254_peak_ppo_512k/peak_eval_trained.csv',
    'V2.5.7 eval':ROOT/'runs/v257_generalization/records.csv',
}
for name,file in required.items():print('OK' if file.exists() else 'MISSING',name,file.relative_to(ROOT))
print('NOTE: plotting existing CSVs does not require SB3/Gymnasium, only pandas/numpy/matplotlib.')
