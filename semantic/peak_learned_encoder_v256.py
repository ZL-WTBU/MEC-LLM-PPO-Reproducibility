"""V2.5.6: minimal non-LLM learned-encoder ablation for matched MEC PPO.

Reuses numeric99 observations and EXACT V2.5.4 MEC transition, reward,
12D action and six-scenario training schedule. The learned 99->13D encoder
is trained *only* through PPO policy gradients, with no LLM teacher labels.
Neither the 99D state nor its causal history is replaced or modified.

Execute from the existing v2_2 project root as a Python module.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from semantic.peak_ppo_v254 import make_env, evaluate_policy
from semantic.peak_scenarios_v254 import TRAIN_SCENARIOS, REPORT_SCENARIOS


try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
    _SB3_AVAILABLE = True
except ImportError:
    BaseFeaturesExtractor = nn.Module
    _SB3_AVAILABLE = False


class Learned13Extractor(BaseFeaturesExtractor):
    """Same 99D physical input plus jointly learned 13D latent features."""
    def __init__(self, observation_space):
        if not _SB3_AVAILABLE:
            raise RuntimeError('Please install stable-baselines3 to train PPO')
        if tuple(observation_space.shape) != (99,):
            raise ValueError('Expected Box with exactly 99 state variables')
        super().__init__(observation_space, features_dim=112)
        self.encoder = nn.Sequential(nn.Linear(99, 64), nn.ReLU(),
                                     nn.Linear(64, 13), nn.Sigmoid())

    def forward(self, observations):
        if observations.ndim != 2 or observations.shape[1] != 99:
            raise ValueError('Expected [batch, 99] physical states')
        return torch.cat((observations, self.encoder(observations)), dim=1)


def path_for(out, seed):
    return Path(out) / 'models' / 'learned112' / ('seed' + str(int(seed)))


def write_csv(path, rows):
    if not rows:
        raise ValueError('No records to write')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    if not (args.timesteps > 0 and args.timesteps % 1024 == 0 and
            args.eval_every > 0 and args.eval_every % 1024 == 0):
        raise ValueError('Timesteps/eval interval must be positive multiples of 1024')
    for seed in args.train_seeds:
        folder = path_for(args.out, seed)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / 'ppo_model.zip').exists():
            if __import__('os').environ.get('MEC_SKIP_COMPLETED'):
                continue
            raise FileExistsError(f'Refusing to overwrite trained model: {folder}')
        env = make_env('numeric99', training=True, seed=seed)
        try:
            model = PPO(
                'MlpPolicy', env, seed=seed, device=args.device,
                learning_rate=1e-4, n_steps=1024, batch_size=128, n_epochs=10,
                gamma=.99, gae_lambda=.95, clip_range=.10, ent_coef=.001,
                vf_coef=.5, max_grad_norm=.5,
                policy_kwargs={
                    'features_extractor_class': Learned13Extractor,
                    'net_arch': {'pi': [256, 256, 128], 'vf': [256, 256, 128]},
                    'log_std_init': 0.0,
                }, verbose=0)
            model.set_logger(configure(str(folder), ['csv']))
            curve = []

            def checkpoint(step):
                if step == 0 or step % args.eval_every == 0 or step == args.timesteps:
                    for scene in ('reference', 'rush_double_peak', 'bottleneck_switch'):
                        for es in (741, 742):
                            result = evaluate_policy(model, 'numeric99', scene, seed, es)
                            result['mode'] = 'learned112'
                            curve.append({'step': step, **result})
                    write_csv(folder / 'learning_curve.csv', curve)
                    if not __import__('os').environ.get('MEC_MINIMAL_STORAGE'):
                        model.save(str(folder / f'checkpoint_{step}'))

            checkpoint(0)
            for step in range(1024, args.timesteps+1, 1024):
                model.learn(total_timesteps=1024, reset_num_timesteps=False)
                if int(model.num_timesteps) != step:
                    raise RuntimeError(f'PPO step mismatch {model.num_timesteps} != {step}')
                checkpoint(step)
                if step % args.eval_every == 0:
                    print('LEARNED-ENCODER PPO TRAIN', seed, step, flush=True)
            model.save(str(folder / 'ppo_model'))
            metadata = {
                'mode': 'learned112', 'algorithm': 'PPO', 'seed': int(seed),
                'timesteps': int(model.num_timesteps),
                'physical_input_dim': 99, 'learned_feature_dim': 13,
                'combined_features_dim': 112,
                'encoder': 'MLP(99,64,13)+sigmoid trained jointly with PPO',
                'teacher_labels_used': False, 'llm_api_calls': 0,
                'training_scenarios': list(TRAIN_SCENARIOS),
                'held_out_stress_excluded_from_training': True,
                'hyperparameters': {
                    'learning_rate': 1e-4, 'n_steps': 1024, 'batch_size': 128,
                    'n_epochs': 10, 'gamma': .99, 'gae_lambda': .95,
                    'clip_range': .10, 'ent_coef': .001, 'vf_coef': .5,
                    'max_grad_norm': .5, 'log_std_init': 0.0,
                    'net_arch': {'pi': [256,256,128], 'vf': [256,256,128]},
                },
            }
            (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        finally:
            env.close()


def evaluate(args):
    from stable_baselines3 import PPO
    records = []
    for seed in args.train_seeds:
        path = path_for(args.out, seed) / 'ppo_model.zip'
        if not path.exists():
            raise FileNotFoundError(path)
        model = PPO.load(str(path), device=args.device)
        for scene in args.scenarios:
            for e in args.eval_seeds:
                r = evaluate_policy(model, 'numeric99', scene, seed, e)
                r['mode'] = 'learned112'
                records.append(r)
                print('LEARNED-ENCODER PPO EVAL', scene, seed, e, round(r['total_reward'], 2), flush=True)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'learned_eval.json').write_text(json.dumps({
        'records': records, 'scenarios': args.scenarios,
        'eval_seeds': args.eval_seeds, 'algorithm': 'PPO',
        'feature_source': 'Trainable non-LLM encoder jointly optimized using PPO rewards',
        'training_scenarios': list(TRAIN_SCENARIOS)
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    write_csv(root / 'learned_eval.csv', records)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['train', 'evaluate'], required=True)
    p.add_argument('--out', default='runs/v256_learned112_512k')
    p.add_argument('--train-seeds', nargs='+', type=int, default=[42,43])
    p.add_argument('--eval-seeds', nargs='+', type=int, default=[1601,1602,1603,1604,1605])
    p.add_argument('--scenarios', nargs='+', choices=REPORT_SCENARIOS, default=list(TRAIN_SCENARIOS))
    p.add_argument('--timesteps', type=int, default=512000)
    p.add_argument('--eval-every', type=int, default=20480)
    p.add_argument('--device', default='cpu')
    a = p.parse_args(argv)
    if len(set(a.train_seeds)) != len(a.train_seeds):
        raise ValueError('Repeated training seeds')
    if len(set(a.eval_seeds)) != len(a.eval_seeds):
        raise ValueError('Repeated evaluation seeds')
    if a.stage == 'train':
        train(a)
    else:
        evaluate(a)

if __name__ == '__main__':
    main()
