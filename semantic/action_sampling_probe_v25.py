"""V2.5 diagnostic only: compare PPO deterministic and stochastic actions.

Run from V2.2 project root after putting this file into ``semantic/``::

    python -m semantic.action_sampling_probe_v25 --mode rule112 --train-seed 41

No training, LLM API calls or model rewrites. Both predictions see the same
physical state. Fixed control advances the replay between sampled states.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize_actions(actions: np.ndarray, users: int) -> dict:
    """Summarize physical, already-clipped action samples in [0,1]."""
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != users + 2:
        raise ValueError(f'expected shape (N, {users+2}), got {a.shape}')
    if not np.isfinite(a).all() or a.min() < -1e-6 or a.max() > 1 + 1e-6:
        raise ValueError('invalid physical actions; expected [0,1]')
    return {
        'offload_mean': float(a[:, :users].mean()),
        'offload_boundary_fraction': float(((a[:, :users] < .025) | (a[:, :users] > .975)).mean()),
        'bandwidth_mean': float(a[:, users].mean()),
        'bandwidth_boundary_fraction': float(((a[:, users] < .025) | (a[:, users] > .975)).mean()),
        'edge_cpu_mean': float(a[:, users+1].mean()),
        'edge_cpu_boundary_fraction': float(((a[:, users+1] < .025) | (a[:, users+1] > .975)).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=['numeric99', 'zero112', 'rule112', 'student_v22', 'student_v23', 'hybrid_rule_trend'], default='rule112')
    ap.add_argument('--train-seed', type=int, default=41)
    ap.add_argument('--eval-seed', type=int, default=801)
    ap.add_argument('--states', type=int, default=25)
    ap.add_argument('--samples-per-state', type=int, default=64)
    ap.add_argument('--student-v22', default=None)
    ap.add_argument('--student-v23', default=None)
    ap.add_argument('--model-root', default='runs/ppo_diagnostics_100k_v24')
    ap.add_argument('--out', default='runs/v25_action_sampling_probe.json')
    args = ap.parse_args()
    if args.states < 1 or args.samples_per_state < 2:
        ap.error('states must be >= 1, samples-per-state >= 2')
    if args.mode in ('student_v22', 'hybrid_rule_trend') and not args.student_v22:
        ap.error('student v22 checkpoint is required for this mode')
    if args.mode == 'student_v23' and not args.student_v23:
        ap.error('student v23 checkpoint is required for this mode')

    # Imports only here: the summary function remains testable without SB3/Gym.
    import torch
    from stable_baselines3 import PPO
    from semantic.online_compare_v23 import ComparisonMECEnv

    np.random.seed(args.eval_seed)
    torch.manual_seed(args.eval_seed)
    checkpoint = Path(args.model_root) / args.mode / f'seed{args.train_seed}' / 'ppo_model.zip'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'PPO model not found: {checkpoint}')
    model = PPO.load(str(checkpoint), device='cpu')
    env = ComparisonMECEnv(args.mode, student_v22=args.student_v22, student_v23=args.student_v23)
    deterministic = []
    stochastic = []
    try:
        state, _ = env.reset(seed=args.eval_seed)
        n = env.base.num_users
        for _ in range(args.states):
            pred, _ = model.predict(state, deterministic=True)
            deterministic.append(np.asarray(pred, dtype=float).reshape(-1))
            for _ in range(args.samples_per_state):
                sample, _ = model.predict(state, deterministic=False)
                stochastic.append(np.asarray(sample, dtype=float).reshape(-1))
            # Controls trajectory but does NOT use any PPO predictions to advance.
            fixed_action = np.concatenate((np.full(n, .5, dtype=np.float32), np.ones(2, dtype=np.float32)))
            state, _, terminated, truncated, _ = env.step(fixed_action)
            if terminated or truncated:
                break
        det = np.stack(deterministic)
        stoch = np.stack(stochastic)
        std = getattr(model.policy, 'log_std', None)
        report = {
            'interpretation': 'PPO policy output on identical physical states; fixed policy advances states',
            'mode': args.mode,
            'train_seed': args.train_seed,
            'eval_seed': args.eval_seed,
            'states_sampled': len(det),
            'samples_per_state': args.samples_per_state,
            'ppo_gaussian_std_mean_before_action_clipping': float(std.detach().exp().mean().cpu().item()) if std is not None else None,
            'deterministic': summarize_actions(det, n),
            'stochastic': summarize_actions(stoch, n),
            'mean_absolute_difference_stochastic_vs_replicated_deterministic': float(np.abs(stoch - np.repeat(det, args.samples_per_state, axis=0)).mean()),
            'caution': 'A difference is not proof of a defect or of LLM performance; this only diagnoses the train/evaluation action-distribution mismatch.'
        }
    finally:
        env.close()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('Saved', out)


if __name__ == '__main__':
    main()
