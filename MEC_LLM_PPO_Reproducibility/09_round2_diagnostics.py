"""Round-two frozen-policy diagnostics. Run directly in VS Code."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from launcher_common import setup, new_output


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(scene, method, train_seed, eval_seed):
    from semantic.peak_scenarios_v254 import PeakMECEnvironment, fixed_action

    model = None
    if method in ('LLM-PPO', 'Raw-PPO'):
        from stable_baselines3 import PPO
        from semantic.peak_ppo_v254 import make_env
        mode = 'student_v23' if method == 'LLM-PPO' else 'numeric99'
        student = f'runs/v254_students/seed{train_seed}/student_encoder_v23.pt'
        model_path = Path(f'runs/v254_peak_ppo_512k/models/{mode}/seed{train_seed}/ppo_model.zip')
        model = PPO.load(model_path, device='cpu')
        env = make_env(mode, student if mode == 'student_v23' else None, scene, seed=eval_seed)
        obs, _ = env.reset(seed=eval_seed)
        physical = env.base.mec
    else:
        env = PeakMECEnvironment(scene)
        env.reset(seed=eval_seed)
        physical = env
    records, delays = [], []
    for slot in range(500):
        if model is None:
            raw = physical._get_state(physical.get_arrival_rate())
            if method == 'local_backlog_proportional':
                # Queue scale is one nominal second of mean local CPU work.
                # Fixed from physical parameters before examining outcomes.
                queue_scale = 0.5 * (physical.config.LOCAL_CPU_MIN +
                                     physical.config.LOCAL_CPU_MAX) * 1.0
                local_queue = np.asarray(raw['local_queue'], dtype=float)
                offload = local_queue / (local_queue + queue_scale)
                action = np.r_[offload, 1.0, 1.0]
            else:
                action = fixed_action(method, raw, physical.num_users)
            _, reward, info = env.step(action)
        else:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
        row = dict(scenario=scene, method=method, train_seed=train_seed,
                   eval_seed=eval_seed, slot=slot, reward=float(reward),
                   arrivals=int(np.sum(info['task_arrival'])),
                   completed=int(info['completed_task_count']),
                   arrival_gcycles=float(np.sum(info['task_cycles']) / 1e9),
                   offload=float(np.mean(info['offload_ratio'])),
                   cpu_action=float(info['edge_cpu_scale']),
                   bandwidth_action=float(info['bandwidth_scale']),
                   cpu_reserved=float(info['edge_cpu_reserved_fraction']),
                   cpu_busy=float(info['edge_cpu_busy_fraction']),
                   bandwidth_reserved=float(info['bandwidth_reserved_fraction']),
                   bandwidth_busy=float(info['bandwidth_busy_fraction']))
        for label, field in [('local', 'local_queue'), ('uplink', 'transmission_queue_cycles'),
                             ('edge', 'edge_compute_queue'), ('total', 'pending_compute_queue')]:
            row[f'{label}_queue_gcycles_user'] = float(np.mean(info[field]) / 1e9)
        for field in ['local_processed', 'edge_processed', 'edge_cycles_transferred']:
            row[field + '_gcycles'] = float(np.sum(info[field]) / 1e9)
        row.update({'penalty_' + k: float(v) for k, v in info['reward_terms'].items()})
        if not np.isclose(reward, -sum(info['reward_terms'].values())):
            raise RuntimeError('Reward decomposition mismatch')
        for residual in info['conservation'].values():
            if np.max(np.abs(residual)) > 0.1:
                raise RuntimeError('Work conservation mismatch')
        records.append(row)
        delays.extend(info['completed_task_delays_s'])
    arrivals = sum(r['arrivals'] for r in records)
    completed = sum(r['completed'] for r in records)
    if completed + len(physical.jobs) != arrivals:
        raise RuntimeError('Task conservation mismatch')
    summary = dict(scenario=scene, method=method, train_seed=train_seed, eval_seed=eval_seed,
                   completion_pct=100 * completed / max(1, arrivals),
                   completed_delay_s=float(np.mean(delays)) if delays else None)
    for key in records[0]:
        if key not in ('scenario', 'method', 'train_seed', 'eval_seed', 'slot'):
            summary['mean_' + key] = float(np.mean([r[key] for r in records]))
    summary['final_queue_gcycles_user'] = records[-1]['total_queue_gcycles_user']
    if model is not None:
        env.close()
    return records, summary


def main():
    root = setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', default=['rush_double_peak'])
    parser.add_argument('--train-seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--eval-seeds', nargs='+', type=int, default=[1601])
    parser.add_argument('--fixed-only', action='store_true')
    args = parser.parse_args()
    methods = ['all_local', 'half_offload', 'all_edge', 'queue_aware_rule',
               'local_backlog_proportional']
    if not args.fixed_only:
        methods += ['Raw-PPO', 'LLM-PPO']
    # Validate all dependencies and paths before creating result files.
    if not args.fixed_only:
        import stable_baselines3
        for seed in args.train_seeds:
            for mode in ['numeric99', 'student_v23']:
                path = root / f'runs/v254_peak_ppo_512k/models/{mode}/seed{seed}/ppo_model.zip'
                if not path.exists():
                    raise FileNotFoundError(path)
            student = root / f'runs/v254_students/seed{seed}/student_encoder_v23.pt'
            if not student.exists():
                raise FileNotFoundError(student)
    out = new_output('round2_diagnostics')
    summaries = []
    for scene in args.scenarios:
        for method in methods:
            seeds = [0] if method not in ('Raw-PPO', 'LLM-PPO') else args.train_seeds
            for seed in seeds:
                for evaluation in args.eval_seeds:
                    rows, summary = evaluate(scene, method, seed, evaluation)
                    write_csv(out / f'{scene}_{method}_train{seed}_eval{evaluation}.csv', rows)
                    summaries.append(summary)
                    write_csv(out / 'episode_summary.csv', summaries)
                    print(scene, method, seed, evaluation,
                          f"completion={summary['completion_pct']:.2f}%", flush=True)
    (out / 'settings.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print('Saved', out)


if __name__ == '__main__':
    main()

