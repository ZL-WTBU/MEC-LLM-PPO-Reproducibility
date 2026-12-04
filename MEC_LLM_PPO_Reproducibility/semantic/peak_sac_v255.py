"""Additive SAC baseline for MEC V2.5.4 multi-scenario experiments.

SAC sees the SAME 99-D physical observation as numeric PPO, same 12-D actions,
MEC physics, reward, per-episode scenario schedule, and total interaction budget.
No teacher labels, API calls or artificial metrics. See README for scope.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from semantic.peak_ppo_v254 import make_env, evaluate_policy
from semantic.peak_scenarios_v254 import REPORT_SCENARIOS, TRAIN_SCENARIOS

METRICS = (
    'total_reward', 'completion_rate', 'completed_task_count',
    'mean_completed_delay_s', 'mean_queue_gcycles_per_user',
    'mean_energy_joules_per_user_slot', 'p95_completed_delay_s',
    'peak_queue_gcycles_per_user', 'mean_offload',
)


def model_path(root, seed):
    return Path(root) / 'models' / 'sac_numeric99' / f'seed{int(seed)}'


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No records to write: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure
    if args.timesteps <= 0 or args.timesteps % 1024:
        raise ValueError('--timesteps must be positive and divisible by 1024')
    if args.eval_every <= 0 or args.eval_every % 1024:
        raise ValueError('--eval-every must be positive and divisible by 1024')
    for seed in args.train_seeds:
        root = model_path(args.out, seed)
        if (root / 'sac_model.zip').exists():
            if __import__('os').environ.get('MEC_SKIP_COMPLETED'):
                continue
            raise FileExistsError(f'Refusing to overwrite existing model: {root}')
        root.mkdir(parents=True, exist_ok=True)
        env = make_env('numeric99', training=True, seed=seed)
        try:
            model = SAC(
                'MlpPolicy', env,
                seed=seed, device=args.device,
                learning_rate=3e-4,
                buffer_size=100_000,
                learning_starts=1_000,
                batch_size=256,
                train_freq=1,
                gradient_steps=1,
                gamma=0.99,
                tau=0.005,
                ent_coef='auto',
                policy_kwargs={'net_arch': [256, 256]},
                verbose=0,
            )
            model.set_logger(configure(str(root), ['csv']))
            curve = []

            def checkpoint(step):
                if step == 0 or step % args.eval_every == 0 or step == args.timesteps:
                    for scene in ('reference', 'rush_double_peak', 'bottleneck_switch'):
                        for es in (741, 742):
                            curve.append({'step': step, **evaluate_policy(
                                model, 'numeric99', scene, seed, es)})
                    write_csv(root / 'learning_curve.csv', curve)
                    if not __import__('os').environ.get('MEC_MINIMAL_STORAGE'):
                        model.save(str(root / f'checkpoint_{step}'))

            checkpoint(0)
            for step in range(1024, args.timesteps + 1, 1024):
                model.learn(total_timesteps=1024, reset_num_timesteps=False)
                if model.num_timesteps != step:
                    raise RuntimeError(f'SAC timestep mismatch {model.num_timesteps} vs {step}')
                checkpoint(step)
                if step % args.eval_every == 0:
                    print('SAC TRAIN', seed, step, flush=True)
            model.save(str(root / 'sac_model'))
            meta = {
                'algorithm': 'SAC', 'mode': 'numeric99', 'seed': seed,
                'timesteps': int(model.num_timesteps),
                'training_scenarios': list(TRAIN_SCENARIOS),
                'holdout_scenario_is_excluded': True,
                'hyperparameters': {
                    'learning_rate': 3e-4, 'buffer_size': 100000,
                    'learning_starts': 1000, 'batch_size': 256,
                    'train_freq': 1, 'gradient_steps': 1, 'gamma': 0.99,
                    'tau': 0.005, 'ent_coef': 'auto', 'net_arch': [256, 256],
                },
                'comparison_scope': 'SAC uses 99D physical state, same environment, same interaction budget',
            }
            (root / 'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        finally:
            env.close()


def evaluate(args):
    from stable_baselines3 import SAC
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.train_seeds:
        weight = model_path(args.out, seed) / 'sac_model.zip'
        if not weight.exists():
            raise FileNotFoundError(weight)
        model = SAC.load(str(weight), device=args.device)
        for scene in args.scenarios:
            for es in args.eval_seeds:
                r = evaluate_policy(model, 'numeric99', scene, seed, es)
                r['mode'] = 'sac_numeric99'
                rows.append(r)
                print('SAC EVAL', scene, seed, es, round(r['total_reward'], 2), flush=True)
    payload = {'records': rows, 'scenarios': args.scenarios, 'eval_seeds': args.eval_seeds,
               'algorithm': 'SAC', 'training_scenarios': list(TRAIN_SCENARIOS),
               'note': 'All predeclared scenes included; synthetic workload; no win-rate guarantee.'}
    (output / 'sac_eval.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(output / 'sac_eval.csv', rows)
    return rows


def _indexed(rows):
    index = {}
    for r in rows:
        key = (r['scenario'], int(r['train_seed']), int(r['eval_seed']))
        if key in index:
            raise ValueError(f'Duplicate evaluation row: {key}')
        index[key] = r
    return index


def merge_report(ppo_rows, sac_rows, include_rule=False):
    """Exact matched seed/scene join; never silently fill missing comparisons."""
    modes = ('student_v23', 'numeric99', 'rule112') if include_rule else ('student_v23', 'numeric99')
    all_ppo = {mode: _indexed([r for r in ppo_rows if r['mode'] == mode]) for mode in modes}
    all_rows = {**all_ppo, 'sac_numeric99': _indexed(sac_rows)}
    if any(not idx for idx in all_rows.values()):
        raise ValueError('Missing required model records; train/evaluate the required PPO modes first')
    keys = set.intersection(*(set(x) for x in all_rows.values()))
    if not keys:
        raise ValueError('No common scenario/train_seed/eval_seed across model outputs')
    for name, idx in all_rows.items():
        if keys != set(idx):
            raise ValueError(f'Incomplete or unmatched comparison records for {name}; no silent row drops')
    summary = []
    pairs = []
    for scene in sorted({key[0] for key in keys}):
        scene_keys = sorted(key for key in keys if key[0] == scene)
        for name, idx in all_rows.items():
            row = {'scenario': scene, 'algorithm': name, 'n_pairs': len(scene_keys),
                   'n_training_seeds': len({k[1] for k in scene_keys})}
            for m in METRICS:
                val = [idx[key][m] for key in scene_keys if idx[key].get(m) is not None]
                row[m] = float(np.mean(val)) if val else None
            summary.append(row)
        llm = all_rows['student_v23']
        for baseline in ('numeric99', 'sac_numeric99') + (('rule112',) if include_rule else ()):
            ref = all_rows[baseline]
            gains = []
            for key in scene_keys:
                d = llm[key]['total_reward'] - ref[key]['total_reward']
                gains.append(d)
                pairs.append({'scenario': scene, 'baseline': baseline,
                              'train_seed': key[1], 'eval_seed': key[2],
                              'reward_gain': float(d),
                              'completion_rate_gain': float(llm[key]['completion_rate'] - ref[key]['completion_rate']),
                              'backlog_reduction': float(ref[key]['mean_queue_gcycles_per_user'] - llm[key]['mean_queue_gcycles_per_user'])})
    return summary, pairs


def plot_report(summary, out):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = ('student_v23', 'numeric99', 'sac_numeric99')
    scenes = sorted({r['scenario'] for r in summary})
    if not scenes:
        return
    metrics = (
        ('completion_rate', 'Task completion rate'),
        ('mean_queue_gcycles_per_user', 'Queue backlog (Gcycles/user)'),
        ('mean_completed_delay_s', 'Completed-task mean delay (s)'),
        ('total_reward', 'Cumulative reward'),
        ('mean_energy_joules_per_user_slot', 'Energy (J/user/slot)'),
    )
    for metric, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(11, 4.8), layout='constrained')
        xs = np.arange(len(scenes))
        width = 0.25
        for i, name in enumerate(names):
            vals = [next(r[metric] for r in summary if r['scenario'] == s and r['algorithm'] == name)
                    for s in scenes]
            ax.bar(xs + (i-1)*width, vals, width=width,
                   label={'student_v23': 'LLM-PPO', 'numeric99': 'PPO', 'sac_numeric99': 'SAC'}[name])
        ax.set_xticks(xs, scenes, rotation=20, ha='right')
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
        ax.grid(axis='y', alpha=.2)
        ax.set_title('Matched-seed synthetic MEC scenarios')
        fig.savefig(out / f'paper_{metric}.png', dpi=240, bbox_inches='tight')
        plt.close(fig)


def analyze(args):
    if not args.ppo_eval:
        raise ValueError('--ppo-eval required for --stage analyze')
    sacpath = Path(args.sac_eval) if args.sac_eval else Path(args.out) / 'sac_eval.json'
    ppo_rows = json.loads(Path(args.ppo_eval).read_text(encoding='utf-8'))['records']
    sac_rows = json.loads(sacpath.read_text(encoding='utf-8'))['records']
    summary, pairs = merge_report(ppo_rows, sac_rows, include_rule=args.include_rule)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'paper_comparison.csv', summary)
    write_csv(out / 'paper_pairwise.csv', pairs)
    plot_report(summary, out)
    (out / 'paper_comparison.json').write_text(json.dumps({
        'summary': summary, 'paired_records': pairs,
        'important': ['Matched train/eval seeds; all predefined scenarios retained',
                      'Selection based on positive results is not a valid generalization test',
                      'Completion delay is observed among completed jobs only; report completion rate too',
                      'SAC and PPO architecture differ; interaction budgets held equal',
                      'Strong heuristic comparisons may be reported separately if required by reviewers']
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved paper comparison and figures to', out.resolve())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=('train', 'evaluate', 'analyze'), required=True)
    p.add_argument('--out', default='runs/v255_sac')
    p.add_argument('--train-seeds', nargs='+', type=int, default=[41, 42, 43])
    p.add_argument('--eval-seeds', nargs='+', type=int, default=[1301, 1302, 1303, 1304, 1305])
    p.add_argument('--scenarios', nargs='+', choices=REPORT_SCENARIOS, default=list(REPORT_SCENARIOS))
    p.add_argument('--timesteps', type=int, default=102400)
    p.add_argument('--eval-every', type=int, default=20480)
    p.add_argument('--device', default='cpu')
    p.add_argument('--ppo-eval', default=None)
    p.add_argument('--sac-eval', default=None)
    p.add_argument('--include-rule', action='store_true', help='Also include rule112 in numerical summary; not in main figures')
    args = p.parse_args(argv)
    if len(set(args.train_seeds)) != len(args.train_seeds):
        raise ValueError('Duplicate training seeds')
    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        raise ValueError('Duplicate eval seeds')
    if args.stage == 'train':
        train(args)
    elif args.stage == 'evaluate':
        evaluate(args)
    else:
        analyze(args)


if __name__ == '__main__':
    main()
