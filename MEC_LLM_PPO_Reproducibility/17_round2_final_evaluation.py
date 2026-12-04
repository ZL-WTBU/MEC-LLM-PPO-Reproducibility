"""Evaluate archived and round-two models, then report training-run 95% t intervals."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from launcher_common import setup, new_output

ROOT = setup()
SCENES = ['compute_inference_surge', 'rush_double_peak', 'flash_crowd_recovery']
T95 = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}
METRICS = ['completion_rate', 'mean_completed_delay_s', 'mean_queue_gcycles_per_user',
           'mean_energy_joules_per_user_slot', 'total_reward', 'mean_offload']


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def specification(method, seed):
    old = seed in (42, 43)
    if method == 'RuleStudent-PPO':
        return ('student_v23', ROOT / f'runs/round2_rule_student_ppo/models/student_v23/seed{seed}/ppo_model.zip',
                ROOT / f'runs/round2_rule_students/seed{seed}/student_encoder_v23.pt', 'PPO')
    if method == 'SAC':
        base = 'v255_sac_512k' if old else 'round2_sac'
        return 'numeric99', ROOT / f'runs/{base}/models/sac_numeric99/seed{seed}/sac_model.zip', None, 'SAC'
    if method == 'LearnedEncoder-PPO':
        base = 'v256_learned112_512k' if old else 'round2_learned'
        return 'numeric99', ROOT / f'runs/{base}/models/learned112/seed{seed}/ppo_model.zip', None, 'PPO'
    mode = {'LLM-PPO': 'student_v23', 'Raw-PPO': 'numeric99', 'Rule-PPO': 'rule112'}[method]
    base = 'v254_peak_ppo_512k' if old else 'round2_ppo'
    students = 'v254_students' if old else 'round2_students'
    student = ROOT / f'runs/{students}/seed{seed}/student_encoder_v23.pt' if mode == 'student_v23' else None
    return mode, ROOT / f'runs/{base}/models/{mode}/seed{seed}/ppo_model.zip', student, 'PPO'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    p.add_argument('--methods', nargs='+', default=['LLM-PPO', 'Raw-PPO', 'Rule-PPO',
                                                   'LearnedEncoder-PPO', 'SAC', 'RuleStudent-PPO'])
    a = p.parse_args()
    def seeds_for(method):
        return [42, 43] if method in ('SAC', 'LearnedEncoder-PPO') else a.seeds
    missing = []
    for method in a.methods:
        for seed in seeds_for(method):
            _, model, student, _ = specification(method, seed)
            for path in [model, student]:
                if path is not None and not path.exists():
                    missing.append(str(path))
    if a.check_only:
        print(json.dumps({'missing_count': len(missing), 'missing': missing}, indent=2))
        return
    if missing:
        raise FileNotFoundError('Missing models; use --check-only to list: ' + missing[0])
    from stable_baselines3 import PPO, SAC
    from semantic.peak_ppo_v254 import evaluate_policy
    # Import registers the custom extractor used in archived checkpoints.
    import semantic.peak_learned_encoder_v256
    out = new_output('round2_final_evaluation')
    records = []
    for method in a.methods:
        for seed in seeds_for(method):
            mode, path, student, algorithm = specification(method, seed)
            model = (SAC if algorithm == 'SAC' else PPO).load(path, device='cpu')
            for scene in SCENES:
                for es in range(1601, 1606):
                    result = evaluate_policy(model, mode, scene, seed, es, student)
                    records.append(dict(method=method, **result))
                    write_csv(out / 'episodes.csv', records)
            print('Evaluated', method, seed, flush=True)
    groups = defaultdict(list)
    for row in records:
        groups[(row['method'], row['scenario'], row['train_seed'])].append(row)
    runs = []
    for (method, scene, seed), rows in groups.items():
        run = dict(method=method, scenario=scene, train_seed=seed)
        for metric in METRICS:
            values = [r[metric] for r in rows if r[metric] is not None]
            run[metric] = float(np.mean(values)) if values else None
        runs.append(run)
    write_csv(out / 'training_seed_means.csv', runs)
    grouped = defaultdict(list)
    for row in runs:
        grouped[(row['method'], row['scenario'])].append(row)
    summary = []
    for (method, scene), rows in grouped.items():
        for metric in METRICS:
            values = [r[metric] for r in rows if r[metric] is not None]
            n = len(values)
            mean = float(np.mean(values)) if n else None
            sd = float(np.std(values, ddof=1)) if n > 1 else None
            half = T95[n] * sd / np.sqrt(n) if n in T95 else None
            summary.append(dict(method=method, scenario=scene, metric=metric, n=n,
                mean=mean, training_seed_sd=sd,
                ci95_low=mean-half if half is not None else None,
                ci95_high=mean+half if half is not None else None))
    write_csv(out / 'summary_ci95.csv', summary)
    print('Saved', out)


if __name__ == '__main__':
    main()
