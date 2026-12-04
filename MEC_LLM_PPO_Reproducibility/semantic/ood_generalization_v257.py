"""V2.5.7 read-only out-of-distribution evaluation of five frozen MEC policies.

Do NOT train or modify checkpoints. Do NOT overwrite V2.5.4/V2.5.6 evaluations.
Workload holdout, channel noise, mobility, and fixed-slot active-user conditions.
Active-user experiments keep 10 device slots / 99D observations / 12D actions.
All conditions are synthetic; do not call them field trials.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from semantic.peak_scenarios_v254 import PeakMECEnvironment, make_config

# Fixed definitions. The only trained-network shift is in the *environment*.
CONDITIONS = {
    'reference_control': {
        'base_scene': 'reference',
        'description': 'Unmodified 10-user reference; regression control',
        'type': 'in_distribution_control',
    },
    'unseen_joint_stress': {
        'base_scene': 'unseen_joint_stress',
        'description': 'Entirely held-out joint high uplink/compute workload and interference',
        'type': 'unseen_workload',
    },
    'channel_noise_x4': {
        'base_scene': 'reference', 'noise_multiplier': 4.0,
        'description': 'Reference workload with 4x baseline channel noise power density',
        'type': 'channel',
    },
    'high_mobility': {
        'base_scene': 'reference', 'min_speed': 8.0, 'max_speed': 15.0,
        'description': 'Reference workload with device speeds 8-15 m/s (base 1-5 m/s)',
        'type': 'mobility',
    },
    'active_users_8': {
        'base_scene': 'reference', 'active_users': 8,
        'description': '8 users generating tasks within a fixed 10-device simulator',
        'type': 'active_user_count',
    },
    'active_users_6': {
        'base_scene': 'reference', 'active_users': 6,
        'description': '6 users generating tasks within a fixed 10-device simulator',
        'type': 'active_user_count',
    },
}

METHODS = {
    'student_v23': ('PPO', 'LLM-PPO'),
    'numeric99': ('PPO', 'Raw-PPO'),
    'rule112': ('PPO', 'Rule-PPO'),
    'learned112': ('PPO', 'LearnedEncoder-PPO'),
    'sac_numeric99': ('SAC', 'SAC'),
}
METRICS = ('completion_rate', 'total_reward', 'mean_queue_gcycles_per_user',
           'mean_completed_delay_s', 'mean_energy_joules_per_user_slot',
           'peak_queue_gcycles_per_user', 'mean_offload')


class ActiveArrivalMask:
    """Zero *generated tasks*, not physical devices, in inactive slots."""
    def __init__(self, generator, total_users, active_users, episode_seed):
        if not 1 <= active_users <= total_users:
            raise ValueError('Active users outside [1, total_users]')
        self.generator = generator
        indices = np.random.default_rng(int(episode_seed) + 1109).permutation(total_users)
        mask = np.zeros(total_users, dtype=bool)
        mask[indices[:active_users]] = True
        self.mask = mask

    def generate(self, arrival_rate):
        batch = self.generator.generate(arrival_rate)
        for name in ('arrival', 'data_size', 'cpu_cycles'):
            a = np.asarray(batch[name]).copy()
            a[~self.mask] = 0
            batch[name] = a
        return batch


class ConditionMECEnvironment(PeakMECEnvironment):
    """Same MEC physics and reward as V2.5.4, with eval-only parameters."""
    def __init__(self, condition):
        if condition not in CONDITIONS:
            raise ValueError('Unknown condition: ' + str(condition))
        self.condition = condition
        spec = CONDITIONS[condition]
        super().__init__(spec['base_scene'])
        self.config.NOISE_DENSITY *= float(spec.get('noise_multiplier', 1.0))
        if 'min_speed' in spec:
            self.config.MIN_SPEED = float(spec['min_speed'])
            self.config.MAX_SPEED = float(spec['max_speed'])

    def _initialize_rng(self, seed):
        super()._initialize_rng(seed)
        active = CONDITIONS[self.condition].get('active_users')
        if active is not None:
            self.task_generator = ActiveArrivalMask(
                self.task_generator, self.num_users, int(active), int(seed))


def make_condition_env(mode, student_path, condition):
    # Delayed import: 'check' and report stages work without SB3/Gymnasium.
    from semantic.online_compare_v23 import ComparisonMECEnv

    class FrozenOODObservationEnv(ComparisonMECEnv):
        def __init__(self):
            super().__init__(mode, student_v23=student_path, config_module=make_config())
            self.base.mec = ConditionMECEnvironment(condition)

        def reset(self, *, seed=None, options=None):
            # Fresh simulator for each independent evaluation episode.
            self.base.mec = ConditionMECEnvironment(condition)
            return super().reset(seed=seed, options=options)

    return FrozenOODObservationEnv()


def rollout(model, mode, condition, train_seed, eval_seed, student_path=None):
    env = make_condition_env(mode, student_path, condition)
    try:
        observation, _ = env.reset(seed=eval_seed)
        reward = 0.0
        queues, energies, delays, offload = [], [], [], []
        arrived, completed = 0, 0
        for _ in range(500):
            action, _ = model.predict(observation, deterministic=True)
            observation, r, terminated, truncated, info = env.step(action)
            reward += float(r)
            queues.append(float(info['queue_length']) / 1e9)
            energies.append(float(info['average_energy']))
            delays.extend(np.asarray(info['completed_task_delays_s'], float).tolist())
            completed += int(info['completed_task_count'])
            arrived += int(np.sum(info['task_arrival']))
            offload.append(float(np.mean(info['offload_ratio'])))
            if terminated or truncated:
                break
        if completed + int(info['unfinished_task_count']) != arrived:
            raise RuntimeError('Task conservation violation in ' + condition)
        return {
            'condition': condition, 'scenario': condition,
            'base_scene': CONDITIONS[condition]['base_scene'],
            'condition_type': CONDITIONS[condition]['type'],
            'mode': mode, 'train_seed': int(train_seed), 'eval_seed': int(eval_seed),
            'total_reward': reward,
            'mean_queue_gcycles_per_user': float(np.mean(queues)),
            'mean_energy_joules_per_user_slot': float(np.mean(energies)),
            'completed_task_count': completed, 'arrival_count': arrived,
            'completion_rate': completed / max(arrived, 1),
            'mean_completed_delay_s': float(np.mean(delays)) if delays else None,
            'p95_completed_delay_s': float(np.percentile(delays, 95)) if delays else None,
            'peak_queue_gcycles_per_user': float(np.max(queues)),
            'mean_offload': float(np.mean(offload)),
        }
    finally:
        env.close()


def model_files(args):
    result = {}
    for method in METHODS:
        for seed in args.train_seeds:
            if method == 'sac_numeric99':
                file = Path(args.sac_root) / 'models' / 'sac_numeric99' / f'seed{seed}' / 'sac_model.zip'
            elif method == 'learned112':
                file = Path(args.learned_root) / 'models' / 'learned112' / f'seed{seed}' / 'ppo_model.zip'
            else:
                file = Path(args.ppo_root) / 'models' / method / f'seed{seed}' / 'ppo_model.zip'
            result[(method, seed)] = file
    return result


def student_file(args, seed):
    return Path(args.student_root) / f'seed{seed}' / 'student_encoder_v23.pt'


def verify_inputs(args):
    missing = []
    for item in model_files(args).values():
        if not item.is_file():
            missing.append(str(item))
    for seed in args.train_seeds:
        p = student_file(args, seed)
        if not p.is_file():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError('Missing pretrained weights (no retraining):\n' + '\n'.join(missing))
    print('CHECK OK: five methods,', len(args.train_seeds), 'training seeds,',
          len(args.conditions), 'test conditions,', len(args.eval_seeds), 'evaluation seeds.')
    print('Expected records:', len(METHODS) * len(args.train_seeds) *
          len(args.conditions) * len(args.eval_seeds))
    print('Existing models will be loaded ONLY; no train()/learn() calls.')


def read_jsonl(path):
    seen = {}
    if not path.exists():
        return seen
    with path.open(encoding='utf-8') as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (row['condition'], row['mode'], int(row['train_seed']), int(row['eval_seed']))
            except (ValueError, KeyError) as ex:
                raise ValueError(f'Corrupt result at {path}:{lineno}; do not silently skip it') from ex
            if key in seen:
                raise ValueError('Duplicate record in JSONL: ' + str(key))
            seen[key] = row
    return seen


def evaluate(args):
    verify_inputs(args)
    # Refuse appending data from a different seed/condition plan.
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / 'plan.json'
    plan = {'conditions': list(args.conditions), 'train_seeds': list(args.train_seeds),
            'eval_seeds': list(args.eval_seeds), 'methods': list(METHODS),
            'conditions_definition': CONDITIONS,
            'project': 'synthetic 10-device MEC, fixed 99D observation / 12D action',
            'note': 'Frozen pretrained policies; no new training'}
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != plan:
            raise ValueError('Output folder has a DIFFERENT evaluation plan; choose --out anew')
    else:
        config_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding='utf-8')

    file = folder / 'records.jsonl'
    previous = read_jsonl(file)
    from stable_baselines3 import PPO, SAC
    files = model_files(args)
    for mode, (algorithm, label) in METHODS.items():
        for train_seed in args.train_seeds:
            checkpoint = files[(mode, train_seed)]
            is_complete = all((condition, mode, train_seed, es) in previous
                              for condition in args.conditions for es in args.eval_seeds)
            if is_complete:
                print('SKIP completed:', label, train_seed, flush=True)
                continue
            model = (SAC if algorithm == 'SAC' else PPO).load(str(checkpoint), device=args.device)
            obs_mode = 'numeric99' if mode in ('sac_numeric99', 'learned112') else mode
            student = str(student_file(args, train_seed)) if mode == 'student_v23' else None
            for condition in args.conditions:
                for es in args.eval_seeds:
                    key = (condition, mode, train_seed, es)
                    if key in previous:
                        continue
                    row = rollout(model, obs_mode, condition, train_seed, es, student)
                    # Record model identity independently of input observation mode.
                    row['mode'] = mode
                    with file.open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                        stream.flush()
                    previous[key] = row
                    print('OOD', condition, label, train_seed, es,
                          'completion', round(row['completion_rate'], 4), flush=True)
    report(args)


def save_csv(path, rows):
    if not rows:
        raise ValueError('Empty result table: ' + str(path))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(args):
    folder = Path(args.out)
    items = read_jsonl(folder / 'records.jsonl')
    expected = {(c, m, s, e) for c in args.conditions for m in METHODS
                for s in args.train_seeds for e in args.eval_seeds}
    if set(items) != expected:
        missing = sorted(expected - set(items))
        unexpected = sorted(set(items) - expected)
        raise ValueError(f'Incomplete/mismatched experiment: missing {len(missing)} {missing[:3]}, '
                         f'unexpected {len(unexpected)} {unexpected[:3]}')
    rows = [items[key] for key in sorted(items)]
    per_seed = []
    summary = []
    paired = []
    for condition in args.conditions:
        for mode in METHODS:
            data = [r for r in rows if r['condition'] == condition and r['mode'] == mode]
            for s in args.train_seeds:
                batch = [r for r in data if r['train_seed'] == s]
                result = {'condition': condition, 'method': METHODS[mode][1], 'train_seed': s,
                          'n_eval_seeds': len(batch)}
                for metric in METRICS:
                    nums = [float(r[metric]) for r in batch if r[metric] is not None]
                    result[metric] = float(np.mean(nums)) if nums else None
                per_seed.append(result)
            rsum = {'condition': condition, 'method': METHODS[mode][1],
                    'type': CONDITIONS[condition]['type'],
                    'n_training_seeds': len(args.train_seeds), 'n_records': len(data)}
            for metric in METRICS:
                nums = [float(r[metric]) for r in data if r[metric] is not None]
                rsum[metric] = float(np.mean(nums)) if nums else None
            summary.append(rsum)
        for baseline in METHODS:
            if baseline == 'student_v23':
                continue
            for seed in args.train_seeds:
                for es in args.eval_seeds:
                    llm = items[(condition, 'student_v23', seed, es)]
                    ref = items[(condition, baseline, seed, es)]
                    paired.append({'condition': condition, 'baseline': METHODS[baseline][1],
                                   'train_seed': seed, 'eval_seed': es,
                                   'completion_diff_pp': 100.0 * (llm['completion_rate'] - ref['completion_rate']),
                                   'reward_diff': llm['total_reward'] - ref['total_reward'],
                                   'queue_reduction': ref['mean_queue_gcycles_per_user'] - llm['mean_queue_gcycles_per_user'],
                                   'energy_reduction': ref['mean_energy_joules_per_user_slot'] - llm['mean_energy_joules_per_user_slot']})
    save_csv(folder / 'records.csv', rows)
    save_csv(folder / 'condition_method_summary.csv', summary)
    save_csv(folder / 'condition_method_train_seed_means.csv', per_seed)
    save_csv(folder / 'paired_differences.csv', paired)
    (folder / 'coverage.json').write_text(json.dumps({
        'n_records': len(rows), 'expected_records': len(expected),
        'conditions': list(args.conditions), 'methods': [x[1] for x in METHODS.values()],
        'train_seeds': list(args.train_seeds), 'eval_seeds': list(args.eval_seeds),
        'condition_definitions': CONDITIONS,
        'limitations': [
            'All scenarios synthetic, no external traces',
            'Active user variations use fixed 10 physical device slots, not a different network input dimension',
            'Independent training clusters count is two, not number of evaluation records',
            'The held-out condition must not be used to select hyperparameters or checkpoints',
        ],
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    print('REPORT OK:', len(rows), 'records,', len(summary), 'method means,',
          len(paired), 'matched differences.', flush=True)
    return folder


def pack(args):
    folder = report(args)
    result = folder / 'MEC_V257_Generalization_Results.zip'
    with ZipFile(result, 'w', ZIP_DEFLATED, compresslevel=6) as z:
        for name in ('plan.json', 'records.jsonl', 'records.csv', 'condition_method_summary.csv',
                     'condition_method_train_seed_means.csv', 'paired_differences.csv',
                     'coverage.json'):
            z.write(folder / name, arcname=name)
    with ZipFile(result, 'r') as z:
        error = z.testzip()
    if error:
        raise RuntimeError('Archive CRC check failed: ' + error)
    print('ZIP READY:', result.resolve(), '\nSize KB:', round(result.stat().st_size / 1024, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('check', 'evaluate', 'report', 'pack', 'all'), default='all')
    p.add_argument('--out', default='runs/v257_generalization')
    p.add_argument('--ppo-root', default='runs/v254_peak_ppo_512k')
    p.add_argument('--sac-root', default='runs/v255_sac_512k')
    p.add_argument('--learned-root', default='runs/v256_learned112_512k')
    p.add_argument('--student-root', default='runs/v254_students')
    p.add_argument('--train-seeds', type=int, nargs='+', default=[42, 43])
    p.add_argument('--eval-seeds', type=int, nargs='+', default=[1601, 1602, 1603, 1604, 1605])
    p.add_argument('--conditions', nargs='+', choices=tuple(CONDITIONS), default=list(CONDITIONS))
    p.add_argument('--device', default='cpu')
    args = p.parse_args(argv)
    for attr in ('train_seeds', 'eval_seeds', 'conditions'):
        values = getattr(args, attr)
        if len(set(values)) != len(values):
            raise ValueError('Duplicate parameter values: ' + attr)
    if args.stage == 'check':
        verify_inputs(args)
    elif args.stage == 'evaluate':
        evaluate(args)
    elif args.stage == 'report':
        report(args)
    elif args.stage == 'pack':
        pack(args)
    else:
        evaluate(args)
        pack(args)


if __name__ == '__main__':
    main()
