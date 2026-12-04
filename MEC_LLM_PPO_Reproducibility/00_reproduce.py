"""Rebuild submitted figures, verify saved-model evaluation, or rerun the main test."""
import argparse
import csv
import importlib
import math
import subprocess
import sys
from pathlib import Path

from launcher_common import setup, new_output

ROOT = setup()
PUBLISHED = ROOT / 'outputs/round2_final_evaluation_20261119_112341_342145'


def frozen_smoke():
    from stable_baselines3 import PPO, SAC
    from semantic.peak_ppo_v254 import evaluate_policy
    import semantic.peak_learned_encoder_v256  # Checkpoint extractor class.
    evaluation = importlib.import_module('17_round2_final_evaluation')
    scene = evaluation.SCENES[0]
    train_seed, eval_seed = 42, 1601
    with (PUBLISHED / 'episodes.csv').open(encoding='utf-8-sig', newline='') as handle:
        expected = {row['method']: row for row in csv.DictReader(handle)
                    if row['scenario'] == scene and int(row['train_seed']) == train_seed
                    and int(row['eval_seed']) == eval_seed}
    if len(expected) != 6:
        raise RuntimeError(f'Expected six archived smoke references, got {len(expected)}')
    for method, reference in expected.items():
        mode, model_path, student, algorithm = evaluation.specification(method, train_seed)
        model_class = SAC if algorithm == 'SAC' else PPO
        model = model_class.load(model_path, device='cpu')
        actual = evaluate_policy(model, mode, scene, train_seed, eval_seed, student)
        for metric in ('completion_rate', 'mean_completed_delay_s',
                       'mean_queue_gcycles_per_user', 'mean_energy_joules_per_user_slot'):
            if not math.isclose(actual[metric], float(reference[metric]), rel_tol=2e-5, abs_tol=1e-6):
                raise RuntimeError(f'{method} {metric}: {actual[metric]} != {reference[metric]}')
        print(f'OK {method}: four metrics match the archived reference', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['figures', 'smoke', 'main'], default='figures')
    parser.add_argument('--out', type=Path, help='Output folder for the figures mode')
    args = parser.parse_args()
    if args.mode == 'smoke':
        frozen_smoke()
    elif args.mode == 'main':
        subprocess.run([sys.executable, '-B', str(ROOT / '17_round2_final_evaluation.py')],
                       cwd=ROOT, check=True)
    else:
        out = args.out.resolve() if args.out else new_output('reproduced_manuscript_figures')
        subprocess.run([sys.executable, '-B', str(ROOT / 'manuscript_figures/plot_section4.py'),
                        '--out', str(out)], cwd=ROOT, check=True)
        print('Reproduced figures:', out / 'figures', flush=True)


if __name__ == '__main__':
    main()
