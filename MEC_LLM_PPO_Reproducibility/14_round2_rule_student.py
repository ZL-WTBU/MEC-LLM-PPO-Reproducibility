"""Train an architecture-matched rule-supervised student and PPO ablation."""
import os
os.environ['MEC_MINIMAL_STORAGE'] = '1'
os.environ['WANDB_MODE'] = 'disabled'
from pathlib import Path
import numpy as np
from launcher_common import setup, execute
root = setup()


def main():
    from semantic.train_peak_student_multiteacher import load_verified
    from semantic.distill_v22 import arrays_for_split
    from semantic.experiment_v23 import train_one
    from semantic.physical_semantics_v23 import rule_semantics
    from semantic.prompting import VALID_TRENDS, VALID_BOTTLENECKS
    folder = root / 'datasets/peak_teacher_pool_v254'
    paired, _ = load_verified(folder / 'peak_states_interleaved_v254.jsonl',
        [folder / name for name in ['qwen_labels_v254.jsonl', 'qwen_labels_qwen37max.jsonl',
                                    'qwen_labels_qwen38flash.jsonl']])
    rule_pairs = []
    names = ['congestion_score', 'communication_pressure', 'computation_pressure']
    for state, _ in paired:
        values = rule_semantics(state)
        label = dict(zip(names, map(float, values[:3])))
        label['load_trend'] = VALID_TRENDS[int(np.argmax(values[3:7]))]
        label['bottleneck_type'] = VALID_BOTTLENECKS[int(np.argmax(values[7:]))]
        rule_pairs.append((state, label))
    train = arrays_for_split(rule_pairs, 'train')
    validation = arrays_for_split(rule_pairs, 'validation')
    students = root / 'runs/round2_rule_students'
    for seed in [42, 43, 44, 45, 46]:
        target = students / f'seed{seed}'
        if (target / 'student_encoder_v23.pt').exists():
            if os.environ.get('MEC_SKIP_COMPLETED'):
                continue
            raise FileExistsError(f'Existing output requires review before rerun: {target}')
        train_one(train, validation, rule_pairs, 'trend_aux_class_balanced',
                  seed, target, 'deterministic_physical_rules',
                  epochs=320, patience=45, supervision_source='deterministic_rule')
    execute('semantic.peak_ppo_v254', [
        '--stage', 'train', '--out', 'runs/round2_rule_student_ppo',
        '--student-per-seed', str(students), '--modes', 'student_v23',
        '--train-seeds', '42', '43', '44', '45', '46',
        '--timesteps', '512000', '--eval-every', '512000', '--device', 'cpu'])


if __name__ == '__main__':
    main()
