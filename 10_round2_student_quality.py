"""Export round-two student validation evidence using archived labels and weights."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from launcher_common import setup, new_output


def main():
    root = setup()
    from semantic.train_peak_student_multiteacher import load_verified, metrics
    from semantic.distill_v22 import arrays_for_split
    from semantic.student_v23 import load_student_v23
    from semantic.physical_semantics_v23 import rule_semantics
    from semantic.prompting import VALID_TRENDS, VALID_BOTTLENECKS
    import torch
    pool = root / 'datasets/peak_teacher_pool_v254'
    paired, audit = load_verified(pool / 'peak_states_interleaved_v254.jsonl',
        [pool / n for n in ['qwen_labels_v254.jsonl', 'qwen_labels_qwen37max.jsonl',
                            'qwen_labels_qwen38flash.jsonl']])
    validation = arrays_for_split(paired, 'validation')
    out = new_output('round2_student_quality')
    reports = {}
    score_names = ['congestion_score', 'communication_pressure', 'computation_pressure']
    for seed in [42, 43]:
        model, checkpoint = load_student_v23(root / f'runs/v254_students/seed{seed}/student_encoder_v23.pt')
        report = metrics(model, validation)
        with torch.no_grad():
            scores, trends, bottlenecks = model(torch.as_tensor(validation[0]))
        report['score_mse_by_name'] = dict(zip(score_names,
            np.mean((scores.numpy() - validation[1]) ** 2, axis=0).tolist()))
        for name, truth, prediction, labels in [
            ('trend', validation[2], trends.argmax(-1).numpy(), VALID_TRENDS),
            ('bottleneck', validation[3], bottlenecks.argmax(-1).numpy(), VALID_BOTTLENECKS)]:
            matrix = np.zeros((len(labels), len(labels)), dtype=int)
            np.add.at(matrix, (truth, prediction), 1)
            report[name]['confusion_matrix_true_rows_predicted_columns'] = matrix.tolist()
            report[name]['class_order'] = labels
        reports[str(seed)] = report
    distributions = {}
    physical_checks = {}
    for split in ['train', 'validation']:
        rows = [(state, label) for state, label in paired if state['dataset_split'] == split]
        distributions[split] = {
            'trend': {name: sum(label['load_trend'] == name for _, label in rows) for name in VALID_TRENDS},
            'bottleneck': {name: sum(label['bottleneck_type'] == name for _, label in rows) for name in VALID_BOTTLENECKS}}
        rules = np.stack([rule_semantics(state)[:3] for state, _ in rows])
        teacher = np.array([[label[name] for name in score_names] for _, label in rows])
        physical_checks[split] = {}
        for i, name in enumerate(score_names):
            value = (float(np.corrcoef(rules[:, i], teacher[:, i])[0, 1])
                     if np.std(rules[:, i]) > 0 and np.std(teacher[:, i]) > 0 else None)
            physical_checks[split][name] = value
    result = dict(source_audit=audit, student_validation=reports,
                  class_distributions=distributions,
                  pearson_correlation_with_fixed_physical_pressure_reference=physical_checks,
                  interpretation='Physical rule agreement is a sanity check, not independently validated ground truth. Max/Flash common-state agreement requires common labels.')
    (out / 'student_quality.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print('Saved', out)


if __name__ == '__main__':
    main()
