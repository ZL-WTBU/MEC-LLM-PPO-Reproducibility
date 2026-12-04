"""Train three additional teacher-supervised students using archived API labels."""
from launcher_common import setup, execute
setup()
execute('semantic.train_peak_student_multiteacher', [
    '--stage', 'train',
    '--states', 'datasets/peak_teacher_pool_v254/peak_states_interleaved_v254.jsonl',
    '--labels', 'datasets/peak_teacher_pool_v254/qwen_labels_v254.jsonl',
    'datasets/peak_teacher_pool_v254/qwen_labels_qwen37max.jsonl',
    'datasets/peak_teacher_pool_v254/qwen_labels_qwen38flash.jsonl',
    '--out', 'runs/round2_students', '--train-seeds', '44', '45', '46',
    '--epochs', '320', '--patience', '45'])
