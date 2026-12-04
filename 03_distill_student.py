"""Audit known teacher API labels or train a fresh student; never overwrite frozen weights."""
import argparse
from launcher_common import setup,new_output,execute
setup();p=argparse.ArgumentParser()
p.add_argument('--audit-only',action='store_true');p.add_argument('--formal',action='store_true');p.add_argument('--out',default=None)
p.add_argument('--epochs',type=int,default=320);p.add_argument('--patience',type=int,default=45);a=p.parse_args()
out=a.out or str(new_output('student_distillation'))
args=['--stage','audit' if a.audit_only else 'train',
'--states','datasets/peak_teacher_pool_v254/peak_states_interleaved_v254.jsonl',
'--labels','datasets/peak_teacher_pool_v254/qwen_labels_v254.jsonl',
'datasets/peak_teacher_pool_v254/qwen_labels_qwen37max.jsonl',
'datasets/peak_teacher_pool_v254/qwen_labels_qwen38flash.jsonl',
'--out',out,'--train-seeds',*(['41','42','43'] if a.formal else ['44']),
'--epochs',a.epochs,'--patience',a.patience]
execute('semantic.train_peak_student_multiteacher',args)
print('STUDENT_OUTPUT:',out)
