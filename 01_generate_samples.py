"""Generate fresh synthetic MEC teacher candidate pool; never overwrite original data."""
import argparse
from launcher_common import new_output,execute,setup
setup()
p=argparse.ArgumentParser();p.add_argument('--out',default=None);p.add_argument('--train-per-scene',type=int,default=160);p.add_argument('--val-per-scene',type=int,default=32);p.add_argument('--test-per-scene',type=int,default=32);a=p.parse_args()
out=a.out or str(new_output('teacher_sample_pool'))
execute('semantic.build_peak_teacher_pool_v254',['--out',out,'--train-per-scene',a.train_per_scene,'--val-per-scene',a.val_per_scene,'--test-per-scene',a.test_per_scene]);print('DATA:',out)
