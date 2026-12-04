"""Re-evaluate five frozen policies on 6 conditions, non-destructive; --smoke one condition/seed."""
import argparse
from launcher_common import setup,new_output,execute
setup();p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--out',default=None);a=p.parse_args()
out=a.out or str(new_output('frozen_eval'))
args=['--stage','all','--out',out]
if a.smoke:args+=['--conditions','reference_control','--train-seeds','42','--eval-seeds','1601']
execute('semantic.ood_generalization_v257',args);print('EVALUATION_OUTPUT:',out)
