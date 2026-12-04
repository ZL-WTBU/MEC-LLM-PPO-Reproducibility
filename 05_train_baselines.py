"""New SAC or learned-encoder baseline training; default 2048-step smoke."""
import argparse
from launcher_common import setup,new_output,execute
setup();p=argparse.ArgumentParser();p.add_argument('--model',choices=['sac','learned'],default='sac');p.add_argument('--formal',action='store_true');p.add_argument('--seed',type=int,default=42);p.add_argument('--out',default=None);a=p.parse_args()
out=a.out or str(new_output(a.model+'_formal' if a.formal else a.model+'_smoke'))
args=['--stage','train','--out',out,'--train-seeds',a.seed,'--timesteps',512000 if a.formal else 2048,'--eval-every',20480 if a.formal else 2048]
execute('semantic.peak_sac_v255' if a.model=='sac' else 'semantic.peak_learned_encoder_v256',args);print('BASELINE_OUTPUT:',out)
