"""Fresh LLM/Raw/Rule PPO training. Default smoke=2048 steps, --formal=512000."""
import argparse
from launcher_common import setup,new_output,execute
setup();p=argparse.ArgumentParser();p.add_argument('--formal',action='store_true');p.add_argument('--out',default=None)
p.add_argument('--modes',nargs='+',choices=['student_v23','numeric99','rule112','zero112'],default=['student_v23','numeric99','rule112'])
p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cpu')
p.add_argument('--student-per-seed',default='runs/v254_students',help='Directory with seedXX/student_encoder_v23.pt')
a=p.parse_args()
out=a.out or str(new_output('ppo_formal' if a.formal else 'ppo_smoke'))
steps=512000 if a.formal else 2048
execute('semantic.peak_ppo_v254',['--stage','train','--out',out,'--student-per-seed',a.student_per_seed,'--modes',*a.modes,'--train-seeds',a.seed,'--timesteps',steps,'--eval-every',20480 if a.formal else 2048,'--device',a.device]);print('PPO_OUTPUT:',out)
