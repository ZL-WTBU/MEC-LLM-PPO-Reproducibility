"""Paired PPO interface and experiment runner; test rollouts require SB3.

Pre-PPO recommendation: use --stage smoke-train --timesteps 2048.
Do not cite smoke runs as evidence of MEC performance or generalization.
All semantic modes expose the same 112D input; numeric99 is secondary.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import time
import numpy as np

from semantic.online_compare_v23 import ComparisonMECEnv,MODES

DEFAULT_MODES=('zero112','rule112','student_v22','student_v23','hybrid_rule_trend')


def make_env(mode,args):
    return ComparisonMECEnv(mode,student_v22=args.student_v22,student_v23=args.student_v23)


def train_one(mode,seed,args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    import torch,stable_baselines3
    env=Monitor(make_env(mode,args))
    try:
        policy_kwargs={'net_arch':{'pi':[256,256,128],'vf':[256,256,128]}}
        model=PPO('MlpPolicy',env,seed=seed,device=args.device,
            learning_rate=1e-4,n_steps=1024,batch_size=128,n_epochs=10,
            gamma=.99,gae_lambda=.95,clip_range=.10,ent_coef=.001,
            vf_coef=.5,max_grad_norm=.5,policy_kwargs=policy_kwargs,verbose=0)
        t0=time.perf_counter();model.learn(total_timesteps=args.timesteps)
        folder=Path(args.out)/mode/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
        model.save(str(folder/'ppo_model'))
        meta={'mode':mode,'seed':seed,'timesteps':int(model.num_timesteps),
              'observation_dim':int(env.observation_space.shape[0]),
              'action_dim':int(env.action_space.shape[0]),
              'train_wall_seconds':time.perf_counter()-t0,
              'torch':torch.__version__,'sb3':stable_baselines3.__version__,
              'policy_kwargs':policy_kwargs,'python':platform.python_version(),
              'note':'No paid LLM calls; only interface/smoke if timesteps small.'}
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        return meta
    finally:env.close()


def eval_episode(mode,model,seed,args):
    env=make_env(mode,args)
    try:
        obs,_=env.reset(seed=seed)
        rewards=[];queues=[];energy=[];sum_delay=0.;completed=0;steps=0
        for steps in range(1,20001):
            action,_=model.predict(obs,deterministic=True)
            obs,reward,terminated,truncated,info=env.step(action)
            rewards.append(float(reward));queues.append(float(info['queue_length']));energy.append(float(info['average_energy']))
            delays=np.asarray(info['completed_task_delays_s'],dtype=np.float64)
            sum_delay+=float(delays.sum());completed+=len(delays)
            if terminated or truncated:break
        if steps>=20000:raise RuntimeError('evaluation exceeded episode safety cap')
        return {'mode':mode,'train_seed':args.current_train_seed,'eval_seed':seed,'steps':steps,
                'total_reward':sum(rewards),'mean_queue_cycles_per_user':float(np.mean(queues)),
                'mean_slot_energy_joules_per_user':float(np.mean(energy)),
                'completed_task_count':completed,
                'mean_completed_delay_s':(sum_delay/completed if completed else None),
                'unfinished_task_count_at_end':int(info['unfinished_task_count'])}
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('smoke-train','evaluate'))
    p.add_argument('--student-v22',default=None)
    p.add_argument('--student-v23',default=None)
    p.add_argument('--modes',nargs='+',choices=MODES,default=DEFAULT_MODES)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    p.add_argument('--eval-seeds',type=int,nargs='+',default=[901,902,903,904,905])
    p.add_argument('--timesteps',type=int,default=2048)
    p.add_argument('--device',default='cpu')
    p.add_argument('--out',default='runs/ppo_compare_v23')
    args=p.parse_args()
    if len(set(args.modes))!=len(args.modes):p.error('duplicate modes')
    if len(set(args.train_seeds))!=len(args.train_seeds):p.error('duplicate train seeds')
    if len(set(args.eval_seeds))!=len(args.eval_seeds):p.error('duplicate eval seeds')
    if set(args.train_seeds)&set(args.eval_seeds):p.error('train and evaluation seeds overlap')
    if args.timesteps<1:p.error('timesteps must be positive')
    if args.stage=='smoke-train':
        for mode in args.modes:
            for seed in args.train_seeds:
                print('TRAIN',mode,seed,flush=True)
                print(json.dumps(train_one(mode,seed,args),ensure_ascii=False),flush=True)
    else:
        from stable_baselines3 import PPO
        records=[]
        for mode in args.modes:
            for train_seed in args.train_seeds:
                model_path=Path(args.out)/mode/f'seed{train_seed}'/'ppo_model.zip'
                if not model_path.exists():raise FileNotFoundError(model_path)
                model=PPO.load(str(model_path),device=args.device)
                args.current_train_seed=train_seed
                for eval_seed in args.eval_seeds:
                    row=eval_episode(mode,model,eval_seed,args)
                    records.append(row)
                    print('EVAL',mode,train_seed,eval_seed,'reward',row['total_reward'],flush=True)
        out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
        (out/'paired_eval.json').write_text(json.dumps({
            'records':records,'evaluation_seeds':args.eval_seeds,
            'note':'Paired-seed evaluation; do not cherry-pick. Report reward, completed delays, completion count, queues, and energy together.'},ensure_ascii=False,indent=2),encoding='utf8')
        print('Saved',out/'paired_eval.json')

if __name__=='__main__':main()
