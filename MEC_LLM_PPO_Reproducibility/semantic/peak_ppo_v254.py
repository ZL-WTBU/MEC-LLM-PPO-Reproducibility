"""V2.5.4 matched-seed PPO over nonstationary, heterogeneous synthetic MEC stress.

Stages: train, evaluate, evaluate-existing, analyze.
Requires Gymnasium + SB3 for PPO stages; plain scenario tests do not.
No API calls. All policy variants use same PPO architecture, environment,
training episode order, budget, and reward. Test held-out scenario separately.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from semantic.peak_scenarios_v254 import (PeakMECEnvironment,TRAIN_SCENARIOS,
                                         REPORT_SCENARIOS,SCENARIOS,make_config)

MODES=('numeric99','zero112','rule112','student_v23')
METRICS=('total_reward','mean_queue_gcycles_per_user','mean_energy_joules_per_user_slot',
         'completion_rate','completed_task_count','mean_completed_delay_s',
         'p95_completed_delay_s','peak_queue_gcycles_per_user','mean_offload')


def make_env(mode,student_path=None,scene='reference',training=False,seed=42):
    from semantic.online_compare_v23 import ComparisonMECEnv
    class PeakObservationEnv(ComparisonMECEnv):
        def __init__(self):
            super().__init__(mode,student_v23=student_path,config_module=make_config())
            self.scene=scene
            self.is_training=training
            self.initial_seed=int(seed)
            self.ep=0
            self.base.mec=PeakMECEnvironment(scene)
        def reset(self,*,seed=None,options=None):
            chosen=(TRAIN_SCENARIOS[self.ep % len(TRAIN_SCENARIOS)]
                    if self.is_training else self.scene)
            self.base.mec=PeakMECEnvironment(chosen)
            chosen_seed=int(seed) if seed is not None else self.initial_seed+100003*self.ep
            self.ep+=1
            return super().reset(seed=chosen_seed,options=options)
    return PeakObservationEnv()


def evaluate_policy(model,mode,scene,train_seed,eval_seed,student_path=None):
    env=make_env(mode,student_path,scene,training=False,seed=eval_seed)
    try:
        obs,_=env.reset(seed=eval_seed)
        reward=0.;queues=[];energy=[];delay=[];completed=0;arrived=0;off=[]
        for t in range(500):
            action,_=model.predict(obs,deterministic=True)
            obs,r,terminated,truncated,info=env.step(action)
            reward+=float(r)
            queues.append(float(info['queue_length'])/1e9)
            energy.append(float(info['average_energy']))
            delay.extend(np.asarray(info['completed_task_delays_s'],float).tolist())
            completed+=int(info['completed_task_count'])
            arrived+=int(np.sum(info['task_arrival']))
            off.append(float(np.mean(info['offload_ratio'])))
            if truncated or terminated:break
        if completed+int(info['unfinished_task_count'])!=arrived:
            raise RuntimeError('task conservation failed')
        return {'mode':mode,'scenario':scene,'train_seed':int(train_seed),'eval_seed':int(eval_seed),
                'total_reward':reward,'mean_queue_gcycles_per_user':float(np.mean(queues)),
                'mean_energy_joules_per_user_slot':float(np.mean(energy)),
                'completed_task_count':completed,'arrival_count':arrived,
                'completion_rate':completed/max(arrived,1),
                'mean_completed_delay_s':float(np.mean(delay)) if delay else None,
                'p95_completed_delay_s':float(np.percentile(delay,95)) if delay else None,
                'peak_queue_gcycles_per_user':float(np.max(queues)),
                'mean_offload':float(np.mean(off))}
    finally:env.close()


def _student(args,seed):
    if args.student_per_seed:
        return str(Path(args.student_per_seed)/('seed'+str(seed))/'student_encoder_v23.pt')
    return args.student_v23


def _train_path(out,mode,seed):
    return Path(out)/'models'/mode/('seed'+str(seed))


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    if args.timesteps%1024 or args.eval_every%1024:
        raise ValueError('train horizon and eval interval must be multiples of 1024')
    if args.timesteps<=0 or args.eval_every<=0:raise ValueError('timesteps must be positive')
    for mode in args.modes:
        for seed in args.train_seeds:
            folder=_train_path(args.out,mode,seed);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'ppo_model.zip').exists():
                if __import__('os').environ.get('MEC_SKIP_COMPLETED') and (folder/'metadata.json').exists():
                    continue
                raise FileExistsError(str(folder))
            student=_student(args,seed) if mode=='student_v23' else None
            if mode=='student_v23' and not student:
                raise ValueError('student_v23 requires --student-per-seed or --student-v23')
            env=make_env(mode,student,training=True,seed=seed)
            try:
                model=PPO('MlpPolicy',env,seed=seed,device=args.device,
                    learning_rate=1e-4,n_steps=1024,batch_size=128,n_epochs=10,
                    gamma=.99,gae_lambda=.95,clip_range=.10,ent_coef=.001,
                    vf_coef=.5,max_grad_norm=.5,
                    policy_kwargs={'net_arch':{'pi':[256,256,128],'vf':[256,256,128]},
                                   'log_std_init':0.0},verbose=0)
                model.set_logger(configure(str(folder),['csv']))
                curve=[]
                # Post-optimizer-update records; never evaluate held-out stress here.
                def checkpoint(step):
                    if step==0 or step%args.eval_every==0 or step==args.timesteps:
                        for scene in ('reference','rush_double_peak','bottleneck_switch'):
                            for e in (741,742):
                                d=evaluate_policy(model,mode,scene,seed,e,student)
                                curve.append({'step':step,**d})
                        with (folder/'learning_curve.csv').open('w',newline='',encoding='utf8') as f:
                            w=csv.DictWriter(f,fieldnames=list(curve[0]));w.writeheader();w.writerows(curve)
                        if not __import__('os').environ.get('MEC_MINIMAL_STORAGE'):
                            model.save(str(folder/('checkpoint_'+str(step))))
                checkpoint(0)
                for step in range(1024,args.timesteps+1,1024):
                    model.learn(total_timesteps=1024,reset_num_timesteps=False)
                    if int(model.num_timesteps)!=step:raise RuntimeError('PPO step mismatch')
                    checkpoint(step)
                    if step%args.eval_every==0:print('TRAIN',mode,seed,step,flush=True)
                model.save(str(folder/'ppo_model'))
                meta={'mode':mode,'seed':seed,'timesteps':int(model.num_timesteps),
                      'training_scenarios':list(TRAIN_SCENARIOS),'student_checkpoint':student,
                      'reference_scenario_is_in_training':True,
                      'unseen_joint_stress_entirely_excluded_from_training':True,
                      'PPO':{'n_steps':1024,'n_epochs':10,'log_std_init':0.0,'reward_normalized':False},
                      'data':'Synthetic nonstationary 10-user MEC environment; no real trace claim'}
                (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
            finally:env.close()


def evaluate(args,existing=False):
    from stable_baselines3 import PPO
    records=[]
    for mode in args.modes:
        for seed in args.train_seeds:
            folder=(Path(args.model_root)/args.existing_variant/mode/('seed'+str(seed))
                    if existing else _train_path(args.out,mode,seed))
            target=folder/'ppo_model.zip'
            if not target.exists():raise FileNotFoundError(str(target))
            m=PPO.load(str(target),device=args.device)
            student=_student(args,seed) if mode=='student_v23' else None
            for scene in args.scenarios:
                for e in args.eval_seeds:
                    result=evaluate_policy(m,mode,scene,seed,e,student)
                    records.append(result)
                    print('EVAL',scene,mode,seed,e,'reward',round(result['total_reward'],1),flush=True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    suffix='existing' if existing else 'trained'
    (out/('peak_eval_'+suffix+'.json')).write_text(json.dumps({'records':records,
        'eval_seeds':args.eval_seeds,'scenarios':args.scenarios,
        'warning':'Synthetic stress cases; held-out test must not drive training selection'},
        ensure_ascii=False,indent=2),encoding='utf8')
    with (out/('peak_eval_'+suffix+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    analyze_records(records,out,suffix)


def analyze_records(rows,out,suffix):
    groups=defaultdict(list); keyed={}
    for r in rows:
        groups[(r['scenario'],r['mode'])].append(r)
        key=(r['scenario'],r['mode'],r['train_seed'],r['eval_seed'])
        if key in keyed:raise ValueError('duplicate record')
        keyed[key]=r
    means={f'{s}/{m}':{k:float(np.mean([r[k] for r in rs if r[k] is not None]))
                         for k in METRICS} for (s,m),rs in groups.items()}
    contrast=[]
    for s in sorted({k[0] for k in groups}):
        if (s,'student_v23') not in groups:continue
        for other in ('numeric99','zero112','rule112'):
            if (s,other) not in groups:continue
            paired=[]
            for r in groups[(s,'student_v23')]:
                ref=keyed.get((s,other,r['train_seed'],r['eval_seed']))
                if ref:
                    paired.append({'train_seed':r['train_seed'],'eval_seed':r['eval_seed'],
                        'reward_delta':r['total_reward']-ref['total_reward'],
                        'completion_delta':r['completion_rate']-ref['completion_rate'],
                        'backlog_reduction':ref['mean_queue_gcycles_per_user']-r['mean_queue_gcycles_per_user'],
                        'delay_reduction':ref['mean_completed_delay_s']-r['mean_completed_delay_s']})
            if paired:
                contrast.append({'scenario':s,'student_minus':other,
                    'paired_n':len(paired),
                    'per_training_seed_reward_gain':{str(seed):float(np.mean([x['reward_delta'] for x in paired if x['train_seed']==seed]))
                                                      for seed in sorted(set(x['train_seed'] for x in paired))},
                    'mean_reward_gain':float(np.mean([x['reward_delta'] for x in paired])),
                    'reward_win_fraction':float(np.mean([x['reward_delta']>0 for x in paired])),
                    'mean_completion_gain':float(np.mean([x['completion_delta'] for x in paired])),
                    'mean_backlog_reduction':float(np.mean([x['backlog_reduction'] for x in paired])),
                    'mean_delay_reduction':float(np.mean([x['delay_reduction'] for x in paired]))})
    report={'group_means':means,'paired_student_contrasts':contrast,
            'warning':['Use distinct training seeds as statistical clusters',
                       'Do not choose reported scenarios from test performance',
                       'Keep steady and unseen scenarios; no LLM superiority implied if negative']}
    (out/('peak_summary_'+suffix+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    plot_contrast(contrast,out,suffix)


def plot_contrast(contrast,out,suffix):
    try:import matplotlib.pyplot as plt
    except ImportError:return
    rows=[r for r in contrast if r['student_minus']=='rule112']
    if not rows:return
    fig,ax=plt.subplots(figsize=(10,4.3),layout='constrained')
    yy=np.arange(len(rows)); vals=[r['mean_reward_gain'] for r in rows]
    ax.barh(yy,vals);ax.set_yticks(yy,[r['scenario'] for r in rows]);ax.axvline(0,color='black',linewidth=.8)
    ax.set_xlabel('Paired reward difference: LLM student PPO − rule PPO')
    ax.set_title('True PPO rollout results under every predefined stress scenario')
    ax.grid(axis='x',alpha=.2)
    fig.savefig(out/('student_vs_rule_'+suffix+'.png'),dpi=220,bbox_inches='tight');plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('train','evaluate','evaluate-existing','analyze'),required=True)
    p.add_argument('--out',default='runs/v254_peak_ppo')
    p.add_argument('--model-root',default='runs/ppo_v251_pilot20k_postupdate')
    p.add_argument('--existing-variant',default='baseline')
    p.add_argument('--student-v23',default=None)
    p.add_argument('--student-per-seed',default=None)
    p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    p.add_argument('--train-seeds',nargs='+',type=int,default=[41,42,43])
    p.add_argument('--eval-seeds',nargs='+',type=int,default=[1301,1302,1303,1304,1305])
    p.add_argument('--scenarios',nargs='+',choices=REPORT_SCENARIOS,default=list(REPORT_SCENARIOS))
    p.add_argument('--timesteps',type=int,default=102400)
    p.add_argument('--eval-every',type=int,default=20480)
    p.add_argument('--device',default='cpu')
    p.add_argument('--json',default=None,help='existing peak_eval_*.json for analyze')
    a=p.parse_args(argv)
    if a.stage=='train':train(a)
    elif a.stage=='evaluate':evaluate(a)
    elif a.stage=='evaluate-existing':evaluate(a,existing=True)
    elif a.stage=='analyze':
        if not a.json:raise ValueError('analyze requires --json')
        obj=json.loads(Path(a.json).read_text(encoding='utf8'))
        analyze_records(obj['records'],Path(a.out),'reanalyzed')

if __name__=='__main__':main()
