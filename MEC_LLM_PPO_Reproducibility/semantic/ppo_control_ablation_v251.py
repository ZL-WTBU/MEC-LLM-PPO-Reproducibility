"""V2.5.1 controlled PPO policy-variance and critic-target-scale experiment.

Paired 2x2 factors:
  baseline:    log_std_init=0,   raw reward
  lowstd:      log_std_init=-2,  raw reward
  rewardnorm:  log_std_init=0,   VecNormalize rewards only
  combined:    log_std_init=-2,  VecNormalize rewards only

This is an *exploratory experiment*; small runs and policy parameter variations
are not proof of improved RL performance or LLM semantic contribution.

Install by merging semantic/ into V2.2 project root (alongside V2.4 code).
Dependencies: stable-baselines3, gymnasium, torch, numpy.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import time
import numpy as np

VARIANTS = {
    'baseline':  {'log_std_init': 0.0, 'reward_normalize': False},
    'lowstd':    {'log_std_init': -2.0, 'reward_normalize': False},
    'rewardnorm':{'log_std_init': 0.0, 'reward_normalize': True},
    'combined':  {'log_std_init': -2.0, 'reward_normalize': True},
}
SUPPORTED_MODES = ('numeric99','zero112','rule112','student_v23')
METRICS = ('total_reward','mean_completed_delay_s','mean_queue_gcycles_per_user',
           'mean_slot_energy_joules_per_user','completed_task_count',
           'offload_mean','offload_boundary_fraction',
           'bandwidth_control_mean','edge_cpu_control_mean')
LOWER_BETTER = {'mean_completed_delay_s','mean_queue_gcycles_per_user',
                'mean_slot_energy_joules_per_user','offload_boundary_fraction'}
# Offload, bandwidth and CPU are behavior reports, not reward objectives.
OUTCOME_METRICS = ('total_reward','mean_completed_delay_s','mean_queue_gcycles_per_user',
                   'mean_slot_energy_joules_per_user','completed_task_count')


def variant_config(name):
    if name not in VARIANTS: raise ValueError('unknown variant: '+str(name))
    return dict(VARIANTS[name])


def _checkpoint_targets(total_timesteps, eval_every, rollout_steps=1024):
    """Exact, post-update evaluation boundaries for SB3 on-policy rollouts.

    Both the training horizon and intervals must be rollout-aligned. Otherwise
    SB3 can overshoot requested timesteps, making group budgets incomparable.
    """
    if total_timesteps <= 0 or eval_every <= 0:
        raise ValueError('positive timesteps and eval_every required')
    if total_timesteps % rollout_steps or eval_every % rollout_steps:
        raise ValueError('timesteps and eval_every must be multiples of n_steps=%s' % rollout_steps)
    targets=list(range(eval_every,total_timesteps+1,eval_every))
    if not targets or targets[-1]!=total_timesteps:
        targets.append(total_timesteps)
    return targets


def _folder(args, variant, mode, seed):
    return Path(args.out)/variant/mode/('seed'+str(seed))


def _evaluation_summary(records):
    if not records: raise ValueError('empty evaluation rows')
    return {key:float(np.mean([row[key] for row in records if row[key] is not None]))
            for key in METRICS}


def _env_for(mode,args):
    from semantic.ppo_diagnostics_v24 import _env_for as create
    return create(mode,args)


def _evaluate(model, mode, seed, eval_seed,args):
    from semantic.ppo_diagnostics_v24 import evaluate_one, _safe_json
    row=evaluate_one(model,mode,seed,eval_seed,args)
    return _safe_json(row)


def _make_train_env(mode,args,variant):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.monitor import Monitor
    # Wrapping after Monitor preserves full native rewards in Monitor metadata.
    env=DummyVecEnv([lambda:Monitor(_env_for(mode,args))])
    if variant_config(variant)['reward_normalize']:
        env=VecNormalize(env,training=True,norm_obs=False,norm_reward=True,
                         clip_reward=10.0,gamma=0.99)
    return env


def _make_ppo(env,mode,seed,args,variant):
    from stable_baselines3 import PPO
    cfg=variant_config(variant)
    return PPO('MlpPolicy',env,seed=seed,device=args.device,
               learning_rate=1e-4,n_steps=1024,batch_size=128,n_epochs=10,
               gamma=.99,gae_lambda=.95,clip_range=.10,ent_coef=.001,
               vf_coef=.5,max_grad_norm=.5,
               policy_kwargs={'net_arch':{'pi':[256,256,128],'vf':[256,256,128]},
                              'log_std_init':cfg['log_std_init']},verbose=0)


def train_one(variant,mode,seed,args):
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize
    folder=_folder(args,variant,mode,seed)
    if (folder/'ppo_model.zip').exists() and not args.overwrite:
        raise FileExistsError(str(folder/'ppo_model.zip')+' exists; use new --out')
    folder.mkdir(parents=True,exist_ok=True)
    env=_make_train_env(mode,args,variant)
    model=_make_ppo(env,mode,seed,args,variant)
    model.set_logger(configure(str(folder),['csv','json']))
    curve=[]

    def record_at(step):
        # Native physical environment, original reward (not normalized):
        rows=[_evaluate(model,mode,seed,s,args) for s in args.curve_seeds]
        result={'step':int(step),**_evaluation_summary(rows)}
        curve.append(result)
        with (folder/'learning_curve.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(result));writer.writeheader();writer.writerows(curve)
        print('CURVE',variant,mode,seed,step,'reward',round(result['total_reward'],2),
              'offload',round(result['offload_mean'],4),flush=True)

    try:
        record_at(0)
        start=time.perf_counter()
        # PPO's BaseCallback._on_step executes BEFORE the rollout update.
        # Train in uninterrupted 1024-aligned chunks, then evaluate AFTER the
        # optimizer update; this avoids a one-rollout lag in learning curves.
        for target_step in _checkpoint_targets(args.timesteps,args.eval_every):
            delta=target_step-int(model.num_timesteps)
            model.learn(total_timesteps=delta,reset_num_timesteps=False)
            if int(model.num_timesteps)!=target_step:
                raise RuntimeError('Unexpected PPO step count: expected %s got %s' %
                                   (target_step,model.num_timesteps))
            record_at(target_step)
            model.save(str(folder/('checkpoint_'+str(target_step))))
        elapsed=time.perf_counter()-start
        model.save(str(folder/'ppo_model'))
        if isinstance(env,VecNormalize):
            env.save(str(folder/'vecnormalize.pkl'))
        cfg=variant_config(variant)
        meta={'variant':variant,'config':cfg,'mode':mode,'seed':seed,
              'timesteps':int(model.num_timesteps),'train_wall_seconds':elapsed,
              'observation_dim':int(env.observation_space.shape[0]),
              'action_dim':int(env.action_space.shape[0]),
              'eval_curve_seeds':args.curve_seeds,'eval_every':args.eval_every,
              'ppo':{'learning_rate':1e-4,'n_steps':1024,'batch_size':128,'n_epochs':10,
                     'gamma':.99,'gae_lambda':.95,'clip_range':.1,'ent_coef':.001,
                     'vf_coef':.5,'max_grad_norm':.5},
              'evaluation_note':'All evaluation rewards are original, unnormalized physical rewards.',
              'action_note':'Standard Gaussian PPO still clips actions at Box bounds; low log_std_init reduces initial sampling variance, not a mathematically squashed Gaussian.',
              'reproducibility_note':'VecNormalize stats saved for future continuation. Observation normalization is disabled and raw evaluation observations are used.'}
        meta['curve_checkpoint_timing']='after_optimizer_update'
        meta['trainer_patch']='v2.5.1.1-post-update-checkpoints'
        meta['training_is_chunked_without_timestep_reset']=True
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        return meta
    finally:
        env.close()


def evaluate(args):
    from stable_baselines3 import PPO
    output=[]
    for variant in args.variants:
        for mode in args.modes:
            for seed in args.train_seeds:
                folder=_folder(args,variant,mode,seed)
                model_path=folder/'ppo_model.zip'
                if not model_path.is_file():
                    raise FileNotFoundError(str(model_path)+' (run --stage train first)')
                model=PPO.load(str(model_path),device=args.device)
                for test_seed in args.eval_seeds:
                    result=_evaluate(model,mode,seed,test_seed,args)
                    result['variant']=variant
                    output.append(result)
                    print('EVAL',variant,mode,seed,test_seed,
                          'reward',round(result['total_reward'],2),flush=True)
    obj={'records':output,'eval_seeds':args.eval_seeds,
         'note':'All raw-reward evaluation; matched seeds, equal timesteps and architecture; only hyperparameters vary in a 2x2 design. Evaluation seeds are exploratory, not final holdout.'}
    destination=Path(args.out)/'ablation_paired_eval.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved',destination)


def summarize(records,reference_mode='rule112'):
    """Within-variant semantic comparison and within-mode hyperparameter changes.

    No CIs with fewer than 5 independent training seeds; never treat repeat
    episodes from one trained policy as independent training replicates.
    """
    if not records:raise ValueError('empty records')
    keyed={}; groups=defaultdict(list)
    for r in records:
        k=(r['variant'],r['mode'],int(r['train_seed']),int(r['eval_seed']))
        if k in keyed:raise ValueError('duplicate '+str(k))
        keyed[k]=r
        groups[(r['variant'],r['mode'])].append(r)
    summary={'experiment':'PPO 2x2 policy sampling variance vs reward normalization',
             'description':{k:variant_config(k) for k in VARIANTS},
             'group_means':{},'paired_benefits':[],'seed_means':{},
             'warning':'Only exploratory evidence. Mean completed delay depends on completed-work volume. Train-seed variability must be reported. No LLM information gain is implied.'}
    for (variant,mode),rows in sorted(groups.items()):
        name=variant+'/'+mode
        summary['group_means'][name]={'count':len(rows),**_evaluation_summary(rows)}
        seed_keys=sorted(set(int(r['train_seed']) for r in rows))
        summary['seed_means'][name]={str(seed):_evaluation_summary([r for r in rows if r['train_seed']==seed]) for seed in seed_keys}
    available={k[:2] for k in keyed}
    def paired_summary(candidate, reference, comparison_type):
        subkeys=sorted(k for k in keyed if k[:2]==candidate and
                       (reference[0],reference[1],*k[2:]) in keyed)
        if not subkeys:return
        benefits={}
        for metric in OUTCOME_METRICS:
            paired=[]
            for k in subkeys:
                refk=(reference[0],reference[1],*k[2:])
                val=keyed[k][metric]; refval=keyed[refk][metric]
                if val is None or refval is None:continue
                paired.append((refval-val) if metric in LOWER_BETTER else (val-refval))
            benefits[metric]={'mean_benefit':float(np.mean(paired)),
                              'wins':int(np.sum(np.array(paired)>0)),
                              'n':len(paired)} if paired else None
        summary['paired_benefits'].append({'type':comparison_type,
              'candidate':candidate[0]+'/'+candidate[1],
              'reference':reference[0]+'/'+reference[1],
              'paired':len(subkeys),'metrics':benefits})

    # Semantic comparisons and training-factor comparisons are independent
    # contrasts. Do NOT use if/elif: it hides all factor comparisons for LLM.
    for variant,mode in sorted(available):
        if mode!=reference_mode and (variant,reference_mode) in available:
            paired_summary((variant,mode),(variant,reference_mode),
                           'semantic_within_variant')
        if variant!='baseline' and ('baseline',mode) in available:
            paired_summary((variant,mode),('baseline',mode),
                           'training_factor_within_mode')

    # Paired factorial interaction: (combined - rewardnorm) -
    # (lowstd - baseline), interpreted in benefit direction for each metric.
    summary['factorial_interactions']={}
    for mode in sorted({m for v,m in available}):
        required={(v,mode) for v in VARIANTS}
        if not required.issubset(available):continue
        basekeys=sorted(k for k in keyed if k[:2]==('baseline',mode) and
                        all((v,mode,*k[2:]) in keyed for v in VARIANTS))
        if not basekeys:continue
        result={'paired':len(basekeys),'metrics':{}}
        for metric in OUTCOME_METRICS:
            diffs=[]
            sgn=-1 if metric in LOWER_BETTER else 1
            for k in basekeys:
                vals={v:keyed[(v,mode,*k[2:])][metric] for v in VARIANTS}
                if any(val is None for val in vals.values()):continue
                diffs.append(sgn*(vals['combined']-vals['rewardnorm']-
                                  vals['lowstd']+vals['baseline']))
            if diffs:
                result['metrics'][metric]={'mean_interaction_benefit':float(np.mean(diffs)),
                                           'n':len(diffs)}
        summary['factorial_interactions'][mode]=result
    return summary


def analyze(args):
    path=Path(args.out)/'ablation_paired_eval.json'
    obj=json.loads(path.read_text(encoding='utf8'))
    summary=summarize(obj['records'],args.reference)
    path=Path(args.out)/'ablation_summary.json'
    path.write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    print('Saved',path)


def parse_args(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=['train','evaluate','analyze'])
    ap.add_argument('--variants',nargs='+',choices=sorted(VARIANTS),default=list(VARIANTS))
    ap.add_argument('--modes',nargs='+',choices=SUPPORTED_MODES,default=['numeric99','rule112','student_v23'])
    ap.add_argument('--student-v23',default=None)
    ap.add_argument('--student-v22',default=None)
    ap.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    ap.add_argument('--curve-seeds',type=int,nargs='+',default=[801,802,803])
    ap.add_argument('--eval-seeds',type=int,nargs='+',default=[921,922,923,924,925])
    ap.add_argument('--timesteps',type=int,default=20480)
    ap.add_argument('--eval-every',type=int,default=10240)
    ap.add_argument('--max-eval-steps',type=int,default=2000)
    ap.add_argument('--out',default='runs/ppo_ablation_v251')
    ap.add_argument('--reference',default='rule112',choices=SUPPORTED_MODES)
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--overwrite',action='store_true',help='Allow overwriting previously trained checkpoints (not recommended).')
    a=ap.parse_args(argv)
    for attr in ('variants','modes','train_seeds','eval_seeds','curve_seeds'):
        v=getattr(a,attr)
        if len(set(v))!=len(v):ap.error('duplicate '+attr)
    if set(a.train_seeds)&(set(a.eval_seeds)|set(a.curve_seeds)):
        ap.error('train seeds must not overlap development/evaluation seeds')
    if set(a.eval_seeds)&set(a.curve_seeds):
        ap.error('evaluation seeds must not overlap learning curve development seeds')
    if a.stage!='analyze' and a.reference not in a.modes:
        ap.error('reference mode must be present')
    if a.stage!='analyze' and 'student_v23' in a.modes and not a.student_v23:
        ap.error('need --student-v23 checkpoint for student_v23')
    if a.timesteps<1 or a.eval_every<1 or a.max_eval_steps<1:ap.error('positive steps required')
    if a.stage=='train':
        try:_checkpoint_targets(a.timesteps,a.eval_every)
        except ValueError as exc:ap.error(str(exc))
    return a


def main(argv=None):
    a=parse_args(argv)
    if a.stage=='train':
        for variant in a.variants:
            for mode in a.modes:
                for seed in a.train_seeds:
                    print('TRAIN',variant,mode,seed,flush=True)
                    train_one(variant,mode,seed,a)
    elif a.stage=='evaluate':evaluate(a)
    else:analyze(a)

if __name__=='__main__':main()
