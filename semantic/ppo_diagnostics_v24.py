"""V2.4 reproducible PPO control diagnostics and semantic-isolation experiment.

Stages:
  inspect-existing : read V2.3 PPO weights, evaluate actions/reward breakdown
  train            : train fresh matched-budget PPO policies; save progress.csv,
                     independent periodic learning curve and checkpoints
  evaluate         : evaluate new saved policies on predeclared seeds

No online cloud calls, no changes to the 170 teacher labels, no reward shaping.
The diagnostic does not automatically claim LLM benefits, regardless of outcomes.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np

MODES=('numeric99','zero112','rule112','student_v22','student_v23','hybrid_rule_trend')
MEASURES=(
  'total_reward','mean_queue_gcycles_per_user','mean_slot_energy_joules_per_user',
  'completed_task_count','unfinished_task_count_at_end','mean_completed_delay_s',
  'offload_mean','offload_std','bandwidth_control_mean','edge_cpu_control_mean',
  'offload_boundary_fraction','estimated_delay_proxy_clip_fraction',
)
REWARD_KEYS=('estimated_delay','energy','backlog','positive_edge_growth',
             'bandwidth_reservation','cpu_reservation')


def _env_for(mode,args):
    # All Gym / student-dependent imports are deferred so pure-JSON diagnosis
    # and action-probe tests also run in environments without Gymnasium.
    from semantic.online_compare_v23 import ComparisonMECEnv
    if mode in ('numeric99','zero112','rule112','student_v22','student_v23','hybrid_rule_trend'):
        return ComparisonMECEnv(mode,student_v22=args.student_v22,student_v23=args.student_v23)
    raise ValueError('unknown mode')


def evaluate_one(model,mode,train_seed,eval_seed,args,intervention=None):
    """Record physical outcomes AND policy actions; use deterministic policy.

    A zero-semantic intervention, if explicitly requested, is an out-of-
    distribution diagnostic rather than causal proof of LLM information gain.
    """
    from semantic.action_probe_v24 import conservation_error
    env=_env_for(mode,args)
    try:
        obs,_=env.reset(seed=eval_seed)
        rewards=[];queues=[];energy=[];actions=[];all_terms=defaultdict(float)
        n=env.base.num_users
        completion_sum=0.;completed=0;arrived=0;unfinished=0
        frac_clip=[];conservation_rel=defaultdict(float)
        bw_reserved=[];cpu_reserved=[];offload_executed=[]
        for step in range(1,args.max_eval_steps+1):
            obs_policy=np.asarray(obs,dtype=np.float32).copy()
            if intervention == 'zero_semantics':
                if obs_policy.size!=112:raise ValueError('zero semantics requires 112-dimensional observation')
                obs_policy[99:]=0.
            a,_=model.predict(obs_policy,deterministic=True)
            a=np.asarray(a,dtype=np.float64).reshape(-1)
            if a.shape!=(n+2,) or not np.isfinite(a).all():
                raise RuntimeError('nonfinite or incompatible policy action')
            actions.append(a.copy())
            obs,r,terminated,truncated,info=env.step(a)
            rewards.append(float(r));queues.append(float(info['queue_length'])/1e9)
            energy.append(float(info['average_energy']))
            delays=np.asarray(info['completed_task_delays_s'],dtype=float)
            completed+=len(delays);completion_sum+=float(delays.sum())
            arrived+=int(np.sum(info['task_arrival']))
            unfinished=int(info['unfinished_task_count'])
            for key in REWARD_KEYS:all_terms[key]+=float(info['reward_terms'][key])
            bw_reserved.append(float(info['bandwidth_reserved_fraction']))
            cpu_reserved.append(float(info['edge_cpu_reserved_fraction']))
            offload_executed.append(float(np.mean(info['offload_ratio'])))
            arr=np.asarray(info['task_arrival'],dtype=bool)
            if np.any(arr):
                frac_clip.append(float(np.mean(np.asarray(info['estimated_task_delay_s'])[arr] >= (
                    env.cfg.MAX_DELAY_PROXY_S - 1e-8))))
            relative,_=conservation_error(info['conservation'],{
                'local':env.base.mec.cumulative_local_arrived_cycles,
                'edge':env.base.mec.cumulative_edge_arrived_cycles,
                'transmission':env.base.mec.cumulative_transmit_arrived_bytes,
            },n)
            for key,val in relative.items():conservation_rel[key]=max(conservation_rel[key],val)
            if terminated or truncated:break
        else:
            raise RuntimeError('Policy evaluation hit max_eval_steps without environment termination')
        a=np.stack(actions)
        if completed+unfinished!=arrived:raise RuntimeError('task counts do not conserve')
        if max(conservation_rel.values(),default=0)>1e-8:
            raise RuntimeError('physical mass/workload conservation exceeds tolerance')
        return {'mode':mode,'train_seed':int(train_seed),'eval_seed':int(eval_seed),
                'steps':len(rewards),'intervention':intervention,
                'total_reward':float(sum(rewards)),
                'mean_queue_gcycles_per_user':float(np.mean(queues)),
                'mean_slot_energy_joules_per_user':float(np.mean(energy)),
                'completed_task_count':completed,
                'unfinished_task_count_at_end':unfinished,
                'total_task_arrivals':arrived,
                'mean_completed_delay_s':completion_sum/completed if completed else None,
                'offload_mean':float(np.mean(a[:,:n])),
                'offload_std':float(np.std(a[:,:n])),
                'offload_temporal_mean_std':float(np.mean(np.std(a[:,:n],axis=0))),
                'bandwidth_control_mean':float(np.mean(a[:,n])),
                'bandwidth_control_std':float(np.std(a[:,n])),
                'edge_cpu_control_mean':float(np.mean(a[:,n+1])),
                'edge_cpu_control_std':float(np.std(a[:,n+1])),
                'offload_boundary_fraction':float(np.mean((a[:,:n]<.025)|(a[:,:n]>.975))),
                'bandwidth_boundary_fraction':float(np.mean((a[:,n]<.025)|(a[:,n]>.975))),
                'edge_cpu_boundary_fraction':float(np.mean((a[:,n+1]<.025)|(a[:,n+1]>.975))),
                'mean_bandwidth_reserved_fraction':float(np.mean(bw_reserved)),
                'mean_edge_cpu_reserved_fraction':float(np.mean(cpu_reserved)),
                'estimated_delay_proxy_clip_fraction':float(np.mean(frac_clip)) if frac_clip else 0.,
                'reward_terms_sum':dict(all_terms),
                'reward_terms_fraction_of_total_penalty':{
                    k:float(v/max(1e-12,sum(all_terms.values()))) for k,v in all_terms.items()},
                'conservation_max_relative':dict(conservation_rel),
                'observation_dim':int(env.observation_space.shape[0]),
                'action_dim':int(env.action_space.shape[0]),
                'action_trace':a.astype(np.float32)}
    finally:env.close()


def summary_of_records(records,reference='rule112'):
    if not records:return {'records':0}
    groups=defaultdict(list);maps={};traces={}
    for r in records:
        mode=r['mode'];key=(r['train_seed'],r['eval_seed'],r['intervention'])
        if (mode,key) in maps:raise ValueError('duplicate policy evaluation tuple')
        groups[mode].append(r);maps[(mode,key)]=r
        if 'action_trace' in r:traces[(mode,key)]=r['action_trace']
    output={'records':len(records),'per_mode':{},'paired_reference':reference,'paired':{}}
    for mode,rows in groups.items():
        output['per_mode'][mode]={k:float(np.mean([r[k] for r in rows if r.get(k) is not None]))
                    for k in MEASURES if any(r.get(k) is not None for r in rows)}
        output['per_mode'][mode]['mean_reward_component_fractions']={k:float(np.mean([
            r['reward_terms_fraction_of_total_penalty'][k] for r in rows])) for k in REWARD_KEYS}
    keys={key for mode,key in maps if mode==reference and key[2] is None}
    for mode in groups:
        if mode==reference:continue
        keyset={key for m,key in maps if m==mode and key[2] is None}
        paired=keys & keyset
        if not paired:continue
        diffs={}
        for k in ('total_reward','mean_queue_gcycles_per_user','completed_task_count',
                  'mean_slot_energy_joules_per_user','mean_completed_delay_s'):
            items=[(maps[(mode,key)][k]-maps[(reference,key)][k]) for key in paired
                    if maps[(mode,key)].get(k) is not None and maps[(reference,key)].get(k) is not None]
            if items:diffs[k+'_candidate_minus_reference']=float(np.mean(items))
        action_diffs=[]
        for key in paired:
            if (mode,key) in traces and (reference,key) in traces:
                a=traces[(mode,key)];b=traces[(reference,key)]
                if a.shape!=b.shape:raise ValueError('paired action trace length mismatch')
                # Warning: different policies induce different states after t=1;
                # this is a TRAJECTORY comparison, not a same-state intervention.
                action_diffs.append(float(np.mean(np.abs(a-b))))
        output['paired'][mode]={'pairs':len(paired),**diffs,
                'mean_absolute_action_difference_vs_reference':float(np.mean(action_diffs)) if action_diffs else None}
    output['caveat']='Paired action differences occur on diverging trajectories; no same-state causal attribution.'
    return output


def _safe_json(record):
    return {k:v for k,v in record.items() if k!='action_trace'}


def _save_evaluation(rows,out,reference):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    report={'records':[_safe_json(r) for r in rows],
            'summary':summary_of_records(rows,reference),
            'warnings':['Completion delay is observed; estimated_delay is a reward proxy.',
                        'Evaluation seeds used for exploratory diagnosis are not final holdout.',
                        'Reward-component fractions diagnose reward dominance; not causal semantics.',
                        'No LLM performance claim without multi-seed, multi-scenario gains.']}
    (out/'policy_action_diagnostics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    # Keep the original V2.3 paired-analysis contract, without altering its code.
    canonical=[]
    for r in rows:
        if r.get('intervention') is not None:continue
        canonical.append({k:r[k] for k in ('mode','train_seed','eval_seed','steps',
          'total_reward','mean_slot_energy_joules_per_user','completed_task_count',
          'mean_completed_delay_s','unfinished_task_count_at_end')} | {
          'mean_queue_cycles_per_user':r['mean_queue_gcycles_per_user']*1e9})
    (out/'paired_eval.json').write_text(json.dumps({
        'records':canonical,
        'evaluation_seeds':sorted(set(r['eval_seed'] for r in rows)),
        'note':'V2.4 re-evaluation of saved PPO policies; same physical environment and deterministic policy evaluation.'},
        ensure_ascii=False,indent=2),encoding='utf8')
    return report


def run_existing(args):
    from stable_baselines3 import PPO
    rows=[]
    for mode in args.modes:
        for seed in args.train_seeds:
            path=Path(args.model_root)/mode/f'seed{seed}'/'ppo_model.zip'
            if not path.exists():raise FileNotFoundError(str(path)+'; use already-trained models')
            model=PPO.load(str(path),device=args.device)
            for ev in args.eval_seeds:
                row=evaluate_one(model,mode,seed,ev,args)
                rows.append(row)
                print('DIAG',mode,seed,ev,'reward',round(row['total_reward'],3),
                      'offload',round(row['offload_mean'],3),flush=True)
    report=_save_evaluation(rows,args.out,args.reference)
    print('Saved',Path(args.out)/'policy_action_diagnostics.json')
    return report



def run_same_state_actions(args):
    """Probe trained policies on IDENTICAL fixed-control trajectories.

    The reference driving action is the same for every environment, so each
    policy observes the same physical state and causal history at each slot.
    These actions are only *predicted*, never applied. This is a state-matched
    behavioral separation diagnostic, not an outcome comparison.
    """
    from stable_baselines3 import PPO
    from semantic.online_compare_v23 import ComparisonMECEnv
    models={}
    for mode in args.modes:
        for train_seed in args.train_seeds:
            path=Path(args.model_root)/mode/f'seed{train_seed}'/'ppo_model.zip'
            if not path.exists():raise FileNotFoundError(path)
            models[(mode,train_seed)]=PPO.load(str(path),device=args.device)
    seed_reports=[]
    for eval_seed in args.eval_seeds:
        envs={mode:_env_for(mode,args) for mode in args.modes}
        try:
            observations={mode:env.reset(seed=eval_seed)[0] for mode,env in envs.items()}
            trajectories=defaultdict(list)
            max_state_difference=0.
            count=0
            for t in range(args.same_state_steps):
                state0=np.asarray(observations[args.reference][:99],dtype=float)
                for mode,obs in observations.items():
                    delta=float(np.max(np.abs(np.asarray(obs[:99],dtype=float)-state0)))
                    max_state_difference=max(max_state_difference,delta)
                    if delta>2e-5:raise RuntimeError('Different numeric states under identical fixed control')
                    for train_seed in args.train_seeds:
                        act,_=models[(mode,train_seed)].predict(obs,deterministic=True)
                        trajectories[(mode,train_seed)].append(np.asarray(act,dtype=float))
                # All models see a matching *reference trajectory* generated by
                # the same fixed 50%-offload action, never their own prediction.
                fixed=np.r_[np.full(envs[args.reference].base.num_users,.5),1.,1.]
                next_obs={};ends=[]
                for mode,env in envs.items():
                    ob,_,terminated,truncated,_=env.step(fixed)
                    next_obs[mode]=ob;ends.append(bool(terminated or truncated))
                if len(set(ends))!=1:raise RuntimeError('inconsistent episode termination')
                observations=next_obs;count+=1
                if ends[0]:break
            for train_seed in args.train_seeds:
                ref=np.stack(trajectories[(args.reference,train_seed)])
                for mode in args.modes:
                    pred=np.stack(trajectories[(mode,train_seed)])
                    diff=np.abs(pred-ref)
                    seed_reports.append({'mode':mode,'train_seed':int(train_seed),
                        'eval_seed':int(eval_seed),'steps':count,
                        'mean_abs_action_diff_vs_reference_same_state':float(np.mean(diff)),
                        'mean_abs_offload_diff':float(np.mean(diff[:,:-2])),
                        'mean_abs_bandwidth_diff':float(np.mean(diff[:,-2])),
                        'mean_abs_cpu_diff':float(np.mean(diff[:,-1])),
                        'offload_temporal_std':float(np.mean(np.std(pred[:,:-2],axis=0))),
                        'offload_mean':float(np.mean(pred[:,:-2])),
                        'bandwidth_control_mean':float(np.mean(pred[:,-2])),
                        'cpu_control_mean':float(np.mean(pred[:,-1])),
                        'max_numeric_state_difference':max_state_difference})
        finally:
            for env in envs.values():env.close()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    averages={}
    for mode in args.modes:
        rows=[r for r in seed_reports if r['mode']==mode]
        averages[mode]={key:float(np.mean([r[key] for r in rows])) for key in (
            'mean_abs_action_diff_vs_reference_same_state','mean_abs_offload_diff',
            'mean_abs_bandwidth_diff','mean_abs_cpu_diff',
            'offload_temporal_std','offload_mean','bandwidth_control_mean','cpu_control_mean')}
    report={'interpretation':'state-matched policy action predictions only; fixed control drives all trajectories',
        'reference':args.reference,'fixed_policy':'0.5 offload, full bandwidth and CPU',
        'mode_means':averages,'records':seed_reports,
        'caution':'State-matched behavioral differences are not evidence of reward improvement or LLM information gain.'}
    (out/'same_state_actions.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved',out/'same_state_actions.json')
    return report

def _make_model(mode,seed,args,env):
    from stable_baselines3 import PPO
    return PPO('MlpPolicy',env,seed=seed,device=args.device,
            learning_rate=1e-4,n_steps=1024,batch_size=128,n_epochs=10,
            gamma=.99,gae_lambda=.95,clip_range=.10,ent_coef=.001,
            vf_coef=.5,max_grad_norm=.5,
            policy_kwargs={'net_arch':{'pi':[256,256,128],'vf':[256,256,128]}},verbose=0)


def _scalar_summary(rows):
    return {k:float(mean([r[k] for r in rows])) for k in (
         'total_reward','mean_queue_gcycles_per_user',
         'mean_slot_energy_joules_per_user','completed_task_count',
         'mean_completed_delay_s','offload_mean','offload_std',
         'bandwidth_control_mean','edge_cpu_control_mean')}


def train_one(mode,seed,args):
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.callbacks import BaseCallback
    folder=Path(args.out)/mode/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    env=Monitor(_env_for(mode,args))
    model=_make_model(mode,seed,args,env)
    model.set_logger(configure(str(folder),['csv','json']))
    curve=[]
    def record_at(step):
        rows=[evaluate_one(model,mode,seed,s,args) for s in args.curve_seeds]
        value={'step':int(step),**_scalar_summary(rows)}
        curve.append(value)
        with (folder/'learning_curve.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(value));writer.writeheader();writer.writerows(curve)
        print('CURVE',mode,seed,step,'reward',round(value['total_reward'],2),
              'tasks',round(value['completed_task_count'],1),flush=True)
    class EvalAtFixedIntervals(BaseCallback):
        def __init__(self):super().__init__(verbose=0);self.next_step=args.eval_every
        def _on_step(self):
            if self.num_timesteps>=self.next_step:
                record_at(self.num_timesteps)
                model.save(str(folder/f'checkpoint_{self.num_timesteps}'))
                self.next_step+=args.eval_every
            return True
    try:
        record_at(0)
        import time
        t0=time.perf_counter()
        model.learn(total_timesteps=args.timesteps,callback=EvalAtFixedIntervals(),
                    reset_num_timesteps=True)
        elapsed=time.perf_counter()-t0
        if not curve or curve[-1]['step']!=model.num_timesteps:
            record_at(model.num_timesteps)
        model.save(str(folder/'ppo_model'))
        meta={'mode':mode,'seed':seed,'timesteps':int(model.num_timesteps),
              'train_seconds':elapsed,'input_dim':int(env.observation_space.shape[0]),
              'curve_eval_seeds':args.curve_seeds,'evaluation_frequency':args.eval_every,
              'ppo_settings':{'learning_rate':1e-4,'n_steps':1024,'batch_size':128,
                              'n_epochs':10,'gamma':.99,'gae_lambda':.95,
                              'clip_range':.1,'ent_coef':.001},
              'warning':'Exploratory multi-seed PPO; model selection must not use final test seeds.'}
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        return meta
    finally:env.close()


def run_trained_eval(args):
    # Same stage as inspect-existing, but read a separate model root from --out
    old=args.model_root
    args.model_root=args.out
    try:return run_existing(args)
    finally:args.model_root=old


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['inspect-existing','same-state-actions','train','evaluate'])
    p.add_argument('--student-v22',default=None);p.add_argument('--student-v23',default=None)
    p.add_argument('--modes',nargs='+',choices=MODES,default=None)
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    p.add_argument('--eval-seeds',type=int,nargs='+',default=None)
    p.add_argument('--curve-seeds',type=int,nargs='+',default=[801,802,803])
    p.add_argument('--timesteps',type=int,default=102400)
    p.add_argument('--eval-every',type=int,default=10240)
    p.add_argument('--max-eval-steps',type=int,default=2000)
    p.add_argument('--same-state-steps',type=int,default=100)
    p.add_argument('--model-root',default='runs/ppo_pilot_20k_v23')
    p.add_argument('--out',default='runs/ppo_diagnostics_v24')
    p.add_argument('--reference',default='rule112')
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    if a.modes is None:
        a.modes=(('zero112','rule112','student_v22','student_v23','hybrid_rule_trend')
                 if a.stage in ('inspect-existing','same-state-actions') else
                 ('numeric99','zero112','rule112','student_v23'))
    if a.eval_seeds is None:
        a.eval_seeds=([901,902,903,904,905] if a.stage in ('inspect-existing','same-state-actions') else
                      [911,912,913,914,915])
    if len(set(a.modes))!=len(a.modes):p.error('duplicate modes')
    if a.reference not in a.modes:p.error('reference missing from modes')
    for label,seq in [('train seeds',a.train_seeds),('evaluation seeds',a.eval_seeds),
                      ('learning curve seeds',a.curve_seeds)]:
        if len(set(seq))!=len(seq):p.error('duplicate '+label)
    if set(a.train_seeds)&(set(a.eval_seeds)|set(a.curve_seeds)):
        p.error('train seeds overlap evaluation seeds')
    if set(a.eval_seeds)&set(a.curve_seeds):
        p.error('holdout evaluation seeds overlap learning curve seeds')
    if a.timesteps<1 or a.max_eval_steps<1 or a.eval_every<1 or a.same_state_steps<1:p.error('positive time steps required')
    if 'student_v23' in a.modes and not a.student_v23:p.error('need --student-v23')
    if set(a.modes)&{'student_v22','hybrid_rule_trend'} and not a.student_v22:p.error('need --student-v22')
    if a.stage=='inspect-existing':run_existing(a)
    elif a.stage=='same-state-actions':run_same_state_actions(a)
    elif a.stage=='train':
        for mode in a.modes:
            for seed in a.train_seeds:
                print('TRAIN',mode,seed,flush=True)
                print(json.dumps(train_one(mode,seed,a)),flush=True)
    else:run_trained_eval(a)

if __name__=='__main__':main()
