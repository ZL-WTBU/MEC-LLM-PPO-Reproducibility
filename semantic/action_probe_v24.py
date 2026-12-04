"""V2.4: common-random-number MEC action-response and conservation diagnostic.

No Gymnasium, stable-baselines3, cloud LLM or teacher labels are required.
A fixed policy comparison demonstrates *environment sensitivity*, not PPO or
LLM effectiveness. Baseline seeds are already exposed in the V2.3 pilot and
must not be recycled as final held-out validation.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import config
from environment.mec_env import MECEnvironment

REWARD_KEYS=(
    'estimated_delay','energy','backlog','positive_edge_growth',
    'bandwidth_reservation','cpu_reservation',
)
POLICIES=('all_local','all_edge','half_offload','low_bandwidth','low_edge_cpu','deterministic_random')


def action_for(policy, step, n, seed):
    if policy == 'deterministic_random':
        # Random action isolated from simulator RNG; same episode seed per policy.
        rng=np.random.default_rng(int(seed)*100003+int(step))
        return rng.uniform(0.,1.,size=n+2)
    x=np.full(n+2,1.,dtype=float)
    if policy == 'all_local': x[:n]=0.
    elif policy == 'all_edge': x[:n]=1.
    elif policy in ('half_offload','low_bandwidth','low_edge_cpu'):
        x[:n]=.5
        if policy=='low_bandwidth': x[n]=0.
        if policy=='low_edge_cpu': x[n+1]=0.
    else: raise ValueError('Unknown policy '+policy)
    return x


def conservation_error(conservation, arrived, n):
    """Return maximum relative-to-work and absolute accounting error."""
    scales=(
        max(1.,float(np.max(arrived['local']))),
        max(1.,float(np.max(arrived['edge']))),
        max(1.,float(np.max(arrived['transmission']))),
    )
    keys=('local_workload_residual_cycles','offloaded_workload_residual_cycles',
          'transmission_data_residual_bytes')
    relative={}; absolute={}
    for key,scale in zip(keys,scales):
        residual=np.asarray(conservation[key],dtype=float)
        if residual.shape!=(n,) or not np.isfinite(residual).all():
            raise RuntimeError('Invalid physical conservation residual '+key)
        absolute[key]=float(np.max(np.abs(residual)))
        relative[key]=absolute[key]/scale
    return relative,absolute


def run_probe(seeds=(901,902,903,904,905),steps=500,policies=POLICIES):
    if len(set(seeds)) != len(seeds): raise ValueError('duplicate seeds')
    if steps<1 or steps>config.NUM_STEPS:raise ValueError('steps outside episode')
    rows=[]; trajectories={}
    for seed in seeds:
        for policy in policies:
            env=MECEnvironment(config)
            env.reset(seed=seed)
            total_reward=0.;completed=0;delay_sum=0.;queue=[];energy=[]
            term_totals=defaultdict(float)
            max_rel=defaultdict(float);max_abs=defaultdict(float)
            arrivals=[];stage_signature=[]
            bw_util=[];cpu_util=[]
            for t in range(steps):
                act=action_for(policy,t,env.num_users,seed)
                _,reward,info=env.step(act)
                total_reward+=float(reward)
                completed+=int(info['completed_task_count'])
                delay_sum+=float(np.sum(info['completed_task_delays_s']))
                queue.append(float(info['queue_length']))
                energy.append(float(info['average_energy']))
                arrivals.append(int(np.sum(info['task_arrival'])))
                # Same seed across policies implies identical exogenous arrival counts
                # and task sizes, even when actions change queues and channels.
                stage_signature.append((int(np.sum(info['task_arrival'])),
                                        round(float(np.sum(info['task_data'])),4),
                                        round(float(np.sum(info['task_cycles'])),4)))
                for key in REWARD_KEYS:term_totals[key]+=float(info['reward_terms'][key])
                relative,absolute=conservation_error(info['conservation'],{
                    'local':env.cumulative_local_arrived_cycles,
                    'edge':env.cumulative_edge_arrived_cycles,
                    'transmission':env.cumulative_transmit_arrived_bytes,
                },env.num_users)
                for key in relative:
                    max_rel[key]=max(max_rel[key],relative[key])
                    max_abs[key]=max(max_abs[key],absolute[key])
                bw_util.append(float(info['bandwidth_reserved_fraction']))
                cpu_util.append(float(info['edge_cpu_reserved_fraction']))
            if max(max_rel.values())>1e-8:
                raise RuntimeError(f'Physical accounting fails at seed={seed}, policy={policy}: {dict(max_rel)}')
            row={'policy':policy,'seed':seed,'steps':steps,
                 'total_reward':total_reward,
                 'mean_queue_gcycles_per_user':float(np.mean(queue)/1e9),
                 'mean_slot_energy_joules_per_user':float(np.mean(energy)),
                 'completed_task_count':completed,
                 'unfinished_task_count_at_end':len(env.jobs),
                 'total_task_arrivals':int(sum(arrivals)),
                 'mean_completed_delay_s':delay_sum/completed if completed else None,
                 'mean_bandwidth_reserved_fraction':float(np.mean(bw_util)),
                 'mean_edge_cpu_reserved_fraction':float(np.mean(cpu_util)),
                 'reward_components_sum':dict(term_totals),
                 'conservation_max_relative':dict(max_rel),
                 'conservation_max_absolute':dict(max_abs)}
            # A task is either still present or was completed; no dropping.
            if row['completed_task_count']+row['unfinished_task_count_at_end']!=row['total_task_arrivals']:
                raise RuntimeError('Task identity conservation fails: '+str(row))
            rows.append(row)
            trajectories[(seed,policy)]=stage_signature
    same_exogenous={}
    for seed in seeds:
        signatures=[trajectories[(seed,p)] for p in policies]
        same_exogenous[str(seed)]=bool(all(s==signatures[0] for s in signatures[1:]))
    if not all(same_exogenous.values()):raise RuntimeError('Exogenous trajectories differ across policies')
    means={}
    for p in policies:
        group=[r for r in rows if r['policy']==p]
        means[p]={k:float(np.mean([r[k] for r in group])) for k in (
            'total_reward','mean_queue_gcycles_per_user',
            'mean_slot_energy_joules_per_user','completed_task_count',
            'unfinished_task_count_at_end','mean_completed_delay_s')}
    return {'interpretation':'action sensitivity and conservation, NOT PPO learning or semantic value',
            'seeds':list(seeds),'steps':steps,'paired_exogenous_trajectories':same_exogenous,
            'policy_means':means,'records':rows,
            'cautions':['Do not select resource policy based on reward alone; include throughput and delay.',
                         'These pilot seeds are not a final held-out test.']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[901,902,903,904,905]);p.add_argument('--steps',type=int,default=500)
    p.add_argument('--out',default='runs/v24_action_probe.json')
    args=p.parse_args();report=run_probe(tuple(args.seeds),args.steps)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved',out)
    for name,row in report['policy_means'].items():print(name,round(row['total_reward'],2),round(row['mean_queue_gcycles_per_user'],3),round(row['completed_task_count'],1))

if __name__=='__main__':main()
