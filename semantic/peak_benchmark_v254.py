"""Reproducible scenario stress tests for fixed control policies.

No cloud calls; results are actual MECEnvironment rollouts, not illustrative data.
This never claims a PPO or LLM result unless actual saved trained policies are loaded.
"""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from semantic.peak_scenarios_v254 import (PeakMECEnvironment,SCENARIOS,
                                         REPORT_SCENARIOS,FIXED_POLICIES,fixed_action)


def run_one(scene,seed,policy,steps=500,trace=False):
    env=PeakMECEnvironment(scene)
    env.reset(seed=int(seed))
    reward=0.; q=[]; e=[]; completed=0; arrived=0; delays=[];offload=[]
    uplink=[];edge=[];counts=[];queue_trace=[];arrivals=[]
    for t in range(min(int(steps),env.max_steps)):
        raw=env._get_state(env.get_arrival_rate())
        action=fixed_action(policy,raw,env.num_users)
        _,r,info=env.step(action)
        reward+=r;q.append(info['queue_length']/1e9);e.append(info['average_energy'])
        completed+=info['completed_task_count'];arrived+=int(np.sum(info['task_arrival']))
        delays.extend(info['completed_task_delays_s'].tolist())
        offload.append(float(np.mean(info['offload_ratio'])))
        uplink.append(float(np.mean(info['transmission_queue_data'])/1e6))
        edge.append(float(np.mean(info['edge_compute_queue'])/1e9))
        queue_trace.append(float(info['queue_length']/1e9))
        counts.append(int(info['completed_task_count']))
        arrivals.append(int(np.sum(info['task_arrival'])))
    if completed+len(env.jobs)!=arrived:raise RuntimeError('job conservation failed')
    d={'scenario':scene,'seed':seed,'policy':policy,'slots':len(q),'total_reward':float(reward),
       'mean_queue_gcycles_per_user':float(np.mean(q)),
       'mean_energy_joules_per_user_slot':float(np.mean(e)),
       'completed_task_count':int(completed),'arrived_task_count':int(arrived),
       'completion_rate':float(completed/max(1,arrived)),
       'unfinished_task_count':int(len(env.jobs)),
       'mean_completed_delay_s':float(np.mean(delays)) if delays else None,
       'p95_completed_delay_s':float(np.percentile(delays,95)) if delays else None,
       'mean_offload':float(np.mean(offload)),
       'peak_queue_gcycles_per_user':float(np.max(q)),
       'mean_uplink_queue_mb_per_user':float(np.mean(uplink)),
       'mean_edge_queue_gcycles_per_user':float(np.mean(edge))}
    if trace:d['trace']={'queue':queue_trace,'arrival_count':arrivals,'completed_count':counts}
    return d


def _mean_rows(rows):
    metrics=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k not in ('seed','slots')]
    return {k:float(np.mean([r[k] for r in rows if r[k] is not None])) for k in metrics}


def plot_report(rows,out):
    try:import matplotlib.pyplot as plt
    except ImportError:return
    # Ordered scenarios, all predeclared fixed controls, never select winners.
    scenarios=list(dict.fromkeys(r['scenario'] for r in rows))
    policies=list(dict.fromkeys(r['policy'] for r in rows))
    if not scenarios or not policies:return
    metric_cards=[('mean_queue_gcycles_per_user','Mean backlog (Gcycles/user)'),
                  ('completion_rate','Task completion fraction'),
                  ('mean_completed_delay_s','Completed-job mean delay (s)'),
                  ('total_reward','Cumulative reward')]
    for metric,label in metric_cards:
        fig,ax=plt.subplots(figsize=(11,4.1),layout='constrained')
        xs=np.arange(len(scenarios));w=.8/len(policies)
        for i,p in enumerate(policies):
            means=[]
            for s in scenarios:
                v=[r[metric] for r in rows if r['scenario']==s and r['policy']==p and r[metric] is not None]
                means.append(np.mean(v) if v else np.nan)
            ax.bar(xs-.4+(i+.5)*w,means,width=w,label=p.replace('_',' '))
        ax.set_xticks(xs,scenarios,rotation=20,ha='right')
        ax.set_ylabel(label);ax.set_title('Synthetic MEC stress scenarios — fixed policies (not LLM results)')
        ax.grid(axis='y',alpha=.20);ax.legend(ncol=3,fontsize=8,frameon=False)
        file=out/('fixed_'+metric+'.png')
        fig.savefig(file,dpi=200,bbox_inches='tight');plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--scenarios',nargs='+',default=list(REPORT_SCENARIOS),choices=list(SCENARIOS))
    p.add_argument('--seeds',nargs='+',type=int,default=[921,922,923,924,925])
    p.add_argument('--policies',nargs='+',choices=FIXED_POLICIES,default=list(FIXED_POLICIES))
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--out',default='runs/v254_fixed_stress')
    args=p.parse_args(argv);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('duplicate seeds')
    rows=[]
    for scene in args.scenarios:
        for seed in args.seeds:
            for policy in args.policies:
                r=run_one(scene,seed,policy,args.steps)
                rows.append(r)
                print('RUN',scene,seed,policy,'reward',round(r['total_reward'],1),
                      'completion',round(r['completion_rate'],3),flush=True)
    keys=list(rows[0]);
    with (out/'fixed_stress_records.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    groups=defaultdict(list)
    for r in rows:groups[(r['scenario'],r['policy'])].append(r)
    summary={f'{s}/{p}':_mean_rows(rs) for (s,p),rs in groups.items()}
    obj={'synthetic_scenarios':{k:SCENARIOS[k] for k in args.scenarios},
         'seed_count':len(args.seeds),'evaluation_seeds':args.seeds,
         'scenarios':args.scenarios,'policies':args.policies,
         'summary':summary,
         'limitations':['These are synthetic stress cases, not measured traffic traces',
                        'No LLM / PPO models evaluated here',
                        'Delay among completed jobs is censored; inspect throughput and pending tasks',
                        'These seeds may overlap past exploratory evaluations and are NOT new holdouts']}
    (out/'fixed_stress_summary.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    plot_report(rows,out)
    print('SAVED',out.resolve())

if __name__=='__main__':main()
