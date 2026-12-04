"""Actual physical traces: predeclared burst schedules and queue accumulation."""
import argparse,json
from pathlib import Path
import numpy as np
from semantic.peak_benchmark_v254 import run_one
from semantic.peak_scenarios_v254 import SCENARIOS,phase_value


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--scenario',choices=list(SCENARIOS),default='flash_crowd_recovery')
    p.add_argument('--seed',type=int,default=931)
    p.add_argument('--out',default='runs/v254_trace')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    import matplotlib.pyplot as plt
    t=np.arange(500)
    probabilities=[phase_value(SCENARIOS[a.scenario]['schedule'],int(i)) for i in t]
    fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
    ax.plot(t,probabilities,linewidth=2)
    ax.set(xlabel='Time slot (0.1 s per slot)',ylabel='Configured task arrival probability',
           ylim=(0,1.02),title=f'{a.scenario}: time-varying synthetic demand')
    ax.grid(alpha=.22)
    fig.savefig(out/'configured_arrival_profile.png',dpi=220,bbox_inches='tight');plt.close(fig)

    policies=('all_local','quarter','half_offload','queue_aware_rule')
    curves={p:run_one(a.scenario,a.seed,p,500,trace=True) for p in policies}
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    for pol in policies:ax.plot(t,curves[pol]['trace']['queue'],label=pol.replace('_',' '),linewidth=1.9)
    ax.set(xlabel='Time slot (0.1 s per slot)',ylabel='Pending work (Gcycles/user)',
           title=f'{a.scenario} | seed {a.seed} | physical queue trajectories')
    ax.grid(alpha=.22);ax.legend(frameon=False)
    fig.savefig(out/'queue_backlog_trajectory.png',dpi=220,bbox_inches='tight');plt.close(fig)

    sample={p:{'reward':v['total_reward'],'completed':v['completed_task_count'],
               'arrival_count':v['arrived_task_count'],
               'queue_trace':v['trace']['queue'],
               'arrival_trace':v['trace']['arrival_count']} for p,v in curves.items()}
    (out/'queue_backlog_actual_data.json').write_text(json.dumps({'scene':a.scenario,
        'seed':a.seed,'synthetic':True,'curves':sample},indent=2),encoding='utf8')
    print('SAVED',out.resolve())

if __name__=='__main__':main()
