"""Data-faithful, stress-focused manuscript plots for MEC paper Section 4.

Usage: python plot_section4.py [--figure5-only]
No simulations or generated observations. Reads frozen run summaries, training curves,
per-slot trajectories, and offline/CPU accounting records in source_data/.
Graphics: Fig4-10, both PNG and vector PDF/SVG.
Style: Times New Roman on Windows; Nimbus Roman fallback where unavailable.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--figure5-only', action='store_true')
parser.add_argument('--out', type=Path, default=ROOT, help='Parent directory for figures and plot_data')
args = parser.parse_args()
SRC = ROOT / 'source_data'
OUT = args.out / 'figures'
DATA = args.out / 'plot_data'
for p in (OUT,DATA):p.mkdir(parents=True,exist_ok=True)
FONT='Times New Roman' if any(f.name=='Times New Roman' for f in font_manager.fontManager.ttflist) else ('Nimbus Roman' if any(f.name=='Nimbus Roman' for f in font_manager.fontManager.ttflist) else 'Liberation Serif')
plt.rcParams.update({
 'font.family':FONT,'font.size':13,'axes.labelsize':15,'xtick.labelsize':12.5,'ytick.labelsize':12.5,'legend.fontsize':12,
 'axes.edgecolor':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','text.color':'black',
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.spines.top':False,
 'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
 'axes.linewidth':0.9,'xtick.major.size':3.0,'ytick.major.size':3.0,
})
SALMON='#C87070'; BLUE='#426D86'; STEEL='#7899AB'; GOLD='#C99549'; CHARCOAL='#5E686F'
COL={'LLM-PPO':SALMON,'Raw-PPO':BLUE,'SAC':CHARCOAL,'Rule-PPO':GOLD,'LearnedEncoder-PPO':STEEL}
SCENE=[('compute_inference_surge','Compute\nsurge'),('rush_double_peak','Double-peak\nsurge'),('flash_crowd_recovery','Flash-crowd\nrecovery')]
COND=[('unseen_joint_stress','Held-out joint\nstress'),('channel_noise_x4','4× channel\nnoise'),('high_mobility','High mobility')]
SUPCOND=COND+[('active_users_8','8 active\nusers'),('active_users_6','6 active\nusers')]
METRICS={'Completion ratio':('completion_rate',100.,+1,'completion (pp)'),
         'Completed-task delay':('mean_completed_delay_s',1.,-1,'delay (s)'),
         'Queue backlog':('mean_queue_gcycles_per_user',1.,-1,'queue (Gcycles/user)'),
         'Energy consumption':('mean_energy_joules_per_user_slot',1000.,-1,'energy (mJ/user/slot)')}

def r_csv(fname):return pd.read_csv(SRC/fname)
def save(fig,n):
 for ext in ('png','pdf','svg'):
  fig.savefig(OUT/f'{n}.{ext}',bbox_inches='tight',pad_inches=.15,**({'dpi':380} if ext=='png' else {}))
 plt.close(fig)
def polish(ax,axis='y'):
 ax.grid(axis=axis,color='#E4E8EB',linewidth=.75,zorder=0);ax.set_axisbelow(True)
 ax.tick_params(axis='both',which='both',colors='black')
def panel(ax,tag):ax.text(.005,1.055,f'({tag})',transform=ax.transAxes,fontsize=16,fontweight='bold',color='black')
def means(d,key,methods,metric,col='scenario'):
 # two-stage aggregation: average over matched eval seeds within each policy train seed;
 # then equal-weight the available independent policy training runs.
 sel=d[(d[col]==key)&(d.method.isin(methods))]
 assert len(sel)>0,(key,metric)
 out=sel.groupby(['method','train_seed'])[metric].mean().unstack(0).reindex(columns=methods)
 assert out.notnull().all().all(),(key,methods)
 return out

figure5_only = args.figure5_only

# Fig04: absolute performance for the three primary comparisons.
if not figure5_only:
    results = pd.read_csv(SRC / 'round2_summary_ci95.csv')
    f4_methods = ['LLM-PPO', 'Raw-PPO', 'SAC', 'Full offloading', 'Backlog-proportional']
    COL.update({'Full offloading': '#A9AEB5', 'Backlog-proportional': '#927D9A'})
    metric_keys = [definition[0] for definition in METRICS.values()]
    f4 = results[results.method.isin(f4_methods) &
                 results.scenario.isin([scene for scene, _ in SCENE]) &
                 results.metric.isin(metric_keys)].copy()
    assert len(f4) == 36 and not f4.duplicated(['method', 'scenario', 'metric']).any()
    f4['unit_of_n'] = 'training run'
    fixed = pd.read_csv(SRC / 'round2_fixed_means.csv')
    assert len(fixed) == 24
    fixed['unit_of_n'] = 'evaluation episode'
    f4 = pd.concat([f4, fixed], ignore_index=True)
    f4.to_csv(DATA / 'Fig04_absolute_performance.csv', index=False, float_format='%.10f')
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.4))
    xx = np.arange(len(SCENE))
    width = .151
    axes_labels = ['Completion ratio (%)', 'Delay (s)',
                   'Backlog (Gcycles/user)', 'Energy (mJ/user/slot)']
    for ax, (name, (metric, scale, _, _)), ylabel, mark in zip(
            axs.flat, METRICS.items(), axes_labels, 'abcd'):
        ymax = 0.
        for j, method in enumerate(f4_methods):
            rows = f4[(f4.method == method) & (f4.metric == metric)].set_index('scenario')
            rows = rows.loc[[scene for scene, _ in SCENE]]
            y = rows['mean'].to_numpy() * scale
            pos = xx + (j - 2) * width
            ax.bar(pos, y, width=width*.94, color=COL[method], label=method, zorder=3)
            top = y
            if (rows['n'].eq(5) & rows['unit_of_n'].eq('training run')).all():
                top = rows['ci95_high'].to_numpy() * scale
                bottom = rows['ci95_low'].to_numpy() * scale
                ax.errorbar(pos, y, yerr=np.vstack((y-bottom, top-y)),
                            fmt='none', ecolor='black', capsize=2.5, linewidth=1, zorder=4)
            ymax = max(ymax, float(np.max(top)))
        ax.set(xlabel=None, ylabel=ylabel, ylim=(0, ymax*1.16))
        ax.yaxis.label.set_fontweight('bold')
        ax.set_title(name, fontsize=15, fontweight='bold', color='black', pad=12)
        ax.set_xticks(xx, [label for _, label in SCENE])
        polish(ax)
        panel(ax, mark)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .99),
               ncol=5, frameon=False, columnspacing=1.15)
    fig.subplots_adjust(left=.105, right=.98, top=.87, bottom=.11, hspace=.57, wspace=.37)
    save(fig, 'Figure04_Performance_Comparison')

# Fig05: V4 relative completion display, paired within each comparison.
COL['RuleStudent-PPO'] = '#6D896D'
runs = pd.read_csv(SRC / 'round2_training_seed_means.csv')
assert not runs.duplicated(['method', 'scenario', 'train_seed']).any()
f5_methods = ['LLM-PPO', 'RuleStudent-PPO', 'Rule-PPO', 'LearnedEncoder-PPO']
ablation = []
seed_points = []
for scene, label in SCENE:
    completion = runs[runs.scenario == scene].pivot(index='train_seed', columns='method',
                                                    values='completion_rate')
    for method in f5_methods:
        pair = completion[['Raw-PPO', method]].dropna()
        raw = pair['Raw-PPO'].to_numpy()
        tested = pair[method].to_numpy()
        assert len(pair) == (2 if method == 'LearnedEncoder-PPO' else 5)
        assert np.all(raw > 0)
        relative = 100 * (tested - raw) / raw
        for seed, baseline, test, change in zip(pair.index, raw, tested, relative):
            seed_points.append(dict(scenario=scene, method=method, train_seed=int(seed),
                                    raw_completion_pct=100*baseline,
                                    method_completion_pct=100*test,
                                    relative_change_pct=float(change)))
        ablation.append(dict(scenario=scene, scenario_label=label.replace('\n', ' '),
                             method=method, raw_completion_pct=100*raw.mean(),
                             method_completion_pct=100*tested.mean(),
                             absolute_change_pp=100*(tested.mean()-raw.mean()),
                             relative_change_pct=float(100*(tested.mean()-raw.mean())/raw.mean()),
                             sd_of_per_train_relative_pct=float(np.std(relative, ddof=1)),
                             training_runs=len(pair),
                             matched_train_seeds=' '.join(map(str, pair.index))))
f5 = pd.DataFrame(ablation)
f5.to_csv(DATA / 'Fig05_semantic_ablation_relative.csv', index=False, float_format='%.10f')
points = pd.DataFrame(seed_points)
points.to_csv(DATA / 'Fig05_paired_training_seed_points.csv', index=False, float_format='%.10f')
fig, ax = plt.subplots(figsize=(13.4, 6.55))
xx = np.arange(len(SCENE))
width = .196
seed_markers = {42: 'o', 43: 's', 44: '^', 45: 'D', 46: 'v'}
seed_offsets = dict(zip(seed_markers, [-.062, -.032, -.014, .025, .058]))
for j, method in enumerate(f5_methods):
    rows = f5[f5.method == method].set_index('scenario').loc[[scene for scene, _ in SCENE]]
    y = rows.relative_change_pct.to_numpy()
    err = rows.sd_of_per_train_relative_pct.to_numpy()
    pos = xx + (j - (len(f5_methods)-1)/2) * width
    ax.bar(pos, y, width=width*.92, color=COL[method], label=method, zorder=3)
    ax.errorbar(pos, y, yerr=err, fmt='none', ecolor='black',
                elinewidth=1.0, capsize=2.5, zorder=4)
    marker_edge = '#8C3838' if method == 'LLM-PPO' else '#363E43'
    for (scene, _), x, value, sd in zip(SCENE, pos, y, err):
        runs_on_bar = points[(points.scenario == scene) & (points.method == method)]
        for seed, change in zip(runs_on_bar.train_seed, runs_on_bar.relative_change_pct):
            ax.scatter(x + seed_offsets[seed], change, marker=seed_markers[seed],
                       s=33, facecolor='white', edgecolor=marker_edge, linewidth=.95, zorder=5)
        # Keep each mean annotation beyond the points and error bar on its side of zero.
        positive = value >= 0
        anchor = (max(value+sd, runs_on_bar.relative_change_pct.max()) if positive else
                  min(value-sd, runs_on_bar.relative_change_pct.min()))
        ax.annotate(f'{value:+.1f}%', xy=(x, anchor),
                    xytext=(0, 5 if positive else -5), textcoords='offset points', ha='center',
                    va='bottom' if positive else 'top', fontsize=12,
                    fontweight='bold' if method == 'LLM-PPO' else 'normal', color='black')
ax.axhline(0, color='#7E8589', linewidth=1.15, zorder=2)
ax.set_xticks(xx, [label for _, label in SCENE])
ax.set_ylabel('Change in completion ratio vs Raw-PPO (%)', fontweight='bold')
ax.set_xlim(-.54, 2.54)
ax.set_ylim(min(0, (f5.relative_change_pct-f5.sd_of_per_train_relative_pct).min(),
                points.relative_change_pct.min())-3,
            max(0, (f5.relative_change_pct+f5.sd_of_per_train_relative_pct).max(),
                points.relative_change_pct.max())+3)
polish(ax)
method_handles, method_labels = ax.get_legend_handles_labels()
fig.legend(method_handles, method_labels, frameon=False, ncol=4, loc='upper center',
           bbox_to_anchor=(.55, .99), handletextpad=.6, columnspacing=1.45)
seed_handles = [Line2D([], [], linestyle='none', marker=mark, markersize=6,
                       markerfacecolor='white', markeredgecolor='#363E43', label=f'Seed {index}')
                for index, mark in enumerate(seed_markers.values(), start=1)]
fig.legend(handles=seed_handles, frameon=False, ncol=5, loc='upper center',
           bbox_to_anchor=(.55, .93), handletextpad=.35, columnspacing=1.2, fontsize=11)
fig.subplots_adjust(left=.12, right=.98, bottom=.15, top=.84)
assert len(points) == 51
save(fig, 'Figure05_Semantic_Ablation_SeedOverlay')
if figure5_only:
    print('Completed Figure 5 seed overlay; font=', FONT)
    raise SystemExit(0)

# Fig06: the real 512k training history of PPO representation variants.
train=r_csv('ppo_training_curves.csv');train=train[train.method.isin(['LLM-PPO','Raw-PPO'])]
train.to_csv(DATA/'Fig06_ppo_training.csv',index=False,float_format='%.8f')
fig,ax=plt.subplots(figsize=(11.7,6.1))
for m in ['LLM-PPO','Raw-PPO']:
 s=train[train.method==m].sort_values('step')
 steps=s.step.to_numpy()/1000;val=s.smoothed_reward_mean.to_numpy();sd=s.smoothed_reward_trainseed_sd.to_numpy()
 ax.plot(steps,val,linewidth=2.3,color=COL[m],label=m,zorder=3)
 ax.fill_between(steps,val-sd,val+sd,color=COL[m],alpha=.13,lw=0)
ax.set_xlabel('Training steps (×10³)',fontweight='bold');ax.set_ylabel('Smoothed episode reward',fontweight='bold')
ax.set_xlim(0,512);polish(ax)
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,1.13),ncol=2)
fig.subplots_adjust(left=.115,right=.98,bottom=.17,top=.87)
save(fig,'Figure06_PPO_Training')

# Fig07: actual (not synthetic) double-peak per-slot queues and completed tasks.
dyn=r_csv('double_peak_trajectories.csv');assert {'LLM-PPO','Raw-PPO'}<=set(dyn.method)
used=dyn[dyn.method.isin(['LLM-PPO','Raw-PPO'])]
used.to_csv(DATA/'Fig07_dynamic_trajectory.csv',index=False,float_format='%.9f')
def shade(ax):
 for lo,hi in [(80,160),(235,320)]:ax.axvspan(lo,hi,color='#F7E7E3',alpha=.48,zorder=0,lw=0)
fig,axs=plt.subplots(3,1,figsize=(11.8,9.5),sharex=True)
for ax,metric,yl,mark in zip(axs,['queue_gcycles_user','completed_tasks_per_slot_25'],
 ['Mean backlog (Gcycles/user)','Completed tasks per slot\n(25-slot moving average)'],'ab'):
 shade(ax)
 for m in ['LLM-PPO','Raw-PPO']:
  a=used[used.method==m].sort_values('time_slot'); xx=a.time_slot.to_numpy(); yy=a[metric].to_numpy(); ee=a[metric+'_sd'].to_numpy()
  ax.plot(xx,yy,color=COL[m],linewidth=2.2,label=m,zorder=3)
  ax.fill_between(xx,np.maximum(yy-ee,0),yy+ee,color=COL[m],alpha=.10,lw=0)
 ax.set_xlim(1,500);ax.set_ylim(bottom=0);ax.set_ylabel(yl,fontweight='bold');polish(ax);panel(ax,mark)
low = pd.read_csv(SRC / 'round2_low_load_means.csv')
low.to_csv(DATA / 'Fig07_low_load_recovery.csv', index=False)
ax = axs[2]
ax.axvspan(100, 200, color='#F7E7E3', alpha=.48, zorder=0, lw=0)
for method in ['LLM-PPO', 'Raw-PPO']:
    trace = low[low.method == method].sort_values('slot')
    ax.plot(trace.slot + 1, trace.total_queue_gcycles_user,
            color=COL[method], linewidth=2.2, zorder=3)
ax.set(xlim=(1, 500), ylim=(0, None), ylabel='Low-load backlog\n(Gcycles/user)')
ax.yaxis.label.set_fontweight('bold')
polish(ax)
panel(ax, 'c')
axs[0].legend(loc='upper center', bbox_to_anchor=(.5,1.23), ncol=2, frameon=False)
axs[-1].set_xlabel('Time slot', fontweight='bold')
fig.subplots_adjust(left=.165, right=.98, bottom=.10, top=.90, hspace=.43)
save(fig,'Figure07_Dynamic_Response')

# Fig08: action variables, same two policies and same time slots as Fig07.
used.to_csv(DATA/'Fig08_resource_actions.csv',index=False,float_format='%.9f')
fig,axs=plt.subplots(3,1,figsize=(11.8,9.0),sharex=True)
for ax,metric,yl,mark in zip(axs,['offload_pct','bandwidth_factor','edge_cpu_factor'],
 ['Mean offloading ratio (%)','Bandwidth control factor','Edge CPU control factor'],'abc'):
 shade(ax)
 for m in ['LLM-PPO','Raw-PPO']:
  a=used[used.method==m].sort_values('time_slot')
  ax.plot(a.time_slot,a[metric],color=COL[m],linewidth=2.05,label=m,zorder=3)
 ax.set_xlim(1,500);ax.set_ylim(0,100 if metric=='offload_pct' else 1.04)
 ax.set_ylabel(yl,fontweight='bold');polish(ax);panel(ax,mark)
axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.20),ncol=2,frameon=False)
axs[-1].set_xlabel('Time slot',fontweight='bold')
fig.subplots_adjust(left=.165,right=.98,bottom=.095,top=.88,hspace=.36)
save(fig,'Figure08_Resource_Behavior')

# Fig09: multi-condition generalization; no general-purpose nominal condition plotted.
cond=r_csv('all_five_methods_six_conditions_v257.csv')
gen=[]
for key,lab in COND:
 q=means(cond,key,['Raw-PPO','LLM-PPO'],'completion_rate',col='condition')
 r=q['Raw-PPO'].to_numpy();l=q['LLM-PPO'].to_numpy()
 gain=100*(l.mean()-r.mean())/r.mean(); per=100*(l-r)/r
 gen.append(dict(condition=key,display_name=lab.replace('\n',' '),raw_pct=r.mean()*100,llm_pct=l.mean()*100,
                 difference_pp=(l.mean()-r.mean())*100,relative_change_pct=gain,
                 sd_of_per_train_relative_pct=np.std(per,ddof=1),training_runs=len(per)))
f9=pd.DataFrame(gen); f9.to_csv(DATA/'Fig09_environment_variations.csv',index=False,float_format='%.10f')
fig,ax=plt.subplots(figsize=(11.4,6.0));ys=np.arange(len(COND))
values=f9.relative_change_pct.to_numpy();errs=f9.sd_of_per_train_relative_pct.to_numpy()
colors=[SALMON if v>=0 else BLUE for v in values]
ax.barh(ys,values,color=colors,height=.56,zorder=3)
ax.errorbar(values,ys,xerr=errs,fmt='none',ecolor='black',elinewidth=1.2,capsize=3,zorder=4)
for y,v,e in zip(ys,values,errs):
 ax.annotate(f'{v:+.2f}%',xy=(v+np.sign(v)*e,y),xytext=(8 if v>=0 else -8,0),textcoords='offset points',
             ha='left' if v>=0 else 'right',va='center',fontsize=12.5,fontweight='bold',color='black')
ax.set_yticks(ys,[label for _,label in COND]);ax.invert_yaxis()
ax.axvline(0,color='#7E8589',linewidth=1)
ax.set_xlabel('Relative change in completion ratio vs Raw-PPO (%)',fontweight='bold')
ax.set_xlim(min(-6.0,min(values-errs)-2.0),max(6.5,max(values+errs)+2.0))
polish(ax,'x');ax.tick_params(axis='y',length=0,pad=9)
fig.subplots_adjust(left=.245,right=.96,bottom=.20,top=.965)
save(fig,'Figure09_Environment_Variations')

# Fig10: teacher token accounting + online inference costs (not MEC task latency).
tokens=r_csv('teacher_tokens.csv');cpu=r_csv('online_latency.csv')
tokens.to_csv(DATA/'Fig10_offline_tokens.csv',index=False)
cpu.to_csv(DATA/'Fig10_cpu_inference.csv',index=False)
fig,(a,b)=plt.subplots(1,2,figsize=(13.7,5.35),gridspec_kw={'width_ratios':[1,1.08]})
label_map={'qwen3.8-max':'Qwen 3.8 Max','qwen3.7-max':'Qwen 3.7 Max','qwen3.8-flash':'Qwen 3.8 Flash'}
yt=np.arange(len(tokens));ins=tokens.input_tokens.to_numpy()/1e6;outs=tokens.output_tokens.to_numpy()/1e6
# stacked input/output sums
a.barh(yt,ins,height=.48,color=STEEL,label='Input tokens',zorder=3)
a.barh(yt,outs,left=ins,height=.48,color=SALMON,label='Output tokens',zorder=3)
a.set_yticks(yt,[label_map[s] for s in tokens.teacher_model]);a.invert_yaxis()
for yy,v in enumerate(ins+outs):a.text(v+.025,yy,f'{v:.2f}M',va='center',fontsize=12,color='black',fontweight='bold')
a.set_xlim(0,max(ins+outs)*1.40)
a.set_xlabel('Offline teacher tokens (million)',fontweight='bold');polish(a,'x');a.tick_params(axis='y',length=0,pad=5)
a.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,1.21),ncol=2,handletextpad=.5,columnspacing=1.0)
panel(a,'a')
use=['llm_ppo_student_plus_policy','raw_ppo_policy_99d','sac_policy_99d','learned_encoder_ppo_99d']
labels=['Student + PPO','Raw-PPO','SAC','LearnedEncoder-PPO']
c=cpu.set_index('component').loc[use]
y=np.arange(len(c));avg=c.mean_ms.to_numpy();p95=c.p95_ms_mean.to_numpy()
b.barh(y,avg,color=[SALMON,BLUE,CHARCOAL,STEEL],height=.42,zorder=3)
b.scatter(p95,y,marker='D',s=36,edgecolor='black',facecolor='white',linewidth=.9,zorder=4)
for i,v in enumerate(avg):b.text(v+.025,i,f'{v:.3f}',fontsize=12,color='black',va='center',fontweight='bold')
b.set_yticks(y,labels);b.invert_yaxis();b.set_xlim(0,max(p95)*1.30)
b.set_xlabel('CPU inference time (ms/call)',fontweight='bold');polish(b,'x');b.tick_params(axis='y',length=0,pad=5)
b.plot([],[],marker='D',mfc='white',mec='black',lw=0,label='Mean of run-level p95')
b.legend(frameon=False,loc='upper right',bbox_to_anchor=(1,1.15),fontsize=11)
panel(b,'b')
fig.subplots_adjust(left=.125,right=.98,bottom=.20,top=.83,wspace=.57)
save(fig,'Figure10_Compute_Overhead')

print('Completed seven manuscript figures; font=', FONT)

