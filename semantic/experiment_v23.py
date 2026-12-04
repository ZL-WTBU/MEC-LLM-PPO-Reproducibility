"""Reproducible, leakage-aware pre-PPO semantic study (no API calls).

Audits real Qwen labels and evaluates causal physics vs distilled student.
The LLM incremental-value question is NOT settled by teacher imitation. PPO
rollouts with reward/latency/energy are still necessary to test that claim.

Usage: python -m semantic.experiment_v23 --states ... --labels ...
       --student-v22 runs/semantic_student_v22_170/student_encoder.pt
       --out runs/semantic_evidence_v23
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from semantic.distill_v22 import load_real_supervision, arrays_for_split
from semantic.student_v22 import load_student
from semantic.student_v23 import TrendAwareStudent, MODEL_VERSION
from semantic.features_v22 import FEATURE_VERSION, FEATURE_DIMS, model_input
from semantic.physics_qc_v22 import physical_evidence
from semantic.trend_features_v23 import physical_trend_from_99
from semantic.physical_semantics_v23 import rule_semantics
from semantic.prompting import VALID_TRENDS,VALID_BOTTLENECKS
from semantic.teacher_prompt_v22 import PROMPT_VERSION

SCORES=('congestion_score','communication_pressure','computation_pressure')


def _classification(y, p, classes):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (y, p), 1)
    tp = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    f1 = np.divide(2 * tp, support + predicted,
                   out=np.zeros(classes), where=(support + predicted) > 0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    names = VALID_TRENDS if classes == 4 else VALID_BOTTLENECKS
    return {
        'accuracy': float(np.mean(y == p)),
        'macro_f1': float(np.mean(f1)),
        'per_class_recall': dict(zip(names, recall.tolist())),
        'confusion_matrix': matrix.tolist(),
    }


def evaluate_arrays(model, a):
    x,s,t,b=a
    model.eval()
    with torch.no_grad():
        sc,tr,bt=model(torch.as_tensor(x))
    pred_sc=sc.numpy();pred_t=tr.argmax(-1).numpy();pred_b=bt.argmax(-1).numpy()
    return {
        'scores_mae_by_name':dict(zip(SCORES,np.mean(np.abs(pred_sc-s),axis=0).astype(float).tolist())),
        'score_mse':float(np.mean((pred_sc-s)**2)),
        'trend':_classification(t,pred_t,4),
        'bottleneck':_classification(b,pred_b,6),
    },(pred_sc,pred_t,pred_b)


def physics_evaluation(paired,split):
    r=[(s,l) for s,l in paired if s['dataset_split']==split]
    if not r:
        return None
    labels=[l for s,l in r]
    reference=np.stack([rule_semantics(s) for s,l in r])
    expected_trend=np.array([VALID_TRENDS.index(l['load_trend']) for l in labels])
    ref_trend=np.argmax(reference[:,3:7],axis=1)
    expected_bottleneck=np.array([VALID_BOTTLENECKS.index(l['bottleneck_type']) for l in labels])
    ref_bottleneck=np.argmax(reference[:,7:13],axis=1)
    expect_scores=np.array([[l[x] for x in SCORES] for l in labels])
    return {'trend_teacher_agreement':_classification(expected_trend,ref_trend,4),
            'bottleneck_teacher_agreement':_classification(expected_bottleneck,ref_bottleneck,6),
            'teacher_score_mse_vs_fixed_rule':float(np.mean((reference[:,:3]-expect_scores)**2)),
            'teacher_score_mae_by_name':dict(zip(SCORES,np.mean(np.abs(reference[:,:3]-expect_scores),axis=0).tolist())),
            'note':'Teacher agreement is NOT true resource-optimization benefit, and teacher prompt includes physics evidence.'}


def train_one(train,val,paired,variant,seed,out,teacher_model,epochs=160,patience=25,supervision_source="api_response"):
    if variant not in ('trend_aux','trend_aux_class_balanced','trend_aux_phys_reg'):
        raise ValueError('unknown fixed experiment')
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    model=TrendAwareStudent(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    tx,ty,tt,tb=[torch.as_tensor(a) for a in train]
    vx,vy,vt,vb=[torch.as_tensor(a) for a in val]
    hist=[];best=1e6;state=None;best_epoch=None;left=patience
    weights=None
    if variant!='trend_aux':
        counts=np.bincount(tt.numpy(),minlength=4)
        # Soft inverse-frequency weighting; stable in low sample regimes.
        w=np.sqrt(max(1,counts.max())/np.maximum(1,counts))
        weights=torch.tensor(w/w.mean(),dtype=torch.float32)
    from semantic.trend_features_v23 import trend_aux_99
    # Consistency is trained only with TRAIN rows; it never inspects test or validation labels.
    refs=[]
    for x in tx.numpy():
        label,_=physical_trend_from_99(x)
        refs.append(VALID_TRENDS.index(label))
    refs=torch.tensor(refs,dtype=torch.long)
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(tx)); train_losses=[]
        for idx in order.split(32):
            s,t,b=model(tx[idx]);y=ty[idx]
            loss=F.mse_loss(s,y)+0.5*F.cross_entropy(t,tt[idx],weight=weights)+0.5*F.cross_entropy(b,tb[idx])
            if variant=='trend_aux_phys_reg':
                # Separately disclosed physics-assisted training: references are deterministic.
                loss=loss+.20*F.cross_entropy(t,refs[idx])
            opt.zero_grad();loss.backward();opt.step()
            train_losses.append(float(loss.item())*len(idx))
        model.eval()
        with torch.no_grad():
            s,t,b=model(vx)
            loss=F.mse_loss(s,vy)+.5*F.cross_entropy(t,vt,weight=weights)+.5*F.cross_entropy(b,vb)
        val_loss=float(loss.item())
        hist.append({'epoch':epoch,'train_loss':sum(train_losses)/len(tx),'validation_loss':val_loss})
        if val_loss < best - 1e-7:
            best=val_loss;best_epoch=epoch;state={k:v.detach().clone() for k,v in model.state_dict().items()};left=patience
        else:
            left-=1
            if left==0:break
    model.load_state_dict(state)
    out.mkdir(parents=True,exist_ok=True)
    torch.save({'model_version':MODEL_VERSION,'state_dict':model.state_dict(),
                'feature_version':FEATURE_VERSION,'input_dim':FEATURE_DIMS,
                'hidden':list(model.hidden),'teacher_model':teacher_model,
                'teacher_prompt_version':PROMPT_VERSION,
                'supervision_source':supervision_source,'train_sample_count':len(tx),
                'validation_sample_count':len(vx), 'best_validation_loss':best,
                'best_epoch':best_epoch,'variant':variant,'seed':seed},out/'student_encoder_v23.pt')
    with (out/'training_history.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=['epoch','train_loss','validation_loss']);wr.writeheader();wr.writerows(hist)
    metrics,_=evaluate_arrays(model,val)
    report={'variant':variant,'seed':seed,'epochs_run':len(hist),'best_epoch':best_epoch,
            'best_validation_loss':best,'validation_teacher_imitation':metrics,
            'caution':'Only validation teacher imitation, not LLM unique value or PPO improvement.'}
    (out/'metrics_v23.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report


def benchmark(states,labels,student_path,out,epochs=160):
    paired,teacher=load_real_supervision(states,labels)
    if any(s['dataset_split']=='test' for s,l in paired):
        raise ValueError('Pre-PPO experiment refuses to touch labeled test split')
    train=arrays_for_split(paired,'train');val=arrays_for_split(paired,'validation')
    if train is None or val is None:
        raise ValueError('need independent train and validation labels')
    # Data-source equality check: physical rule from unchanged 99D input matches raw state.
    mismatched=[]
    for s,l in paired:
        ref,_=physical_trend_from_99(model_input(s))
        if ref!=physical_evidence(s)['recent_pending_workload_trend_10pct_reference']:
            mismatched.append(s['sample_id'])
    if mismatched:
        raise ValueError('99D online trend != offline teacher evidence: '+repr(mismatched[:5]))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    model,ckpt=load_student(student_path)
    old,old_preds=evaluate_arrays(model,val)
    physical=physics_evaluation(paired,'validation')
    variants=('trend_aux','trend_aux_class_balanced','trend_aux_phys_reg')
    models=[]
    for v in variants:
        for seed in (42,):
            report=train_one(train,val,paired,v,seed,out/(v+f'_seed{seed}'),teacher,epochs=epochs)
            models.append(report)
    report={
        'versions':{'feature':FEATURE_VERSION,'teacher_prompt':PROMPT_VERSION},
        'teacher':teacher,
        'counts':{'train':len(train[0]),'validation':len(val[0]),'test':0},
        'reference_equals_offline_in_99d':True,
        'v22_student_seed42':old,
        'physics_reference':physical,
        'v23_candidates':models,
        'analysis':'Trend rule has been supplied to the teacher prompt and predicts most teacher trends; this overlap is not incremental LLM value. Student comparisons require independently seeded PPO rollout and outcomes.',
    }
    # Do not auto-overwrite the user's v22 checkpoint. Selection remains explicit.
    (out/'comparison_v23.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--states',required=True);ap.add_argument('--labels',required=True)
    ap.add_argument('--student-v22',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--epochs',type=int,default=160)
    a=ap.parse_args();benchmark(a.states,a.labels,a.student_v22,a.out,a.epochs)

if __name__=='__main__':main()
