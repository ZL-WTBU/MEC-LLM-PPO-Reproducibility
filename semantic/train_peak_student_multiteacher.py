"""Offline training of a V2.3-compatible student from authentic multi-Qwen annotations.

Does not issue API calls; does not rewrite source labels. The validation labels
are from Qwen3.8-Flash, a documented teacher/domain change from train split.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from semantic.features_v22 import FEATURE_DIMS, FEATURE_VERSION, model_input
from semantic.prompting import VALID_TRENDS, VALID_BOTTLENECKS, validate_label
from semantic.teacher_prompt_v22 import PROMPT_VERSION, make_teacher_query_v22, prompt_hash
from semantic.student_v23 import TrendAwareStudent, MODEL_VERSION, load_student_v23
from semantic.distill_v22 import arrays_for_split

SCORE_NAMES = ('congestion_score', 'communication_pressure', 'computation_pressure')

def read_rows(path):
    with open(path, 'r', encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]

def load_verified(states_path, label_paths, expected_train=960, expected_validation=191):
    states=read_rows(states_path)
    state_map={r['sample_id']:r for r in states}
    if len(state_map)!=len(states):
        raise ValueError('Duplicate IDs in source state pool')
    by_id={}; models=Counter(); splits=Counter(); source_files=Counter()
    for path in label_paths:
        for r in read_rows(path):
            sid=r['sample_id']
            if sid in by_id:
                raise ValueError('Duplicate label sample_id across files: '+sid)
            if sid not in state_map:
                raise ValueError('Unknown label sample_id: '+sid)
            requested=r.get('teacher_model_requested')
            if r.get('source')!='api_response' or not requested:
                raise ValueError('Unproven API provenance: '+sid)
            if r.get('teacher_model_reported')!=requested:
                raise ValueError('API reported a different model: '+sid)
            if r.get('prompt_version')!=PROMPT_VERSION:
                raise ValueError('Prompt version mismatch: '+sid)
            h=prompt_hash(make_teacher_query_v22(state_map[sid]),requested)
            if r.get('prompt_sha256')!=h:
                raise ValueError('Prompt/model/state SHA mismatch: '+sid)
            lab=validate_label(r['label'])
            model_input(state_map[sid])
            by_id[sid]=(state_map[sid],lab,requested)
            models[requested]+=1
            splits[state_map[sid]['dataset_split']]+=1
            source_files[Path(path).name]+=1
    if splits['train']!=expected_train or splits['validation']!=expected_validation or splits.get('test',0):
        raise ValueError(f'Unexpected split counts: {dict(splits)}; expected {expected_train} train, {expected_validation} validation, 0 test')
    # Prevent adjacent time slots from same simulated trajectory crossing splits.
    trajectory_splits=defaultdict(set)
    for r in states:
        trajectory_splits[r['trajectory_seed']].add(r['dataset_split'])
    if any(len(v)!=1 for v in trajectory_splits.values()):
        raise ValueError('Trajectory split leakage found in source states')
    paired=[(s,l) for s,l,_ in by_id.values()]
    if len(paired)!=expected_train+expected_validation:
        raise ValueError('Unexpected label total')
    model_by_split=Counter((s['dataset_split'],m) for s,l,m in by_id.values())
    audit={
       'valid_label_total':len(paired),
       'counts_by_split':dict(splits),
       'counts_by_model':dict(models),
       'counts_by_split_and_model':{f'{k[0]}:{k[1]}':v for k,v in sorted(model_by_split.items())},
       'counts_by_file':dict(source_files),
       'prompt_version':PROMPT_VERSION,
       'feature_version':FEATURE_VERSION,
       'input_dimensions':FEATURE_DIMS,
       'test_split_read_as_labels':False,
       'data_caveat':'Train labels from Max teacher models and validation labels from Flash teacher. Validation measures imitation under a teacher change, not an isolated generalization estimate.'
    }
    return paired,audit

def metrics(model,arrays):
    x,s,t,b=arrays
    model.eval()
    with torch.no_grad():
        sc,tt,bb=model(torch.as_tensor(x))
        sc=sc.detach().cpu().numpy()
        tt=tt.argmax(-1).cpu().numpy();bb=bb.argmax(-1).cpu().numpy()
    def cls(y,p,n,names):
        recall=[];f1=[]
        for i in range(n):
            tp=int(np.sum((y==i)&(p==i)))
            fp=int(np.sum((y!=i)&(p==i)))
            fn=int(np.sum((y==i)&(p!=i)))
            recall.append(tp/(tp+fn) if (tp+fn)>0 else None)
            f1.append(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn)>0 else 0.)
        return {'accuracy':float(np.mean(p==y)),
                'macro_f1':float(np.mean(f1)),
                'recall_by_class':dict(zip(names,recall)),
                'class_support':dict(zip(names,[int(np.sum(y==i)) for i in range(n)]))}
    return {
      'score_mae_by_name':dict(zip(SCORE_NAMES,np.mean(abs(sc-s),axis=0).astype(float).tolist())),
      'score_mse':float(np.mean((sc-s)**2)),
      'trend':cls(t,tt,len(VALID_TRENDS),VALID_TRENDS),
      'bottleneck':cls(b,bb,len(VALID_BOTTLENECKS),VALID_BOTTLENECKS)}

def train_one(train,val,seed,out,teacher_models,epochs,patience):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    model=TrendAwareStudent()
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    tx,ty,tt,tb=[torch.as_tensor(a) for a in train]
    vx,vy,vt,vb=[torch.as_tensor(a) for a in val]
    counts=np.bincount(tt.numpy(),minlength=len(VALID_TRENDS))
    weights=np.sqrt(max(1,counts.max())/np.maximum(1,counts))
    weights=torch.as_tensor(weights/weights.mean(),dtype=torch.float32)
    best=float('inf');best_state=None;best_epoch=None;stale=0;history=[]
    for epoch in range(1,epochs+1):
        model.train();order=torch.randperm(len(tx));losses=[]
        for idx in order.split(32):
            score,trend,bt=model(tx[idx]);y=ty[idx]
            loss=(F.mse_loss(score,y)+0.5*F.cross_entropy(trend,tt[idx],weight=weights)
                  +0.5*F.cross_entropy(bt,tb[idx]))
            opt.zero_grad();loss.backward();opt.step()
            losses.append(float(loss.item())*len(idx))
        model.eval()
        with torch.no_grad():
            score,trend,bt=model(vx)
            vl=(F.mse_loss(score,vy)+0.5*F.cross_entropy(trend,vt,weight=weights)
                +0.5*F.cross_entropy(bt,vb)).item()
        history.append({'epoch':epoch,'train_loss':sum(losses)/len(tx),'validation_loss':float(vl)})
        if vl < best-1e-7:
            best=float(vl);best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            stale=0
        else:
            stale+=1
            if stale>=patience:break
    model.load_state_dict(best_state)
    out.mkdir(parents=True,exist_ok=True)
    filename=out/'student_encoder_v23.pt'
    torch.save({
      'model_version':MODEL_VERSION,'state_dict':model.state_dict(),
      'feature_version':FEATURE_VERSION,'input_dim':FEATURE_DIMS,
      'hidden':list(model.hidden),'teacher_model':'multi-qwen',
      'teacher_models':list(sorted(teacher_models)),
      'teacher_prompt_version':PROMPT_VERSION,
      'supervision_source':'api_response',
      'train_sample_count':len(tx),'validation_sample_count':len(vx),
      'best_validation_loss':best,'best_epoch':best_epoch,
      'variant':'trend_aux_class_balanced','seed':seed},filename)
    with (out/'training_history.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]))
        w.writeheader();w.writerows(history)
    # Ensure V2.5.4 PPO can read the checkpoint unchanged.
    restored,_=load_student_v23(filename)
    val_results=metrics(restored,val)
    report={'seed':seed,'best_epoch':best_epoch,'epochs_run':len(history),
            'best_validation_loss':best,'validation_teacher_imitation':val_results,
            'checkpoint':str(filename),
            'interpretation':'Validation measures imitation of Qwen3.8-Flash labels; PPO reward improvement must be tested separately.'}
    (out/'metrics_v23.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['audit','train'],default='audit')
    p.add_argument('--states',required=True)
    p.add_argument('--labels',nargs='+',required=True)
    p.add_argument('--out',default='runs/v254_students')
    p.add_argument('--expected-train',type=int,default=960)
    p.add_argument('--expected-validation',type=int,default=191)
    p.add_argument('--train-seeds',nargs='+',type=int,default=[41,42,43])
    p.add_argument('--epochs',type=int,default=320)
    p.add_argument('--patience',type=int,default=45)
    a=p.parse_args()
    paired,audit=load_verified(a.states,a.labels,a.expected_train,a.expected_validation)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'teacher_provenance_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
    if a.stage=='audit':return
    train=arrays_for_split(paired,'train')
    validation=arrays_for_split(paired,'validation')
    model_names=audit['counts_by_model'].keys()
    reports=[]
    for seed in a.train_seeds:
        dest=out/f'seed{seed}'
        if (dest/'student_encoder_v23.pt').exists():
            if __import__('os').environ.get('MEC_SKIP_COMPLETED'):
                continue
            raise FileExistsError('Refusing to overwrite existing checkpoint: '+str(dest))
        r=train_one(train,validation,seed,dest,model_names,a.epochs,a.patience)
        reports.append(r)
        print('STUDENT',seed,'best_epoch',r['best_epoch'],'val_loss',round(r['best_validation_loss'],5),flush=True)
    summary={'results':reports,'labels_train':len(train[0]),'labels_validation':len(validation[0]),
             'teacher_models':list(sorted(model_names)),
             'warning':'Teacher imitation is not downstream reward evidence.'}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
