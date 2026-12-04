"""Supervised student distillation with strict real-API provenance requirements.

Train / validation splits are by trajectory, not random adjacent time slots.
The held-out test split is evaluated only once after checkpoint selection.
"""
import argparse
import csv
import json
from pathlib import Path
import random
import numpy as np
from semantic.features_v22 import model_input, FEATURE_VERSION, FEATURE_DIMS
from semantic.teacher_prompt_v22 import PROMPT_VERSION,make_teacher_query_v22,prompt_hash
from semantic.prompting import validate_label, VALID_TRENDS, VALID_BOTTLENECKS
from semantic.label_offline_v22 import read_jsonl
from semantic.student_v22 import SemanticStudent,load_student

SCORES=('congestion_score','communication_pressure','computation_pressure')


def load_real_supervision(states_path, labels_path):
    rows=read_jsonl(states_path)
    labels=read_jsonl(labels_path)
    from collections import Counter
    if len({r['sample_id'] for r in rows})!=len(rows):
        raise ValueError('duplicate state sample IDs')
    if len({r['sample_id'] for r in labels})!=len(labels):
        raise ValueError('duplicate label sample IDs')
    states={r['sample_id']:r for r in rows}
    paired=[]
    models=set()
    for r in labels:
        sid=r['sample_id']
        if sid not in states:
            raise ValueError('label sample ID not found in source dataset')
        if r.get('source')!='api_response' or not r.get('teacher_model_requested'):
            raise ValueError('non-API or unproven teacher label rejected')
        if r.get('prompt_version')!=PROMPT_VERSION:
            raise ValueError('incompatible teacher prompt version')
        required_hash=prompt_hash(make_teacher_query_v22(states[sid]),r['teacher_model_requested'])
        if r.get('prompt_sha256')!=required_hash:
            raise ValueError('model/prompt/source mismatch detected')
        label=validate_label(r['label'])
        model_input(states[sid])
        models.add(r['teacher_model_requested'])
        paired.append((states[sid],label))
    if len(models)!=1:
        raise ValueError('all teacher labels must use the same model')
    split_groups={}
    for r in rows:
        split_groups.setdefault(r['trajectory_seed'],set()).add(r['dataset_split'])
    if any(len(s)!=1 for s in split_groups.values()):
        raise ValueError('trajectory leakage between splits')
    return paired,next(iter(models))


def arrays_for_split(paired,split):
    matching=[(r,l) for r,l in paired if r['dataset_split']==split]
    if not matching:
        return None
    features=np.stack([model_input(r) for r,l in matching]).astype(np.float32)
    scores=np.asarray([[float(l[k]) for k in SCORES] for r,l in matching],dtype=np.float32)
    trends=np.asarray([VALID_TRENDS.index(l['load_trend']) for r,l in matching],dtype=np.int64)
    bottlenecks=np.asarray([VALID_BOTTLENECKS.index(l['bottleneck_type']) for r,l in matching],dtype=np.int64)
    return features,scores,trends,bottlenecks


def score_model(student, arrays, torch):
    student.eval()
    with torch.no_grad():
        x,y,t,b=[torch.as_tensor(v) for v in arrays]
        scores,trend,bt=student(x)
        mse=torch.mean((scores-y)**2).item()
        trend_accuracy=(trend.argmax(-1)==t).float().mean().item()
        bottleneck_accuracy=(bt.argmax(-1)==b).float().mean().item()
    return {'score_mse':mse,'trend_accuracy':trend_accuracy,'bottleneck_accuracy':bottleneck_accuracy}


def train_student(states_path,labels_path,out_dir,seed=42,epochs=160,patience=25,
                  lr=1e-3,score_weight=1.0,classification_weight=0.5):
    import torch
    import torch.nn.functional as F
    if epochs<1 or patience<1:
        raise ValueError('invalid epochs or patience')
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    paired,teacher_model=load_real_supervision(states_path,labels_path)
    train=arrays_for_split(paired,'train');val=arrays_for_split(paired,'validation')
    test=arrays_for_split(paired,'test')
    if train is None or val is None:
        raise ValueError('real teacher labels must include train and validation trajectories')
    if len(train[0])<5 or len(val[0])<5:
        raise ValueError('too few real teacher labels for safe training/validation')
    model=SemanticStudent()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    tx,ty,tt,tb=[torch.as_tensor(a) for a in train]
    vx,vy,vt,vb=[torch.as_tensor(a) for a in val]
    history=[];best_loss=float('inf');best_state=None;patience_left=patience
    for epoch in range(1,epochs+1):
        model.train()
        order=torch.randperm(len(tx))
        for positions in order.split(32):
            s,t,b=model(tx[positions]);yy=ty[positions]
            loss=score_weight*F.mse_loss(s,yy)+classification_weight*(
                F.cross_entropy(t,tt[positions])+F.cross_entropy(b,tb[positions]))
            optimizer.zero_grad();loss.backward();optimizer.step()
        model.eval()
        with torch.no_grad():
            s,t,b=model(vx)
            vl=(score_weight*F.mse_loss(s,vy)+classification_weight*(
                F.cross_entropy(t,vt)+F.cross_entropy(b,vb))).item()
        history.append({'epoch':epoch,'validation_loss':vl})
        if vl<best_loss-1e-7:
            best_loss=vl
            best_state={name:value.detach().clone() for name,value in model.state_dict().items()}
            patience_left=patience
        else:
            patience_left-=1
            if patience_left<=0:
                break
    model.load_state_dict(best_state)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    torch.save({
        'state_dict':model.state_dict(),
        'hidden':list(model.hidden),
        'input_dim':FEATURE_DIMS,'feature_version':FEATURE_VERSION,
        'teacher_prompt_version':PROMPT_VERSION,
        'supervision_source':'api_response',
        'teacher_model':teacher_model,
        'train_sample_count':int(len(tx)),
        'validation_sample_count':int(len(vx)),
        'best_validation_loss':best_loss,
    },out/'student_encoder.pt')
    with (out/'training_history.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,['epoch','validation_loss']);w.writeheader();w.writerows(history)
    metrics={'teacher_model':teacher_model,'sample_counts':{
                'train':len(tx),'validation':len(vx),'test':len(test[0]) if test else 0},
             'validation':score_model(model,val,torch),
             'test':score_model(model,test,torch) if test is not None else None,
             'best_validation_loss':best_loss,
             'epochs_run':len(history),
             'warning':'Teacher imitation metrics are NOT resource optimization evidence.'}
    (out/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--states',default='datasets/semantic_states.jsonl')
    parser.add_argument('--labels',default='datasets/real_llm_labels.jsonl')
    parser.add_argument('--out',default='runs/semantic_student_v22')
    parser.add_argument('--epochs',type=int,default=160)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    result=train_student(args.states,args.labels,args.out,seed=args.seed,epochs=args.epochs)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
