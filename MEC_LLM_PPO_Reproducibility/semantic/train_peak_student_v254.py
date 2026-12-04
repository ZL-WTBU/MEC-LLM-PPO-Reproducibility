"""Train V2.3-compatible student using new REAL Qwen API labels.

The 3,000 deterministic-rule labels must NEVER be fed as Qwen labels.
Epoch budget may be 320 but early stopping picks best validation checkpoint.
"""
import argparse,json
from pathlib import Path
from semantic.distill_v22 import load_real_supervision,arrays_for_split
from semantic.experiment_v23 import train_one


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--states',required=True)
    p.add_argument('--labels',required=True)
    p.add_argument('--out',default='runs/v254_students')
    p.add_argument('--train-seeds',nargs='+',type=int,default=[41,42,43])
    p.add_argument('--epochs',type=int,default=320)
    p.add_argument('--patience',type=int,default=45)
    a=p.parse_args()
    paired,model_name=load_real_supervision(a.states,a.labels)
    tr=arrays_for_split(paired,'train');va=arrays_for_split(paired,'validation')
    if tr is None or va is None:raise ValueError('Need real Qwen train and validation labels')
    rows=[]
    for seed in a.train_seeds:
        folder=Path(a.out)/('seed'+str(seed))
        r=train_one(tr,va,paired,'trend_aux_class_balanced',seed,folder,model_name,
                    epochs=a.epochs,patience=a.patience)
        rows.append(r)
        print('STUDENT',seed,'epoch',r['best_epoch'],'val',round(r['best_validation_loss'],5),flush=True)
    Path(a.out).mkdir(parents=True,exist_ok=True)
    (Path(a.out)/'summary.json').write_text(json.dumps({'results':rows,'labels_train':len(tr[0]),
                             'labels_validation':len(va[0]),'teacher_model':model_name},
                             indent=2,ensure_ascii=False),encoding='utf8')

if __name__=='__main__':main()
