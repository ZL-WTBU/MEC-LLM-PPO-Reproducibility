"""Select up to N *unlabeled* states, across all model-specific label files.

This prevents repeat API spending when the user changes Qwen model/account.
"""
import argparse,collections,json
from pathlib import Path
from tools.prepare_peak_pool_order import read_jsonl


def select_pending(states, prior_labels, split='train', size=100):
    seen={r['sample_id'] for r in prior_labels}
    pending=[r for r in states if r['dataset_split']==split and r['sample_id'] not in seen]
    return pending[:size]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--states',required=True)
    p.add_argument('--labels-dir',required=True)
    p.add_argument('--split',choices=['train','validation'],required=True)
    p.add_argument('--size',type=int,default=100)
    p.add_argument('--out',required=True)
    p.add_argument('--target-labels',default=None)
    p.add_argument('--model',default=None)
    a=p.parse_args()
    if not 1<=a.size<=100:raise ValueError('1 <= size <= 100 required')
    if a.target_labels and Path(a.target_labels).exists():
        existing=read_jsonl(a.target_labels)
        actual={r.get('teacher_model_requested') for r in existing}
        if a.model and actual and actual!={a.model}:
            raise ValueError('Target labels contain a different Qwen model! Use a new qwen_labels_<model>.jsonl file before making paid requests.')
    files=sorted(p for p in Path(a.labels_dir).glob('qwen_labels*.jsonl')
                 if not p.name.endswith('.failures.jsonl'))
    prior=[]
    for f in files:prior.extend(read_jsonl(f))
    rows=select_pending(read_jsonl(a.states),prior,a.split,a.size)
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'batch_split':a.split,'to_annotate':len(rows),
           'previous_label_files':[x.name for x in files],
           'batch_scenarios':dict(collections.Counter(r['scenario'] for r in rows)),
           'file':str(out)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
