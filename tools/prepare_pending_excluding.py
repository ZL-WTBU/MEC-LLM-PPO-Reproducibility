"""Prepare REAL missing teacher queries, excluding explicitly listed problematic IDs.

This module does not call any API, mutate existing labels, or create synthetic labels.
Only modifies the order/subset of states sent to the original labeler.
"""
import argparse
from collections import Counter
import json
from pathlib import Path


def read_jsonl(path):
    p=Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]


def prepare(states, existing, split, size, exclude_ids):
    if size < 1:
        raise ValueError('size must be positive')
    index={}
    for row in states:
        sid=row['sample_id']
        if sid in index:
            raise ValueError(f'duplicate source sample_id: {sid}')
        index[sid]=row
    completed=set()
    for label in existing:
        sid=label['sample_id']
        if sid in completed:
            raise ValueError(f'duplicate labeled sample_id: {sid}')
        completed.add(sid)
    excludes=set(exclude_ids)
    unknown=excludes-set(index)
    if unknown:
        raise ValueError(f'unknown excluded sample_id(s): {sorted(unknown)}')
    missing=[r for r in states if r['dataset_split']==split and r['sample_id'] not in completed]
    chosen=[r for r in missing if r['sample_id'] not in excludes][:size]
    return chosen, missing


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--states',required=True)
    ap.add_argument('--labels-dir',required=True)
    ap.add_argument('--split',choices=['train','validation','test'],required=True)
    ap.add_argument('--size',type=int,required=True)
    ap.add_argument('--exclude-id',action='append',default=[])
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    paths=sorted(p for p in Path(args.labels_dir).glob('qwen_labels*.jsonl')
                 if not p.name.endswith('.failures.jsonl'))
    labels=[row for p in paths for row in read_jsonl(p)]
    chosen,missing=prepare(read_jsonl(args.states),labels,args.split,args.size,args.exclude_id)
    dst=Path(args.out)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('w',encoding='utf-8') as f:
        for row in chosen:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({
        'split':args.split,
        'missing_before_exclusions':len(missing),
        'excluded_unlabeled':[s for s in args.exclude_id if s in {r['sample_id'] for r in missing}],
        'prepared_api_calls':len(chosen),
        'batch_scenarios':dict(Counter(r['scenario'] for r in chosen)),
        'output_states_file':str(dst),
        'existing_label_files':[p.name for p in paths],
    },indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
