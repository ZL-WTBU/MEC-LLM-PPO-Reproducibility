"""Reorder V2.5.4 samples for scene-balanced 100-call batches; never change samples.

The original state file remains authoritative for later student distillation.
Only the order of records changes, so prompt/model hashes remain unchanged.
"""
import argparse,collections,hashlib,json,random
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def interleave(rows, seed=20261107):
    rng=random.Random(seed)
    result=[]
    for split in ('train','validation','test'):
        groups=collections.defaultdict(list)
        for r in rows:
            if r['dataset_split']==split:
                groups[r['scenario']].append(r)
        for group in groups.values():
            # Interleave workload strata to improve diversity in the first 100 calls.
            strata=collections.defaultdict(list)
            for row in group:
                strata[row.get('sampling_stratum','unknown')].append(row)
            for v in strata.values():rng.shuffle(v)
            group[:]=[]
            while any(strata.values()):
                for k in sorted(strata):
                    if strata[k]:group.append(strata[k].pop())
        while any(groups.values()):
            for k in sorted(groups):
                if groups[k]:result.append(groups[k].pop(0))
    if len(result)!=len(rows) or len({r['sample_id'] for r in result})!=len(rows):
        raise ValueError('sample lost or duplicated')
    original={r['sample_id']:json.dumps(r,sort_keys=True,ensure_ascii=False) for r in rows}
    shuffled={r['sample_id']:json.dumps(r,sort_keys=True,ensure_ascii=False) for r in result}
    if original!=shuffled: raise AssertionError('record content changed')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=20261107)
    a=p.parse_args()
    src=Path(a.input);dest=Path(a.output)
    if dest.resolve()==src.resolve():raise ValueError('Do not overwrite authoritative pool')
    rows=read_jsonl(src)
    shuffled=interleave(rows,a.seed)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',encoding='utf-8') as f:
        for row in shuffled:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    counts={split:sum(r['dataset_split']==split for r in shuffled)
            for split in ('train','validation','test')}
    first100=shuffled[:100]
    print(json.dumps({'records_preserved':len(shuffled),
        'counts':counts,'first_100_train_scenarios':dict(collections.Counter(r['scenario'] for r in first100)),
        'input_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
        'output_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
        'note':'Only row ordering changed; identical sample IDs and contents.'},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
