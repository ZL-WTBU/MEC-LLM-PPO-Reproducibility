"""Report paid annotation completeness without any API calls or key exposure.

Checks IDs, declared source, split, model provenance, label schema (when the
project's validator is installed), and records per scenario.
"""
import argparse,collections,json
from pathlib import Path


def read_jsonl(p):
    path=Path(p)
    if not path.exists():return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]


def summarize(states,labels,model=None,strict=False):
    pool={r['sample_id']:r for r in states};seen=set();violations=[]
    counts=collections.Counter();models=collections.Counter()
    split_scenes=collections.defaultdict(collections.Counter)
    token_totals=collections.Counter(); time_total=0.
    for item in labels:
        sid=item.get('sample_id');m=item.get('teacher_model_requested')
        if sid in seen:violations.append('duplicate '+str(sid))
        seen.add(sid)
        if sid not in pool:violations.append('unknown ID '+str(sid));continue
        if item.get('source')!='api_response':violations.append('non API label '+str(sid))
        if not isinstance(item.get('label'),dict):violations.append('missing label '+str(sid))
        if model is not None and m!=model:violations.append('wrong model '+str(sid)+': '+str(m))
        if not item.get('prompt_sha256'):violations.append('missing prompt hash '+str(sid))
        if strict:
            try:
                from semantic.prompting import validate_label
                from semantic.teacher_prompt_v22 import make_teacher_query_v22,prompt_hash
                validate_label(item['label'])
                expected=prompt_hash(make_teacher_query_v22(pool[sid]),m)
                if item.get('prompt_sha256')!=expected:
                    violations.append('prompt hash mismatch '+str(sid))
            except Exception as e:
                violations.append('invalid schema/prompt '+str(sid)+': '+type(e).__name__)
        split=pool[sid]['dataset_split'];scene=pool[sid]['scenario']
        counts[split]+=1;models[str(m)]+=1;split_scenes[split][scene]+=1
        usage=item.get('usage') or {}
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            token_totals[k]+=int(usage.get(k) or 0)
        time_total+=float(item.get('latency_seconds') or 0)
    targets=collections.Counter(r['dataset_split'] for r in states)
    return {'total_labels':len(labels),'labels_per_split':dict(counts),
            'remaining_per_split':{k:max(0,targets[k]-counts[k]) for k in sorted(targets)},
            'models':dict(models),'labels_per_scene':{k:dict(v) for k,v in split_scenes.items()},
            'usage_tokens':dict(token_totals),'api_latency_seconds_total':time_total,
            'issues':violations,'ready_for_training':not violations and
             counts['train']==targets['train'] and counts['validation']==targets['validation'] and
             len(models)==1}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--states',required=True)
    p.add_argument('--labels',default=None)
    p.add_argument('--labels-dir',default=None)
    p.add_argument('--model',default=None)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not a.labels and not a.labels_dir:raise ValueError('Specify --labels or --labels-dir')
    paths=([Path(a.labels)] if a.labels else [])
    if a.labels_dir:
        paths.extend(sorted(p for p in Path(a.labels_dir).glob('qwen_labels*.jsonl')
                            if not p.name.endswith('.failures.jsonl')))
    files={str(p.resolve()):p for p in paths}
    labels=[]
    for f in files.values():labels.extend(read_jsonl(f))
    result=summarize(read_jsonl(a.states),labels,a.model,strict=True)
    result['label_files']=[str(p) for p in files.values()]
    dst=Path(a.out);dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'total_labels':result['total_labels'],
                      'labels_per_split':result['labels_per_split'],
                      'remaining_per_split':result['remaining_per_split'],
                      'models':result['models'],
                      'issues':result['issues'][:5],
                      'status_file':str(dst)},ensure_ascii=False,indent=2))
    if result['issues']:raise SystemExit(2)

if __name__=='__main__':main()
