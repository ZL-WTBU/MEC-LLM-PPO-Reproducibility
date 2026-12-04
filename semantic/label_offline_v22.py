"""Opt-in real cloud LLM labeling. Default is a NO-NETWORK dry run.

Always require --execute AND --max-calls for paid calls. Labels are append-only,
resumable and tied to exact prompt/model hashes. No fake teacher labels generated.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from semantic.teacher_prompt_v22 import make_teacher_query_v22,prompt_hash
from semantic.teacher_api_v22 import TeacherAPI,DEFAULT_API_URL,LLMResponseError


def read_jsonl(path):
    with open(path,'r',encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def load_completed(path):
    if not Path(path).exists():
        return {}
    records=read_jsonl(path)
    done={}
    for row in records:
        sid=row['sample_id']
        if sid in done:
            raise ValueError(f'duplicate label sample_id in existing file: {sid}')
        done[sid]=row
    return done


def planned_queries(states, model, split='all'):
    if split not in ('all','train','validation','test'):
        raise ValueError('invalid data split')
    selected=[x for x in states if split=='all' or x['dataset_split']==split]
    queries=[make_teacher_query_v22(x) for x in selected]
    ids=[x['sample_id'] for x in queries]
    if len(set(ids))!=len(ids):
        raise ValueError('duplicate sample IDs')
    return queries


def label_batch(queries, model, out_path, api=None, max_calls=0,
                decoding=None, cost_input_per_million=None, cost_output_per_million=None):
    """Used only by explicit CLI execute. Test API injection is allowed.

    Existing IDs must match the *same* prompt+model hash before being skipped.
    """
    if api is None:
        raise ValueError('API client required; no implicit service calls')
    if max_calls<1:
        raise ValueError('max_calls must be positive')
    out_path=Path(out_path)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    done=load_completed(out_path)
    pending=[]
    for query in queries:
        h=prompt_hash(query,model)
        existing=done.get(query['sample_id'])
        if existing:
            if existing.get('prompt_sha256')!=h:
                raise ValueError('existing sample ID has a different prompt/model hash; use separate file')
        else:
            pending.append(query)
    added=[]
    with out_path.open('a',encoding='utf8') as file:
        for q in pending[:max_calls]:
            try:
                reply=api.annotate(q)
            except LLMResponseError as error:
                # This is a provider response; it MAY be billed even if no label
                # could be parsed. Write safe, non-sensitive usage metadata.
                failure_path=Path(str(out_path)+'.failures.jsonl')
                failure={
                    'sample_id':q['sample_id'],
                    'teacher_model_requested':model,
                    'prompt_sha256':prompt_hash(q,model),
                    'failed_at_utc':datetime.now(timezone.utc).isoformat(),
                    'error_type':type(error).__name__,
                    'message':str(error),
                    'response_metadata':error.metadata,
                }
                with failure_path.open('a',encoding='utf8') as failure_file:
                    failure_file.write(json.dumps(failure,ensure_ascii=False,allow_nan=False)+'\n')
                raise RuntimeError(f'LLM returned an unusable response; non-sensitive diagnostics saved to {failure_path}: {error}') from None
            row={
                'sample_id':q['sample_id'],
                'source':'api_response',
                'teacher_model_requested':model,
                'teacher_model_reported':reply['response_model'],
                'prompt_version':q['prompt_version'],
                'prompt_sha256':prompt_hash(q,model),
                'label':reply['label'],
                'response_text':reply['response_text'],
                'usage':reply['usage'],
                'latency_seconds':reply['latency_seconds'],
                'generated_at_utc':datetime.now(timezone.utc).isoformat(),
                'decoding':decoding or {},
            }
            t=reply['usage'].get('prompt_tokens'); c=reply['usage'].get('completion_tokens')
            if cost_input_per_million is not None and cost_output_per_million is not None and t is not None and c is not None:
                row['estimated_api_cost_usd']=(t*cost_input_per_million+c*cost_output_per_million)/1e6
            file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            file.flush()
            added.append(row)
    return added, len(pending)-len(added), len(done)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--states',default='datasets/semantic_states.jsonl')
    parser.add_argument('--out',default='datasets/real_llm_labels.jsonl')
    parser.add_argument('--prompts-out',default='datasets/teacher_prompts_v22.jsonl')
    parser.add_argument('--only-split',choices=['all','train','validation','test'],default='all')
    parser.add_argument('--model',required=True,help='real provider model ID')
    parser.add_argument('--api-url',default=DEFAULT_API_URL)
    parser.add_argument('--key-env',default='OPENAI_API_KEY',help='environment variable name; never a key value')
    parser.add_argument('--temperature',type=float,default=None)
    parser.add_argument('--max-output-tokens',type=int,default=300)
    parser.add_argument('--max-tokens-field',choices=['max_tokens','max_completion_tokens'],default='max_tokens')
    parser.add_argument('--no-json-mode',action='store_true')
    parser.add_argument('--retries',type=int,default=0,help='extra retry requests per sample; default 0 limits paid requests')
    parser.add_argument('--timeout-seconds',type=int,default=90,help='HTTP request timeout in seconds; default 90')
    parser.add_argument('--disable-thinking',action='store_true',help='Qwen-compatible: request non-thinking mode for short JSON labels')
    parser.add_argument('--execute',action='store_true',help='explicitly authorize paid cloud requests')
    parser.add_argument('--max-calls',type=int,default=0,help='hard upper bound on NEW paid calls')
    parser.add_argument('--input-price-per-million',type=float,default=None)
    parser.add_argument('--output-price-per-million',type=float,default=None)
    args=parser.parse_args()
    states=read_jsonl(args.states)
    queries=planned_queries(states,args.model,args.only_split)
    write_jsonl(args.prompts_out,queries)
    print(f'Prepared {len(queries)} versioned teacher prompts: {args.prompts_out}')
    if not args.execute:
        print('DRY RUN: zero LLM calls, zero API token consumption.')
        print('Prompt characters for first 3:',[len(q['system_prompt'])+len(q['user_prompt']) for q in queries[:3]])
        return
    if args.max_calls<1:
        parser.error('--execute also requires a positive --max-calls limit')
    if args.retries<0:
        parser.error('--retries cannot be negative')
    if not 10 <= args.timeout_seconds <= 600:
        parser.error('--timeout-seconds must be within 10 to 600')
    key=os.environ.get(args.key_env)
    if not key:
        parser.error(f'missing API key in environment variable {args.key_env}')
    api=TeacherAPI(
        model=args.model,api_key=key,api_url=args.api_url,
        temperature=args.temperature,max_tokens=args.max_output_tokens,
        max_tokens_field=args.max_tokens_field,json_mode=not args.no_json_mode,
        timeout=args.timeout_seconds,retry=args.retries,
        enable_thinking=False if args.disable_thinking else None,
    )
    added,remaining,previous=label_batch(
        queries,args.model,args.out,api,max_calls=args.max_calls,
        decoding={'temperature':args.temperature,'max_output_tokens':args.max_output_tokens,
                  'max_tokens_field':args.max_tokens_field,'json_mode':not args.no_json_mode,
                  'enable_thinking':False if args.disable_thinking else None},
        cost_input_per_million=args.input_price_per_million,
        cost_output_per_million=args.output_price_per_million,
    )
    print(f'Existing validated entries: {previous}; newly annotated: {len(added)}; pending: {remaining}')
    print(f'Actual recorded usage: input={sum(x["usage"]["prompt_tokens"] or 0 for x in added)}, '
          f'output={sum(x["usage"]["completion_tokens"] or 0 for x in added)} tokens')
    if added and all('estimated_api_cost_usd' in x for x in added):
        print(f'Estimated billed cost from user-supplied rates: ${sum(x["estimated_api_cost_usd"] for x in added):.5f}')
    print('Verified raw labels written:',args.out)

if __name__=='__main__':
    main()
