"""Prepare Qwen prompts by default (zero API requests); --execute explicitly opts into billing."""
import argparse,os
from pathlib import Path
from launcher_common import setup,new_output,execute
ROOT=setup();p=argparse.ArgumentParser()
p.add_argument('--states',default='datasets/peak_teacher_pool_v254/peak_states_interleaved_v254.jsonl')
p.add_argument('--model',default='qwen3.8-max');p.add_argument('--split',choices=['train','validation','test','all'],default='train')
p.add_argument('--out-dir',default=None);p.add_argument('--execute',action='store_true');p.add_argument('--max-calls',type=int,default=0)
p.add_argument('--disable-thinking',action='store_true');a=p.parse_args()
if a.execute and a.max_calls<1: p.error('Paid calls require --max-calls positive integer')
if a.execute and not os.environ.get('OPENAI_API_KEY'):p.error('Set environment variable OPENAI_API_KEY locally before paid calls')
out=Path(a.out_dir) if a.out_dir else new_output('teacher_label')
out.mkdir(parents=True,exist_ok=True)
args=['--states',a.states,'--model',a.model,'--only-split',a.split,'--out',out/'labels.jsonl','--prompts-out',out/'prompts.jsonl']
if a.disable_thinking:args+=['--disable-thinking']
if a.execute:args+=['--execute','--max-calls',a.max_calls]
execute('semantic.label_offline_v22',args)
print('LABEL_DIR:',out, 'PAID API CALLS:',a.max_calls if a.execute else 0)
