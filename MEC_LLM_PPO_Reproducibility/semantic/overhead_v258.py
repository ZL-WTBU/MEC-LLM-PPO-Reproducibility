"""V2.5.8 MEC cost and CPU inference audit. No remote API requests; no training.

Stages:
  audit: Recompute teacher API usage and request latency from FINAL local JSONL files.
  benchmark: Load FROZEN student and PPO/SAC weights; time decision inference on CPU.
  training-time: Estimate 512K training duration from initial and final checkpoint mtimes.
  report: Merge evidence, optionally apply user-supplied provider prices, package results.

Do not use the output of a different training run as if this measures all online costs:
`benchmark` starts from a precomputed, normalized 99D physical observation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

TEACHER_NAMES = (
    ('qwen_labels_v254.jsonl', 'qwen3.8-max'),
    ('qwen_labels_qwen37max.jsonl', 'qwen3.7-max'),
    ('qwen_labels_qwen38flash.jsonl', 'qwen3.8-flash'),
)
METHODS = (
    ('LLM-PPO', 'student_v23', 'PPO'),
    ('Raw-PPO', 'numeric99', 'PPO'),
    ('Rule-PPO', 'rule112', 'PPO'),
    ('LearnedEncoder-PPO', 'learned112', 'PPO'),
    ('SAC', 'sac_numeric99', 'SAC'),
)


def _json_dump(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _csv_dump(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with p.open('w', newline='', encoding='utf-8-sig') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _pct(values, percent):
    a = sorted(float(v) for v in values)
    if not a:
        return None
    r = (len(a) - 1) * percent / 100
    lo, hi = math.floor(r), math.ceil(r)
    if lo == hi:
        return a[lo]
    return a[lo] * (hi - r) + a[hi] * (r - lo)


def audit_rows(file_pairs):
    all_ids = set()
    results = []
    for filename, expected_model in file_pairs:
        filename = Path(filename)
        if not filename.is_file():
            raise FileNotFoundError('Teacher JSONL is missing: ' + str(filename))
        lat, prompt, completion, usage_total, n = [], 0, 0, 0, 0
        with filename.open(encoding='utf-8-sig') as source:
            for lineno, line in enumerate(source, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get('source') != 'api_response':
                    raise ValueError(f'Non-API label in {filename}:{lineno}')
                actual = item.get('teacher_model_reported')
                if actual != expected_model or item.get('teacher_model_requested') != expected_model:
                    raise ValueError(f'Unexpected model in {filename}:{lineno}: {actual}')
                ident = item.get('sample_id')
                if not ident or ident in all_ids:
                    raise ValueError(f'Duplicate/empty sample ID in {filename}:{lineno}: {ident}')
                all_ids.add(ident)
                values = item['usage']
                p, c, t = (int(values[key]) for key in ('prompt_tokens','completion_tokens','total_tokens'))
                if p < 0 or c < 0 or t != p+c:
                    raise ValueError(f'Token accounting mismatch in {filename}:{lineno}')
                delay = float(item['latency_seconds'])
                if not math.isfinite(delay) or delay < 0:
                    raise ValueError(f'Bad latency in {filename}:{lineno}')
                prompt += p; completion += c; usage_total += t; lat.append(delay); n += 1
        if not lat:
            raise ValueError('Empty teacher response file: ' + str(filename))
        results.append({
            'model': expected_model, 'valid_calls': n,
            'input_tokens': prompt, 'output_tokens': completion, 'total_tokens': usage_total,
            'latency_total_s': round(sum(lat), 6),
            'latency_mean_s': round(statistics.mean(lat), 6),
            'latency_median_s': round(statistics.median(lat), 6),
            'latency_p95_s': round(_pct(lat, 95), 6),
        })
    return results


def aggregate_teacher(rows):
    n = sum(x['valid_calls'] for x in rows)
    return {
        'valid_calls': n,
        'input_tokens': sum(x['input_tokens'] for x in rows),
        'output_tokens': sum(x['output_tokens'] for x in rows),
        'total_tokens': sum(x['total_tokens'] for x in rows),
        'latency_total_s': round(sum(x['latency_total_s'] for x in rows), 6),
        'latency_weighted_mean_s': round(sum(x['latency_total_s'] for x in rows) / n, 6),
    }


def teacher_audit(args):
    source = Path(args.teacher_root)
    pairs = [(source / fn, model) for fn, model in TEACHER_NAMES]
    missing = [str(p) for p, _ in pairs if not p.is_file()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if missing:
        snapshot = Path(args.verified_snapshot)
        if not snapshot.is_file():
            raise FileNotFoundError('Teacher files missing, snapshot missing:\n' + '\n'.join(missing))
        data = json.loads(snapshot.read_text(encoding='utf-8'))
        data['source_type'] = 'verified_snapshot_from_archived_api_response_logs'
        data['local_jsonl_reaudited'] = False
        data['missing_local_jsonl'] = missing
        print('NOTE: Local API logs unavailable. Using included audited summary; no calls fabricated.')
    else:
        rows = audit_rows(pairs)
        data = {'source_type': 'local_api_response_jsonl',
                'local_jsonl_reaudited': True, 'per_model': rows, 'overall': aggregate_teacher(rows),
                'scope': 'Valid API responses only; failed requests and service charges are not in these label records.'}
        print('Audited', data['overall']['valid_calls'], 'valid local API responses.')
    _json_dump(out / 'teacher_audit.json', data)
    _csv_dump(out / 'teacher_models.csv', data['per_model'])
    print('Teacher tokens:', data['overall']['total_tokens'],
          'sum response latency seconds:', data['overall']['latency_total_s'])


def _checkpoint_path(args, method, mode, seed):
    if method == 'SAC':
        return Path(args.sac_root) / 'models' / mode / f'seed{seed}'
    if method == 'LearnedEncoder-PPO':
        return Path(args.learned_root) / 'models' / mode / f'seed{seed}'
    return Path(args.ppo_root) / 'models' / mode / f'seed{seed}'


def checkpoint_timing(args):
    rows = []
    for method, mode, algo in METHODS:
        for seed in args.train_seeds:
            folder = _checkpoint_path(args, method, mode, seed)
            first = folder / 'checkpoint_0.zip'
            last = folder / ('sac_model.zip' if algo == 'SAC' else 'ppo_model.zip')
            meta = folder / 'metadata.json'
            row = {'method': method, 'seed': seed, 'first_checkpoint_exists': first.is_file(),
                   'final_model_exists': last.is_file(), 'timesteps_recorded': None,
                   'checkpoint_mtime_duration_s': None, 'checkpoint_mtime_duration_min': None,
                   'status': 'missing checkpoints'}
            if meta.is_file():
                d = json.loads(meta.read_text(encoding='utf-8'))
                row['timesteps_recorded'] = d.get('timesteps')
            if first.is_file() and last.is_file():
                elapsed = last.stat().st_mtime - first.stat().st_mtime
                if elapsed > 0:
                    row['checkpoint_mtime_duration_s'] = round(elapsed, 3)
                    row['checkpoint_mtime_duration_min'] = round(elapsed / 60, 3)
                    row['status'] = 'mtime estimate, includes evaluations/checkpoints, not directly instrumented'
                else:
                    row['status'] = 'invalid or changed file timestamps'
            rows.append(row)
    _csv_dump(Path(args.out) / 'training_time_checkpoint_estimates.csv', rows)
    _json_dump(Path(args.out) / 'training_time_checkpoint_estimates.json', {
        'method': 'File modification time difference: final model minus checkpoint_0.zip',
        'limitation': 'File timestamps may change when copied; training had periodic evaluation; not an instrumented training-only stopwatch.',
        'rows': rows,
    })
    for row in rows:
        print('TRAIN TIME', row['method'], 'seed', row['seed'], row['checkpoint_mtime_duration_min'], row['status'])


def _sample_observations(seed, count):
    # Generate actual, causal 99D MEC observations. Action is used only to collect varied states.
    import numpy as np
    from semantic.peak_ppo_v254 import make_env
    env = make_env('numeric99', scene='reference', training=False, seed=int(seed))
    env.action_space.seed(int(seed) + 2701)
    result = []
    try:
        obs, _ = env.reset(seed=int(seed))
        for index in range(count):
            x = np.asarray(obs, dtype=np.float32).copy()
            if x.shape != (99,) or not np.isfinite(x).all():
                raise ValueError('Reference MEC observation must be finite 99D')
            result.append(x)
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                obs, _ = env.reset(seed=int(seed) + index + 1)
        return result
    finally:
        env.close()


def _timed(fn, xs, loops, warmups):
    import gc
    for i in range(warmups):
        fn(xs[i % len(xs)])
    samples = []
    gc_was_on = gc.isenabled()
    if gc_was_on:
        gc.disable()
    try:
        for j in range(loops):
            start = time.perf_counter_ns()
            fn(xs[j % len(xs)])
            samples.append((time.perf_counter_ns() - start) / 1_000_000)
    finally:
        if gc_was_on:
            gc.enable()
    return {'calls': loops, 'mean_ms': round(statistics.mean(samples), 6),
            'median_ms': round(statistics.median(samples), 6),
            'p95_ms': round(_pct(samples, 95), 6),
            'min_ms': round(min(samples), 6), 'max_ms': round(max(samples), 6)}


def inference(args):
    import numpy as np
    import torch
    from stable_baselines3 import PPO, SAC
    import stable_baselines3
    from semantic.student_v23 import load_student_v23
    from semantic.student_v22 import predict_semantics
    from semantic.peak_learned_encoder_v256 import Learned13Extractor  # noqa: F401: SB3 pickle class import

    torch.set_num_threads(args.torch_threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.train_seeds:
        student_path = Path(args.student_root) / f'seed{seed}' / 'student_encoder_v23.pt'
        if not student_path.is_file():
            raise FileNotFoundError(student_path)
        student, _ = load_student_v23(student_path, 'cpu')
        weights = {}
        for method, mode, algo in METHODS:
            folder = _checkpoint_path(args, method, mode, seed)
            file = folder / ('sac_model.zip' if algo == 'SAC' else 'ppo_model.zip')
            if not file.is_file():
                raise FileNotFoundError('Missing frozen policy ' + str(file))
            weights[method] = (SAC if algo == 'SAC' else PPO).load(str(file), device='cpu')
        xlist = _sample_observations(args.eval_seed, args.samples)
        with torch.inference_mode():
            augmented = [np.concatenate([x, predict_semantics(student, x)]).astype(np.float32)
                         for x in xlist]
            if any(a.shape != (112,) for a in augmented):
                raise ValueError('Student-augmented observation is not 112D')
            # Benchmark only the measured online path. 99D construction and MEC simulation are excluded.
            tests = [
                ('student_encoder_99d_to_13d', 'encoder_only', xlist, lambda x: predict_semantics(student, x)),
                ('raw_ppo_policy_99d', 'policy_only', xlist,
                 lambda x: weights['Raw-PPO'].predict(x, deterministic=True)),
                ('llm_ppo_policy_112d', 'policy_only', augmented,
                 lambda x: weights['LLM-PPO'].predict(x, deterministic=True)),
                ('llm_ppo_student_plus_policy', 'end_to_end_from_99d', xlist,
                 lambda x: weights['LLM-PPO'].predict(
                     np.concatenate([x, predict_semantics(student, x)]).astype(np.float32),
                     deterministic=True)),
                ('sac_policy_99d', 'policy_only', xlist,
                 lambda x: weights['SAC'].predict(x, deterministic=True)),
                ('learned_encoder_ppo_99d', 'policy_with_trainable_features', xlist,
                 lambda x: weights['LearnedEncoder-PPO'].predict(x, deterministic=True)),
            ]
            for name, boundary, inputs, fn in tests:
                summary = _timed(fn, inputs, args.repeat, args.warmup)
                row = {'seed': seed, 'component': name, 'scope': boundary, **summary}
                results.append(row)
                print('MEASURED',seed,name,'median',row['median_ms'],'ms','p95',row['p95_ms'],'ms',flush=True)
    _csv_dump(out / 'online_inference_cpu.csv', results)
    _json_dump(out / 'online_inference_cpu.json', {
        'hardware': {'platform': platform.platform(), 'machine': platform.machine(),
                     'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                     'python': sys.version.split()[0], 'torch': torch.__version__,
                     'sb3': stable_baselines3.__version__, 'torch_threads': args.torch_threads},
        'configuration': {'device':'cpu', 'eval_seed':args.eval_seed, 'sampled_states':args.samples,
                          'warmup_calls_per_component':args.warmup,
                          'timed_calls_per_component':args.repeat,
                          'deterministic_action':True,
                          'measurement_boundary':'Normalized 99D physical feature row -> student encoder (13D) -> PPO action; excludes raw state sampling, simulation, remote API and task service time.',
                          'note':'Five policies loaded from original trained weights, no train()/learn() calls, no cloud LLM calls.'},
        'records':results,
    })


def pricing_cost(per_model, pricefile):
    if not pricefile:
        return None
    pricefile = Path(pricefile)
    if not pricefile.is_file():
        raise FileNotFoundError('Price file missing: '+str(pricefile))
    prices = json.loads(pricefile.read_text(encoding='utf-8'))
    costs = []
    currency = prices.get('currency','CNY')
    for r in per_model:
        item = prices.get('models',{}).get(r['model'])
        if item is None:
            raise ValueError('Missing exact provider model pricing for '+r['model'])
        pin = float(item['input_per_million_tokens'])
        pout = float(item['output_per_million_tokens'])
        if pin < 0 or pout < 0:
            raise ValueError('Price must be non-negative')
        c = (r['input_tokens'] * pin + r['output_tokens'] * pout) / 1e6
        costs.append({'model':r['model'], 'currency':currency, 'cost':round(c,6),
                      'input_per_million_tokens':pin,'output_per_million_tokens':pout})
    if all(c['input_per_million_tokens']==0 and c['output_per_million_tokens']==0 for c in costs):
        raise ValueError('The example zero price rates are NOT verified provider billing rates')
    return {'currency':currency, 'per_model':costs,
            'total_cost':round(sum(c['cost'] for c in costs),6),
            'source':'USER-SUPPLIED billing rates, not inferred from model names',
            'price_file':str(pricefile)}


def report(args):
    root=Path(args.out)
    teacherfile=root/'teacher_audit.json'
    if not teacherfile.is_file():
        raise FileNotFoundError('Run --stage audit first: '+str(teacherfile))
    t=json.loads(teacherfile.read_text(encoding='utf-8'))
    infpath=root/'online_inference_cpu.json'
    inf=json.loads(infpath.read_text(encoding='utf-8')) if infpath.is_file() else None
    training_path=root/'training_time_checkpoint_estimates.json'
    train=json.loads(training_path.read_text(encoding='utf-8')) if training_path.is_file() else None
    costs=pricing_cost(t['per_model'], args.pricing_json)
    if costs:
        _json_dump(root/'teacher_billing_estimate.json',costs)
    lines=[
        '# MEC V2.5.8: 审稿用 LLM 调用、成本与在线计算开销核算',
        '',
        '## 证据边界',
        '',
        '- 离线教师：真实API标签日志中的**有效响应**；调用失败、重试期间无有效标签的额外费用不一定被记录。',
        '- 在线控制：固定学生编码器与PPO权重；**在线无Qwen API请求**。',
        '- 推理基准：从已经归一化的99维物理输入到决策动作；不包括MEC环境状态读取、无线传输或任务执行时延。',
        '- 训练耗时：优先报告真实训练起止日志；本补丁仅提供基于文件修改时间的辅助估计，须标注估计属性。',
        '',
        '## 1. 教师API有效响应审计',
        '',
        '| 模型 | 有效调用 | 输入Token | 输出Token | 平均耗时(s) | P95(s) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for r in t['per_model']:
        lines.append(f"| {r['model']} | {r['valid_calls']:,} | {r['input_tokens']:,} | {r['output_tokens']:,} | {r['latency_mean_s']:.3f} | {r['latency_p95_s']:.3f} |")
    overall=t['overall']
    lines += [
        '',
        f"合计：{overall['valid_calls']:,}条有效API标注，{overall['total_tokens']:,} Token（输入{overall['input_tokens']:,}，输出{overall['output_tokens']:,}），记录累计请求耗时{overall['latency_total_s']:.2f}秒，平均{overall['latency_weighted_mean_s']:.3f}秒/有效响应。",
        '',
    ]
    if costs:
        lines += [f"按用户提供的实际服务商费率核算：**{costs['total_cost']:.4f} {costs['currency']}**（仅针对已记录的有效响应）。",'']
    else:
        lines += ['**实际货币费用尚未核实。**服务商收费、缓存折扣、失败重试计费须依据对应账单或费率表填写`v258_pricing_example.json`，不能由Token数直接推断。','']
    lines += ['## 2. 本机在线计算耗时（CPU）','']
    if inf:
        lines += [f"CPU: {inf['hardware']['processor'] or inf['hardware']['machine']}；PyTorch {inf['hardware']['torch']}；SB3 {inf['hardware']['sb3']}。",'',
                  '| 种子 | 组件 | 平均(ms) | 中位数(ms) | P95(ms) |', '|---|---|---:|---:|---:|']
        for r in inf['records']:
            lines.append(f"| {r['seed']} | {r['component']} | {r['mean_ms']:.4f} | {r['median_ms']:.4f} | {r['p95_ms']:.4f} |")
        lines += ['','注意：`llm_ppo_student_plus_policy`表示**学生编码器+PPO策略**，不含远程教师调用；`raw_ppo_policy_99d`仅包含Raw-PPO策略预测。']
    else:
        lines += ['本机推理测量尚未执行；请先运行 `--stage benchmark`，不能将API平均响应1.63秒当作在线决策时延。']
    lines += ['', '## 3. 512K训练耗时证据','']
    if train:
        lines += ['| 方法 | Seed | 训练耗时估计(分钟) | 状态 |', '|---|---:|---:|---|']
        for r in train['rows']:
            dur=r['checkpoint_mtime_duration_min']
            durtext=f'{dur:.2f}' if dur is not None else '不可核实'
            lines.append(f"| {r['method']} | {r['seed']} | {durtext} | {r['status']} |")
        lines += ['','这些数值来自起始检查点与最终模型的文件修改时间之差，**不是专门的训练计时器**；包含训练期间周期性评估的影响，也可能受复制文件修改时间影响。精确训练时长应优先采用当时保存的起止日志。']
    else:
        lines += ['尚未检查训练检查点时间戳；先运行 `--stage training-time`。']
    lines += ['', '## 4. 对原稿的必要修订','',
              '- 明确Qwen用于离线标注，训练阶段PPO每步调用的是本地学生编码器，**没有512K次远程教师调用**。',
              '- 语义为3个分数、4类负载趋势概率、6类瓶颈概率，共13维；与99维物理状态拼接得到112维PPO输入。',
              '- 原稿如将LLM在线调用写为每时隙远程API调用，必须按真实执行路径修正算法图、公式、摘要和局限。',
              '- 报告在线模型推理时延与无线任务完成时延的边界；如果仿真任务完成时延未加入决策开销，就不得声称已将其计入。',
              '- API耗时来自历史有效响应，可能受网络和供应商负载影响；学生推理耗时取决于CPU和线程设置。',
              '',]
    (root/'V258_开销核算与论文说明.md').write_text('\n'.join(lines),encoding='utf-8')
    _json_dump(root/'V258_evidence_index.json',{
        'teacher_audit':teacherfile.exists(), 'online_benchmark':bool(inf),
        'checkpoint_mtime_audit':bool(train), 'billing_pricing_provided':bool(costs),
        'no_api_requests':True, 'no_policy_training':True,
    })
    archive=root/'MEC_V258_Overhead_Results.zip'
    include_ext={'.csv','.json','.md','.txt'}
    with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(root.rglob('*')):
            if file.is_file() and file!=archive and file.suffix.lower() in include_ext:
                z.write(file,file.relative_to(root).as_posix())
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError('Archive failed integrity validation')
    print('REPORT:',root/'V258_开销核算与论文说明.md')
    print('PACKAGE:',archive.resolve())


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('audit','benchmark','training-time','report'))
    p.add_argument('--out',default='runs/v258_overhead')
    p.add_argument('--teacher-root',default='datasets/peak_teacher_pool_v254')
    p.add_argument('--verified-snapshot',default='v258_evidence/teacher_usage_verified_snapshot.json')
    p.add_argument('--pricing-json',default=None)
    p.add_argument('--ppo-root',default='runs/v254_peak_ppo_512k')
    p.add_argument('--sac-root',default='runs/v255_sac_512k')
    p.add_argument('--learned-root',default='runs/v256_learned112_512k')
    p.add_argument('--student-root',default='runs/v254_students')
    p.add_argument('--train-seeds',nargs='+',type=int,default=[42,43])
    p.add_argument('--eval-seed',type=int,default=1601)
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--repeat',type=int,default=500)
    p.add_argument('--torch-threads',type=int,default=1)
    return p


def main(argv=None):
    args=build_parser().parse_args(argv)
    if args.samples<=0 or args.warmup<0 or args.repeat<=0 or args.torch_threads<=0:
        raise ValueError('Invalid benchmark sizes/threads')
    if args.stage=='audit':teacher_audit(args)
    elif args.stage=='training-time':checkpoint_timing(args)
    elif args.stage=='benchmark':inference(args)
    else:report(args)


if __name__=='__main__':main()
