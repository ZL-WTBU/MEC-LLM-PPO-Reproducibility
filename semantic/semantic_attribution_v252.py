"""V2.5.2: frozen-PPO semantic dependence and preregistered fixed MEC baselines.

This is an exploratory *diagnostic*, not a demonstration of new LLM
information. The student 13D features are deterministic functions of 99D
physical observations. No network calls, additional labels, PPO training,
or changes to simulation/reward settings occur in this module.

Stages: bank -> frozen -> fixed -> analyze.
Dependencies for `frozen`/`bank`: existing MEC project, SB3, Gymnasium, torch.
`fixed` requires the existing V2.4 simulator probe. `analyze` needs numpy.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ('student_v23',)
INTERVENTIONS = ('original', 'zero', 'mean', 'donor')
OUTCOME_DIRECTIONS = {
    'total_reward': 1,
    'mean_completed_delay_s': -1,
    'mean_queue_gcycles_per_user': -1,
    'mean_slot_energy_joules_per_user': -1,
    'completed_task_count': 1,
    'unfinished_task_count_at_end': -1,
}
DEFAULT_FIXED = ('all_local', 'half_offload', 'all_edge',
                 'low_bandwidth', 'low_edge_cpu', 'deterministic_random')


def unique_ints(values, name):
    values = tuple(int(i) for i in values)
    if len(values) != len(set(values)):
        raise ValueError('duplicate ' + name)
    return values


def check_seed_sets(calibration, evaluation, training):
    a, b, c = set(calibration), set(evaluation), set(training)
    if a & b or a & c or b & c:
        raise ValueError('calibration, evaluation, and training seeds must be disjoint')


def validate_bank(data):
    a = np.asarray(data, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 13 or a.shape[0] < 2:
        raise ValueError('calibration bank must have shape (N,13), N>=2')
    if not np.isfinite(a).all() or np.min(a) < -1e-6 or np.max(a) > 1.000001:
        raise ValueError('semantic bank must have finite [0,1] entries')
    return a


def bank_digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


def file_digest(path):
    """Stream SHA256: an audit trail for the frozen student checkpoint."""
    hash_object = hashlib.sha256()
    with Path(path).open('rb') as source:
        while True:
            chunk = source.read(1024*1024)
            if not chunk:
                break
            hash_object.update(chunk)
    return hash_object.hexdigest()


def bank_path(args):
    return Path(args.out) / 'semantic_calibration_bank.npz'


def load_bank(args):
    path = bank_path(args)
    if not path.exists():
        raise FileNotFoundError(str(path) + ' (run --stage bank first)')
    with np.load(path, allow_pickle=False) as content:
        bank = validate_bank(content['semantics'])
    metadata_path = path.with_suffix('.json')
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding='utf8'))
    if metadata['sha256'] != bank_digest(bank):
        raise RuntimeError('calibration bank checksum mismatch')
    if set(metadata['calibration_seeds']) != set(args.calibration_seeds):
        raise ValueError('calibration seed list does not match saved bank metadata')
    if args.student_v23 and metadata['student_checkpoint_sha256'] != file_digest(args.student_v23):
        raise ValueError('semantic checkpoint is not the one used to build calibration bank')
    return bank, metadata


def perturb_observation(obs, name, bank=None, *, eval_seed=0, step=0):
    """Only replace the last 13 features; never change 99 physical values.

    Donors are drawn from independent calibration episodes. A stable
    per-(evaluation seed, time) selection makes the counterfactual input
    schedule comparable across training seeds and PPO variants.
    """
    state = np.asarray(obs, dtype=np.float32)
    if state.shape != (112,) or not np.isfinite(state).all():
        raise ValueError('expected finite 112D student observation')
    if name not in INTERVENTIONS:
        raise ValueError('unknown intervention: ' + name)
    out = state.copy()
    if name == 'original':
        return out
    if name == 'zero':
        out[99:] = 0.
    else:
        if bank is None:
            raise ValueError(name + ' requires calibration bank')
        b = validate_bank(bank)
        if name == 'mean':
            out[99:] = b.mean(axis=0)
        else:
            rng = np.random.default_rng(np.random.SeedSequence([
                int(eval_seed), int(step), 252]))
            out[99:] = b[int(rng.integers(len(b)))]
    if not np.array_equal(out[:99], state[:99]):
        raise AssertionError('numeric state was unexpectedly modified')
    return out


class InputInterventionPolicy:
    """Predict-only view over a frozen PPO; does not retrain or mutate model."""
    def __init__(self, model, name, bank, eval_seed):
        self.model, self.name, self.bank = model, name, bank
        self.eval_seed = int(eval_seed)
        self.step = 0

    def predict(self, observation, deterministic=True):
        changed = perturb_observation(observation, self.name, self.bank,
                                      eval_seed=self.eval_seed, step=self.step)
        self.step += 1
        return self.model.predict(changed, deterministic=True)


class SameStateObserver:
    """Drive the original trajectory, query all interventions at each state."""
    def __init__(self, model, bank, eval_seed, interventions=INTERVENTIONS[1:]):
        self.model, self.bank, self.eval_seed = model, bank, int(eval_seed)
        self.interventions = tuple(interventions)
        self.step = 0
        self.diff_sum = defaultdict(float)
        self.diff_offload_sum = defaultdict(float)
        self.diff_bandwidth_sum = defaultdict(float)
        self.diff_cpu_sum = defaultdict(float)

    def predict(self, observation, deterministic=True):
        reference, _ = self.model.predict(observation, deterministic=True)
        reference = np.asarray(reference, dtype=np.float32).reshape(-1)
        if reference.size < 3 or not np.isfinite(reference).all():
            raise RuntimeError('invalid frozen PPO action')
        n = reference.size - 2
        for name in self.interventions:
            altered = perturb_observation(observation, name, self.bank,
                                          eval_seed=self.eval_seed, step=self.step)
            action, _ = self.model.predict(altered, deterministic=True)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            if action.shape != reference.shape or not np.isfinite(action).all():
                raise RuntimeError('invalid counterfactual PPO action')
            d = np.abs(action-reference)
            self.diff_sum[name] += float(d.mean())
            self.diff_offload_sum[name] += float(d[:n].mean())
            self.diff_bandwidth_sum[name] += float(d[n])
            self.diff_cpu_sum[name] += float(d[n+1])
        self.step += 1
        return reference, None

    def report(self):
        if self.step == 0:
            raise ValueError('empty state-matched probe')
        return {name: {
            'steps': self.step,
            'mean_abs_action_diff_same_state': self.diff_sum[name]/self.step,
            'mean_abs_offload_diff_same_state': self.diff_offload_sum[name]/self.step,
            'mean_abs_bandwidth_diff_same_state': self.diff_bandwidth_sum[name]/self.step,
            'mean_abs_cpu_diff_same_state': self.diff_cpu_sum[name]/self.step,
        } for name in self.interventions}


def _safe_metrics(row):
    # V2.4 diagnostics include a full action trace; omit that from disk.
    from semantic.ppo_diagnostics_v24 import _safe_json
    return _safe_json(row)


def calibration_bank(args):
    from semantic.ppo_diagnostics_v24 import _env_for
    from semantic.action_probe_v24 import action_for
    check_seed_sets(args.calibration_seeds, args.eval_seeds, args.train_seeds)
    if not args.student_v23:
        raise ValueError('--student-v23 required')
    if bank_path(args).exists() and not args.overwrite:
        raise FileExistsError(str(bank_path(args)) + ' already exists')
    rows=[]
    for seed in args.calibration_seeds:
        for policy in args.bank_policies:
            env = _env_for('student_v23', args)
            try:
                state, _ = env.reset(seed=seed)
                for step in range(args.bank_steps):
                    state = np.asarray(state, dtype=np.float32)
                    if state.shape != (112,):
                        raise RuntimeError('wrong state dimension during calibration')
                    rows.append(state[99:].copy())
                    a = action_for(policy, step, env.base.num_users, seed)
                    state, _, done, truncated, _ = env.step(a)
                    if done or truncated:
                        break
            finally:
                env.close()
    bank = validate_bank(np.stack(rows, axis=0))
    folder = Path(args.out); folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bank_path(args), semantics=bank)
    meta = {'mode': 'student_v23', 'rows': len(bank),
            'calibration_seeds': list(args.calibration_seeds),
            'bank_policies': list(args.bank_policies), 'bank_steps': args.bank_steps,
            'sha256': bank_digest(bank),
            'student_checkpoint_sha256': file_digest(args.student_v23),
            'feature_means': bank.mean(axis=0).astype(float).tolist(),
            'feature_std': bank.std(axis=0).astype(float).tolist(),
            'note': 'Donor states generated independently under predetermined fixed actions. No LLM API usage. Not a natural on-policy semantic distribution.'}
    bank_path(args).with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('BANK',len(bank),'rows',bank_path(args),flush=True)
    return meta


def frozen_probe(args):
    from stable_baselines3 import PPO
    from semantic.ppo_diagnostics_v24 import evaluate_one
    bank, metadata = load_bank(args)
    if not args.student_v23:
        raise ValueError('--student-v23 required')
    interventions = tuple(i for i in args.interventions if i != 'original')
    records = []; action_records = []
    dest = Path(args.out) / 'frozen_semantic_eval.json'
    if dest.exists() and not args.overwrite and not args.resume:
        raise FileExistsError(str(dest) + ' exists; use --resume or a fresh --out')
    done=set()
    if args.resume and dest.exists():
        partial = json.loads(dest.read_text(encoding='utf8'))
        if (partial.get('bank_sha256') != metadata['sha256'] or
                partial.get('model_root') != str(args.model_root) or
                partial.get('interventions') != ['original',*interventions] or
                partial.get('eval_seeds') != list(args.eval_seeds)):
            raise ValueError('cannot resume with a changed bank, model-root, conditions, or evaluation seeds')
        records = partial['records']
        action_records = partial['same_state_action_differences']
        groups = defaultdict(set)
        for row in records:
            groups[(row['variant'],row['train_seed'],row['eval_seed'])].add(row['condition'])
        for key, conditions in groups.items():
            if conditions != {'original',*interventions}:
                raise ValueError('saved interrupted group has missing intervention rows; use a fresh output')
            done.add(key)
        print('RESUME',len(done),'completed policy/evaluation groups',flush=True)

    def save_snapshot(complete):
        output = {'experiment':'frozen-policy semantic-input dependence',
              'model_root':str(args.model_root),'bank_sha256':metadata['sha256'],
              'interventions':['original',*interventions],
              'eval_seeds':list(args.eval_seeds), 'complete':bool(complete),
              'records':records,'same_state_action_differences':action_records,
              'caveats':['PPO weights never change between interventions.',
                         'Out-of-distribution inputs (especially zeros/means/donors) confound strong causal or information-gain interpretations.',
                         'The student semantic vector is deterministic from 99D original observations.',
                         'These are development-period diagnostic seeds, not a final held-out test.']}
        tmp = dest.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf8')
        tmp.replace(dest)
        return output

    for variant in args.variants:
        for seed in args.train_seeds:
            model_path = Path(args.model_root)/variant/'student_v23'/('seed'+str(seed))/'ppo_model.zip'
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
            model = PPO.load(str(model_path), device=args.device)
            for eval_seed in args.eval_seeds:
                if (variant,seed,eval_seed) in done:
                    continue
                observer = SameStateObserver(model, bank, eval_seed, interventions)
                original = evaluate_one(observer, 'student_v23', seed, eval_seed, args)
                if observer.step != original['steps']:
                    raise AssertionError('mismatched state-matched timestep count')
                records.append({'variant': variant, 'condition': 'original', **_safe_metrics(original)})
                for intervention, diagnostic in observer.report().items():
                    action_records.append({'variant': variant, 'train_seed': seed,
                                           'eval_seed': eval_seed,
                                           'condition': intervention, **diagnostic})
                for intervention in interventions:
                    proxy = InputInterventionPolicy(model, intervention, bank, eval_seed)
                    row = evaluate_one(proxy, 'student_v23', seed, eval_seed, args)
                    records.append({'variant': variant, 'condition': intervention, **_safe_metrics(row)})
                    if row['total_task_arrivals'] != original['total_task_arrivals']:
                        raise RuntimeError('exogenous arrivals differ between interventions')
                print('FROZEN',variant,seed,eval_seed,
                      'original_reward',round(original['total_reward'],3),flush=True)
                save_snapshot(False)
    output = save_snapshot(True)
    print('SAVED',dest,flush=True)
    return output


def fixed_baselines(args):
    from semantic.action_probe_v24 import run_probe
    if args.steps <= 0:
        raise ValueError('steps must be positive')
    dest = Path(args.out)/'fixed_baselines.json'
    if dest.exists() and not args.overwrite:
        raise FileExistsError(str(dest) + ' already exists')
    results = run_probe(seeds=args.eval_seeds, steps=args.steps,
                        policies=tuple(args.fixed_policies))
    results['predeclared_reference_policies'] = ['all_local','half_offload']
    results['note'] = ('Reference policies chosen before evaluation. Best policy selected '
                       'on these same seeds must NOT be described as independent validation.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
    print('SAVED',dest,flush=True)
    return results


def summarise_frozen(report):
    if not report.get('complete',True):
        raise ValueError('frozen experiment is incomplete; resume before analysis')
    records=report['records']; keyed={}; groups=defaultdict(list)
    for r in records:
        k=(r['variant'],r['condition'],int(r['train_seed']),int(r['eval_seed']))
        if k in keyed:raise ValueError('duplicate frozen tuple '+str(k))
        keyed[k]=r;groups[k[:2]].append(r)
    output={'group_means':{},'paired_original_advantages':{},'same_state_action_means':{}}
    for k, rows in sorted(groups.items()):
        output['group_means']['/'.join(k)]={key:float(np.mean([r[key] for r in rows if r[key] is not None]))
            for key in OUTCOME_DIRECTIONS if any(r[key] is not None for r in rows)}
    for variant in sorted({k[0] for k in keyed}):
        refs={(s,e):r for (v,c,s,e),r in keyed.items() if v==variant and c=='original'}
        for condition in sorted({k[1] for k in keyed if k[0]==variant and k[1]!='original'}):
            sub={(s,e):r for (v,c,s,e),r in keyed.items() if v==variant and c==condition}
            if set(refs)!=set(sub):
                raise ValueError('frozen perturbation is not fully paired '+str((variant,condition)))
            differences={}; by_seed={}
            for metric,sign in OUTCOME_DIRECTIONS.items():
                pairs=[]; seeds=defaultdict(list)
                for key in sorted(refs):
                    a=refs[key].get(metric); b=sub[key].get(metric)
                    if a is None or b is None:continue
                    diff=sign*(a-b)
                    pairs.append(diff);seeds[key[0]].append(diff)
                if pairs:
                    differences[metric]={'original_better_mean':float(np.mean(pairs)),
                        'original_win_fraction':float(np.mean(np.array(pairs)>0)),
                        'paired_episodes':len(pairs),
                        'train_seed_means':{str(s):float(np.mean(vals)) for s,vals in sorted(seeds.items())}}
            output['paired_original_advantages'][variant+'/'+condition]=differences
    actions=defaultdict(list)
    for r in report['same_state_action_differences']:
        actions[r['variant']+'/'+r['condition']].append(r)
    for key,rows in actions.items():
        output['same_state_action_means'][key]={metric:float(np.mean([r[metric] for r in rows])) for metric in (
            'mean_abs_action_diff_same_state', 'mean_abs_offload_diff_same_state',
            'mean_abs_bandwidth_diff_same_state', 'mean_abs_cpu_diff_same_state')}
    return output


def compare_fixed(fixed, ppo_json, variants=('baseline','rewardnorm'),
                  modes=('rule112','student_v23'), references=('all_local','half_offload')):
    """Compare predeclared fixed controls against each trained PPO seed.

    The fixed policy has no independent 'training seed', so comparisons use
    3 train-seed clusters, each paired with the same physical eval seed.
    """
    fmaps={(r['policy'],int(r['seed'])):r for r in fixed['records']}
    pairs=defaultdict(list)
    eval_seeds=set(int(r['seed']) for r in fixed['records'])
    for r in ppo_json['records']:
        if r['variant'] not in variants or r['mode'] not in modes:continue
        seed=int(r['eval_seed'])
        if seed not in eval_seeds:raise ValueError('PPO eval seeds differ from fixed eval seeds')
        for policy in references:
            k=(policy,seed)
            if k not in fmaps:raise ValueError('missing fixed pair '+str(k))
            pairs[(r['variant'],r['mode'],policy)].append((r,fmaps[k]))
    out={}
    for group,rows in sorted(pairs.items()):
        key='/'.join(group)
        out[key]={'pairs':len(rows),'metrics':{}}
        for metric,sign in OUTCOME_DIRECTIONS.items():
            differences=[];by_seed=defaultdict(list)
            for r, f in rows:
                pval=r.get(metric);fval=f.get(metric)
                if pval is None or fval is None:continue
                difference=sign*(pval-fval)
                differences.append(difference)
                by_seed[int(r['train_seed'])].append(difference)
            if differences:
                out[key]['metrics'][metric]={
                    'ppo_better_mean':float(np.mean(differences)),
                    'ppo_win_fraction':float(np.mean(np.array(differences)>0)),
                    'train_seed_means':{str(s):float(np.mean(v)) for s,v in sorted(by_seed.items())}}
    return out


def compare_original_replay(frozen, ppo):
    """Verify original closed-loop replay reproduces prior 20K paired results."""
    index = {(r['variant'],r['mode'],int(r['train_seed']),int(r['eval_seed'])):r
             for r in ppo['records']}
    per_reward=[]; count_disagreements=[]; missing=[]
    for r in frozen['records']:
        if r['condition'] != 'original':continue
        key=(r['variant'], 'student_v23', int(r['train_seed']),int(r['eval_seed']))
        other=index.get(key)
        if other is None:
            missing.append(str(key));continue
        per_reward.append(abs(float(r['total_reward'])-float(other['total_reward'])))
        if int(r['completed_task_count'])!=int(other['completed_task_count']):
            count_disagreements.append(str(key))
    return {'pairs_checked':len(per_reward),'missing_pairs':missing,
            'max_absolute_reward_replay_error':float(max(per_reward,default=0.)),
            'different_completed_task_count_pairs':count_disagreements,
            'note':'If large differences occur, check weights, student checkpoint and code before interpreting interventions.'}


def analyze(args):
    out=Path(args.out)
    f=json.loads((out/'frozen_semantic_eval.json').read_text(encoding='utf8'))
    fixed=json.loads((out/'fixed_baselines.json').read_text(encoding='utf8'))
    result={'frozen_semantic':summarise_frozen(f),
            'fixed_policy_means':fixed['policy_means'],
            'warnings':['Positive original-vs-perturbation differences show model dependence, not added information.',
                        'Train-seed N=3, no significance claims.',
                        'Predeclared fixed controls all_local/half_offload are comparators, not optimized on evaluation seeds.',
                        'Actual completed delay and completed count must be reported together.',
                        'More energy can accompany better time/throughput outcomes.']}
    ppo_path=Path(args.model_root)/'ablation_paired_eval.json'
    if ppo_path.exists():
        ppo=json.loads(ppo_path.read_text(encoding='utf8'))
        result['frozen_reproduction_check'] = compare_original_replay(f, ppo)
        result['fixed_vs_existing_ppo'] = compare_fixed(fixed, ppo,
                             variants=args.variants, references=('all_local','half_offload'))
    else:
        result['warnings'].append('ablation_paired_eval.json was not found at model root; fixed-vs-PPO comparison omitted.')
    path=out/'attribution_summary.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding='utf8')
    print('SAVED',path,flush=True)
    return result


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['bank','frozen','fixed','analyze'])
    p.add_argument('--model-root',default='runs/ppo_v251_pilot20k_postupdate')
    p.add_argument('--out',default='runs/v252_semantic_attribution')
    p.add_argument('--student-v23',default=None)
    # Compatibility with V2.4 _env_for(), which accesses both student paths.
    p.add_argument('--student-v22',default=None)
    p.add_argument('--variants',nargs='+',default=['baseline','rewardnorm'],choices=['baseline','rewardnorm'])
    p.add_argument('--train-seeds',type=int,nargs='+',default=[41,42,43])
    p.add_argument('--calibration-seeds',type=int,nargs='+',default=[701,702,703,704,705])
    p.add_argument('--eval-seeds',type=int,nargs='+',default=[921,922,923,924,925])
    p.add_argument('--bank-policies',nargs='+',default=['all_local','half_offload','all_edge'],
                   choices=DEFAULT_FIXED)
    p.add_argument('--bank-steps',type=int,default=150)
    p.add_argument('--interventions',nargs='+',default=['zero','mean','donor'],
                   choices=INTERVENTIONS[1:])
    p.add_argument('--fixed-policies',nargs='+',default=list(DEFAULT_FIXED),choices=DEFAULT_FIXED)
    p.add_argument('--max-eval-steps',type=int,default=2000)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--device',default='cpu')
    p.add_argument('--overwrite',action='store_true')
    p.add_argument('--resume',action='store_true',help='Resume complete frozen per-seed groups in existing output')
    a=p.parse_args(argv)
    for name in ('train_seeds','calibration_seeds','eval_seeds'):
        try:unique_ints(getattr(a,name),name)
        except ValueError as exc:p.error(str(exc))
    for name in ('variants','interventions','bank_policies','fixed_policies'):
        arr=getattr(a,name)
        if len(arr)!=len(set(arr)):p.error('duplicate '+name)
    try:check_seed_sets(a.calibration_seeds,a.eval_seeds,a.train_seeds)
    except ValueError as exc:p.error(str(exc))
    if a.bank_steps<1 or a.max_eval_steps<1 or a.steps<1:p.error('steps must be positive')
    if a.stage in ('bank','frozen') and not a.student_v23:p.error('--student-v23 required')
    return a


def main(argv=None):
    a=parse_args(argv)
    if a.stage=='bank':calibration_bank(a)
    elif a.stage=='frozen':frozen_probe(a)
    elif a.stage=='fixed':fixed_baselines(a)
    else:analyze(a)


if __name__=='__main__':
    main()
