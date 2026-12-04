"""Offline tests: no Stable-Baselines3, Gymnasium or internet required."""
import json
from pathlib import Path
import pytest
from semantic.overhead_v258 import aggregate_teacher, audit_rows, pricing_cost, _pct


def _label(path, ident, model):
    path.write_text(json.dumps({
        'sample_id':ident, 'source':'api_response', 'teacher_model_requested':model,
        'teacher_model_reported':model, 'usage':{'prompt_tokens':100,'completion_tokens':5,'total_tokens':105},
        'latency_seconds':1.2,
    })+'\n', encoding='utf8')


def test_valid_teacher_accounting(tmp_path):
    for i, m in enumerate(('m1','m2')):
        _label(tmp_path/f'{m}.jsonl', f'sample{i}', m)
    rows = audit_rows([(tmp_path/'m1.jsonl','m1'),(tmp_path/'m2.jsonl','m2')])
    agg = aggregate_teacher(rows)
    assert agg['valid_calls']==2 and agg['total_tokens']==210
    assert agg['input_tokens']==200 and agg['latency_total_s']==2.4


def test_duplicate_id_rejected(tmp_path):
    _label(tmp_path/'a','duplicate','ma')
    _label(tmp_path/'b','duplicate','mb')
    with pytest.raises(ValueError,match='Duplicate'):
        audit_rows([(tmp_path/'a','ma'),(tmp_path/'b','mb')])


def test_reject_non_api_source(tmp_path):
    _label(tmp_path/'a','x','ma')
    data = json.loads((tmp_path/'a').read_text())
    data['source']='deterministic_rules'
    (tmp_path/'a').write_text(json.dumps(data)+'\n')
    with pytest.raises(ValueError,match='Non-API'):
        audit_rows([(tmp_path/'a','ma')])


def test_price_uses_explicit_rates(tmp_path):
    p=tmp_path/'pricing.json'
    p.write_text(json.dumps({'currency':'CNY', 'models':{'m':{
        'input_per_million_tokens':2, 'output_per_million_tokens':8}}}))
    cost=pricing_cost([{'model':'m','input_tokens':2000000,'output_tokens':500000}],p)
    assert cost['total_cost']==8 and cost['currency']=='CNY'


def test_percentile():
    assert _pct([2,4,8],50)==4
    assert _pct([2,4,8],95)>4
