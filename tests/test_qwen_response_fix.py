"""Offline tests for Qwen JSON response diagnostics and non-thinking mode.
No API calls or synthetic scientific results are generated.
"""
import json
from pathlib import Path
import pytest
from semantic.teacher_api_v22 import TeacherAPI,LLMResponseError
from semantic.label_offline_v22 import label_batch
from semantic.teacher_prompt_v22 import make_teacher_query_v22

LABEL={
    'congestion_score':0.3,
    'communication_pressure':0.2,
    'computation_pressure':0.4,
    'load_trend':'stable',
    'bottleneck_type':'mixed'
}

QUERY={
    'sample_id':'patch-test-1',
    'prompt_version':'mec-semantic-teacher-v2.2-1',
    'system_prompt':'Output JSON',
    'user_prompt':'{}',
}


def test_disable_thinking_and_valid_label():
    sent=[]
    def fake_transport(payload):
        sent.append(payload)
        return {'model':'qwen3.8-max',
                'choices':[{'finish_reason':'stop','message':{'content':json.dumps(LABEL)}}],
                'usage':{'prompt_tokens':100,'completion_tokens':40,'total_tokens':140}}
    client=TeacherAPI('qwen3.8-max','mock-only',transport=fake_transport,enable_thinking=False)
    result=client.annotate(QUERY)
    assert result['label']==LABEL
    assert sent[0]['enable_thinking'] is False
    assert sent[0]['response_format']=={'type':'json_object'}


def test_default_does_not_set_thinking_mode():
    sent=[]
    def fake_transport(payload):
        sent.append(payload)
        return {'model':'qwen3.8-max',
                'choices':[{'finish_reason':'stop','message':{'content':json.dumps(LABEL)}}]}
    TeacherAPI('qwen3.8-max','mock-only',transport=fake_transport).annotate(QUERY)
    assert 'enable_thinking' not in sent[0]


def test_empty_content_surfaced_with_usage_metadata():
    def fake_transport(payload):
        return {'model':'qwen3.8-max','choices':[{'finish_reason':'length','message':{'content':''}}],
                'usage':{'prompt_tokens':1111,'completion_tokens':4096,
                        'completion_tokens_details':{'reasoning_tokens':4096}}}
    client=TeacherAPI('qwen3.8-max','mock-only',transport=fake_transport,retry=0)
    with pytest.raises(LLMResponseError) as caught:
        client.annotate(QUERY)
    assert caught.value.metadata['finish_reason']=='length'
    assert caught.value.metadata['reasoning_tokens']==4096
    assert caught.value.metadata['content_chars']==0


def test_bad_json_writes_separate_metadata_log_without_label(tmp_path):
    def fake_transport(payload):
        return {'model':'qwen3.8-max','choices':[{'finish_reason':'length','message':{'content':'not json'}}],
                'usage':{'prompt_tokens':101,'completion_tokens':20}}
    client=TeacherAPI('qwen3.8-max','mock-only',transport=fake_transport,retry=0)
    dest=tmp_path/'teacher_labels.jsonl'
    with pytest.raises(RuntimeError,match='unusable response'):
        label_batch([QUERY],'qwen3.8-max',dest,api=client,max_calls=1)
    assert dest.exists()
    assert dest.read_text(encoding='utf8')==''
    failures=Path(str(dest)+'.failures.jsonl')
    assert failures.exists()
    rows=[json.loads(line) for line in failures.read_text(encoding='utf8').splitlines()]
    assert rows[0]['response_metadata']['completion_tokens']==20
    assert rows[0]['response_metadata']['content_chars']==8
    assert 'mock-only' not in failures.read_text(encoding='utf8')
