"""OpenAI-compatible chat-completions transport with *no network on import*.

Actual providers and model IDs are selected by the author at execution time.
No academic claim is made until real API outputs and usage records exist.
"""
import json
import os
import time
import urllib.error
import urllib.request
from semantic.prompting import validate_label

DEFAULT_API_URL = 'https://api.openai.com/v1/chat/completions'

class LLMResponseError(ValueError):
    """Provider returned a response, but not a usable semantic label.

    metadata is deliberately restricted to diagnostics; never includes API keys,
    raw prompts, model reasoning, or full response text.
    """
    def __init__(self, detail, metadata):
        self.metadata = metadata
        super().__init__(f'{detail}; '+', '.join(f'{k}={v}' for k,v in metadata.items()))


def response_diagnostics(response, choice):
    usage=response.get('usage') or {}
    details=usage.get('completion_tokens_details') or {}
    msg=choice.get('message') or {}
    content=msg.get('content')
    return {
        'model':response.get('model'),
        'finish_reason':choice.get('finish_reason'),
        'content_chars':len(content) if isinstance(content,str) else None,
        'prompt_tokens':usage.get('prompt_tokens'),
        'completion_tokens':usage.get('completion_tokens'),
        'reasoning_tokens':details.get('reasoning_tokens'),
    }


def parse_json_label(content):
    if isinstance(content, list):
        content = ''.join(part.get('text','') for part in content if isinstance(part,dict))
    if not isinstance(content, str):
        raise ValueError('LLM returned non-text content')
    cleaned = content.strip()
    if cleaned.startswith('```'):
        lines=cleaned.splitlines()
        if len(lines)>=3 and lines[-1].strip()=='```':
            cleaned='\n'.join(lines[1:-1]).strip()
    label=json.loads(cleaned)
    return validate_label(label)


class TeacherAPI:
    def __init__(self, model, api_key, api_url=DEFAULT_API_URL,
                 temperature=None, max_tokens=300, max_tokens_field='max_tokens',
                 json_mode=True, timeout=90, retry=2, transport=None,
                 enable_thinking=None):
        if not model or not api_key:
            raise ValueError('model and API key must be nonempty')
        if not api_url.startswith('https://'):
            raise ValueError('API endpoint must be HTTPS')
        if max_tokens_field not in ('max_tokens','max_completion_tokens'):
            raise ValueError('unsupported max-token field')
        self.model=model
        self.api_url=api_url
        self.api_key=api_key
        self.temperature=temperature
        self.max_tokens=max_tokens
        self.max_tokens_field=max_tokens_field
        self.json_mode=json_mode
        self.timeout=timeout
        self.retry=retry
        self.transport=transport or self._request
        self.enable_thinking=enable_thinking

    def _request(self, payload):
        raw=json.dumps(payload,ensure_ascii=False).encode('utf8')
        req=urllib.request.Request(
            self.api_url,raw,
            {'Content-Type':'application/json','Authorization':'Bearer '+self.api_key},
            method='POST',
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def annotate(self, query):
        payload={
            'model':self.model,
            'messages':[{'role':'system','content':query['system_prompt']},
                        {'role':'user','content':query['user_prompt']}],
            self.max_tokens_field:int(self.max_tokens),
        }
        if self.temperature is not None:
            payload['temperature']=float(self.temperature)
        if self.json_mode:
            payload['response_format']={'type':'json_object'}
        # Alibaba Cloud OpenAI-compatible HTTP API accepts this at top level.
        # None keeps the model/provider default unchanged.
        if self.enable_thinking is not None:
            payload['enable_thinking']=bool(self.enable_thinking)
        last_error=None
        start=time.perf_counter()
        for attempt in range(self.retry+1):
            try:
                response=self.transport(payload)
                if not response.get('choices'):
                    raise ValueError('API response missing choices')
                choice=response['choices'][0]
                msg=choice.get('message') or {}
                content=msg.get('content')
                diagnostics=response_diagnostics(response,choice)
                if content is None or (isinstance(content,str) and not content.strip()):
                    raise LLMResponseError('LLM produced empty final content (possibly reasoning-only or output truncated)',diagnostics)
                try:
                    label=parse_json_label(content)
                except (json.JSONDecodeError, ValueError, TypeError) as e:
                    raise LLMResponseError(f'LLM final content is not a valid semantic JSON label ({type(e).__name__})',diagnostics) from None
                usage=response.get('usage') or {}
                return {
                    'label':label,
                    'response_text':content,
                    'response_model':response.get('model'),
                    'usage':{
                        'prompt_tokens':usage.get('prompt_tokens'),
                        'completion_tokens':usage.get('completion_tokens'),
                        'total_tokens':usage.get('total_tokens'),
                    },
                    'latency_seconds':time.perf_counter()-start,
                }
            except urllib.error.HTTPError as e:
                # Avoid printing auth headers, full request, or sensitive payload.
                last_error=RuntimeError(f'HTTP {e.code} from LLM endpoint')
                if e.code not in (429,500,502,503,504) or attempt>=self.retry:
                    raise last_error from None
            except (TimeoutError,urllib.error.URLError) as e:
                last_error=RuntimeError(f'transient API transport error: {type(e).__name__}')
                if attempt>=self.retry:
                    raise last_error from None
            if attempt < self.retry:
                time.sleep(min(2**attempt,4))
        raise last_error
