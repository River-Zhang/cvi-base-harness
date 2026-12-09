"""Multimodal requests for the base harness and its two creative-task judges."""
import base64
import functools
import json
import math
import os
import re
import urllib.request

from cvi.execution import ROOT


def image_uri(data):
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def request_text(url, key, body, expected_model=None):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=1800) as response:
        if body.get('stream'):
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                value = line[5:].strip()
                if value == b'[DONE]':
                    break
                event = json.loads(value)
                if event.get('type') in ('error', 'response.failed', 'response.incomplete'):
                    raise RuntimeError('Responses endpoint returned ' + event['type'])
                if event.get('type') == 'response.completed':
                    completed = event['response']
                    if expected_model and completed.get('model') != expected_model:
                        raise ValueError('Judge endpoint returned a different model')
                    return response_text(completed)
            raise RuntimeError('Responses stream ended before completion')
        result = json.load(response)
    choice = result['choices'][0]
    if choice.get('finish_reason') not in (None, 'stop'):
        raise ValueError(f"Incomplete completion ({choice['finish_reason']})")
    return choice['message']['content']


def response_text(response):
    return '\n'.join(p['text'] for item in response['output'] if item['type'] == 'message'
                     for p in item.get('content', []) if p['type'] == 'output_text')


def generate(request, api, endpoint):
    if api == 'chat':
        content = [{'type': 'text', 'text': request['prompt']}]
        for i, data in enumerate(request['images']):
            content.extend([{'type': 'text', 'text': f'IMAGE {i}'},
                            {'type': 'image_url', 'image_url': {'url': image_uri(data)}}])
        body = dict(model=request['model'], messages=[
            {'role': 'system', 'content': request['instructions']}, {'role': 'user', 'content': content}],
            max_tokens=request['max_output_tokens'], stream=False)
        if request['reasoning_effort'] != 'omit':
            body['reasoning_effort'] = request['reasoning_effort']
    else:
        content = [{'type': 'input_text', 'text': request['prompt']}]
        for i, data in enumerate(request['images']):
            content.extend([{'type': 'input_text', 'text': f'IMAGE {i}'},
                            {'type': 'input_image', 'image_url': image_uri(data), 'detail': 'high'}])
        body = dict(model=request['model'], instructions=request['instructions'], stream=True,
                    max_output_tokens=request['max_output_tokens'], input=[{'role':'user','content':content}])
        if request['reasoning_effort'] != 'omit':
            body['reasoning'] = {'effort': request['reasoning_effort']}
    return request_text(endpoint, os.environ.get('CVI_API_KEY'), body)


@functools.lru_cache(maxsize=1)
def vqa_model():
    import t2v_metrics
    from t2v_metrics.constants import HF_CACHE_DIR
    return t2v_metrics.get_score_model(model='clip-flant5-xxl', device=os.getenv('CVI_VQA_DEVICE', 'cuda'),
                                       cache_dir=os.getenv('CVI_VQA_CACHE', HF_CACHE_DIR))


def creative_score(case, case_dir, output):
    if case['task'] == 'generation':
        pair = dict(images=[str(output/'prediction.png')], texts=[case['instruction']])
        value = float(vqa_model().batch_forward([pair], batch_size=1).detach().cpu().item())
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid VQAScore')
        return {'VQAScore': value}
    prompt = (ROOT/'docs/editing-judge.txt').read_text().replace('<edit_prompt>', case['instruction'])
    content = [{'type': 'input_text', 'text': prompt}]
    for path in (case_dir/'input.png', output/'prediction.png'):
        content.append({'type': 'input_image', 'detail': 'high', 'image_url': image_uri(path.read_bytes())})
    reply_path = output/'judge-response.txt'
    if not reply_path.exists():
        reply = request_text(os.environ['CVI_JUDGE_URL'], os.environ.get('CVI_JUDGE_KEY'),
            dict(model='gpt-6.1-terra', stream=True, max_output_tokens=8192, reasoning={'effort':'high'},
                 store=False, input=[{'role':'user', 'content':content}]), expected_model='gpt-6.1-terra')
        atomic_text(reply_path, reply)
    pattern = r'(?:\*\*)?Score(?:\*\*)?\s*:\s*(?:\*\*)?([1-5])(?:\s*/\s*5)?\s*\.?(?:\*\*)?'
    matches = [re.fullmatch(pattern, line.strip(), re.I) for line in reply_path.read_text().splitlines()]
    values = [int(match[1]) for match in matches if match]
    if len(values) != 1:
        raise ValueError('Expected a single UGE score line from the judge')
    return {'UGE': values[0]}


def atomic_text(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(value)
    temp.replace(path)
