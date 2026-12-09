"""Small handoff runner. Each `call` sends ONE paid request; no automatic retry."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def task_prompt(s):
    if s['task'] == 'segmentation':
        return ('Segment ALL visible instances of this category: ' + json.dumps(s['query']) +
                '. Draw their union as a binary mask: foreground=(255,255,255), '
                'background=(0,0,0), opacity=1. Do not output instance IDs, boxes, labels or outlines. '
                'The evaluator thresholds mean RGB at >=127.5. Input: IMAGE 0.')
    return '''Predict dense optical flow from IMAGE 0 (first frame) to IMAGE 1 (next frame).
Both images have the same W,H. input_rgb0 and input_rgb1 contain their pixels;
input_rgb and rgb refer to IMAGE 0. u is rightward displacement, v downward,
in pixels of THIS input grid. Draw all flow values through canvas methods using
the provided flow_color(u,v), which packs each component at 0.25-pixel precision
in [-512,511.75] into RGB. Always use opacity=1; no blending or decorative colors.
The canvas starts BLACK, which decodes to (-512,-512), NOT zero flow. Initialize
the entire image with flow_color(0,0), then draw the predicted motion regions.
Only the saved RGB brush rendering is decoded and scored. Do not submit arrays
or use a conventional optical-flow color wheel. flow_color uses q=clip(round(4*f),
-2048,2047)+2048; RGB=(qu>>4, ((qu&15)<<4)|(qv>>8), qv&255).
Return one complete Python program, with at most 100000 total brush strokes.'''


def body(config, sample, images):
    if config['max_output_tokens'] != 128000 or config['reasoning_effort'] != 'high':
        raise ValueError('This protocol requires high / 128000')
    instructions = (HERE/'COMMON_PROMPT.txt').read_text()
    prompt = task_prompt(sample)
    mode = config['api_style']
    encoded = [base64.b64encode(p.read_bytes()).decode() for p in images]
    if mode == 'responses':
        content = [{'type': 'input_text', 'text': prompt}]
        for i, b in enumerate(encoded):
            content += [{'type': 'input_text', 'text': f'IMAGE {i}'},
                        {'type': 'input_image', 'image_url': 'data:image/png;base64,'+b, 'detail': 'high'}]
        return dict(model=config['model'], instructions=instructions,
                    input=[{'role': 'user', 'content': content}], stream=True,
                    max_output_tokens=128000, reasoning={'effort': 'high'})
    if mode == 'chat':
        placement = config.get('instruction_placement', 'system')
        if placement not in ('system', 'user_prefix'):
            raise ValueError('instruction_placement must be system or user_prefix')
        content = [{'type': 'text', 'text': (instructions+'\n\n' if placement == 'user_prefix' else '')+prompt}]
        for i, b in enumerate(encoded):
            content += [{'type': 'text', 'text': f'IMAGE {i}'},
                        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+b}}]
        if config.get('image_first', False):
            content = content[1:] + content[:1]
        messages = ([] if placement == 'user_prefix' else [{'role': 'system', 'content': instructions}])
        messages += [{'role': 'user', 'content': content}]
        token_field = config.get('chat_token_field', 'max_tokens')
        if token_field not in ('max_tokens', 'max_completion_tokens'):
            raise ValueError('Unsupported chat token field')
        return dict(model=config['model'], messages=messages, stream=False,
                    reasoning_effort='high', **{token_field: 128000})
    if mode == 'anthropic':
        content = [{'type': 'text', 'text': prompt}]
        for i, b in enumerate(encoded):
            content += [{'type': 'text', 'text': f'IMAGE {i}'}, {'type': 'image', 'source':
                        {'type': 'base64', 'media_type': 'image/png', 'data': b}}]
        return dict(model=config['model'], system=instructions, max_tokens=128000, stream=True,
                    thinking={'type': 'adaptive'}, output_config={'effort': 'high'},
                    messages=[{'role': 'user', 'content': content}])
    raise ValueError('api_style must be responses, chat or anthropic')


def prepare(args):
    from PIL import Image
    sample = load(args.sample)
    allowed = {'id', 'task', 'images', 'query'}
    if set(sample) - allowed or sample['task'] not in ('segmentation', 'flow'):
        raise ValueError('Public sample fields: id,task,images,query; GT stays in a separate file')
    paths = [(Path(args.sample).resolve().parent/p).resolve() for p in sample['images']]
    expected = 1 if sample['task'] == 'segmentation' else 2
    if len(paths) != expected:
        raise ValueError(f'Task requires {expected} image(s)')
    sizes = []
    for p in paths:
        with Image.open(p) as im:
            if im.format != 'PNG' or im.mode != 'RGB' or max(im.size) > 512:
                raise ValueError('Freeze RGB PNG inputs with longest edge <=512 before prepare')
            sizes.append(im.size)
    if len(set(sizes)) != 1:
        raise ValueError('The two frames must have identical dimensions')
    if sample['task'] == 'segmentation' and not sample.get('query', '').strip():
        raise ValueError('Provide an explicit category query')
    config = load(args.config)
    request = body(config, sample, paths)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for i, p in enumerate(paths):
        shutil.copy2(p, out/f'input{i}.png')
    save(out/'sample.json', sample)
    save(out/'config.json', config)
    save(out/'request.json', request)
    (out/'instructions.txt').write_text((HERE/'COMMON_PROMPT.txt').read_text()+'\n\n'+task_prompt(sample))
    save(out/'freeze.json', {'protocol': 'student-brush-128k-v1', 'request': sha(out/'request.json'),
         'images': [sha(p) for p in paths], 'size': list(sizes[0]),
         'sources': {p.name: sha(p) for p in HERE.iterdir() if p.suffix in ('.py', '.txt')},
         'max_strokes': 100000, 'cpu_seconds': 55, 'wall_seconds': 70})
    print(json.dumps({'prepared': str(out), 'images': expected, 'api_calls': 0}))


def verify(out):
    f = load(out/'freeze.json')
    if sha(out/'request.json') != f['request']:
        raise ValueError('Frozen request changed; create a new version')
    for i, h in enumerate(f['images']):
        if sha(out/f'input{i}.png') != h:
            raise ValueError('Frozen input changed')
    for name, h in f['sources'].items():
        if sha(HERE/name) != h:
            raise ValueError('Frozen runtime changed: '+name)


def parse_response(mode, events):
    if mode == 'responses':
        terminal = next((e['response'] for e in reversed(events)
                         if e.get('type') in ('response.completed', 'response.incomplete', 'response.failed')), None)
        if terminal is None:
            raise ValueError('Missing terminal Responses receipt')
        text = ''.join(c.get('text', '') for item in terminal.get('output', [])
                       if item.get('type') == 'message' for c in item.get('content', [])
                       if c.get('type') == 'output_text')
        return dict(text=text, model=terminal.get('model'), usage=terminal.get('usage'),
                    finish=terminal.get('status'), response_id=terminal.get('id'))
    if mode == 'chat':
        d = events[0]; choice = d['choices'][0]
        return dict(text=choice['message'].get('content') or '', model=d.get('model'),
                    usage=d.get('usage'), finish=choice.get('finish_reason'), response_id=d.get('id'))
    texts, usage, model, finish, response_id = [], {}, None, None, None
    if not any(e.get('type') == 'message_stop' for e in events):
        raise ValueError('Missing Anthropic message_stop')
    for e in events:
        t = e.get('type')
        if t == 'message_start':
            m = e['message']; usage.update(m.get('usage', {})); model = m.get('model'); response_id = m.get('id')
        elif t == 'content_block_start' and e['content_block'].get('type') == 'text':
            texts.append(e['content_block'].get('text', ''))
        elif t == 'content_block_delta' and e['delta'].get('type') == 'text_delta':
            texts.append(e['delta']['text'])
        elif t == 'message_delta':
            usage.update(e.get('usage', {})); finish = e.get('delta', {}).get('stop_reason')
        elif t == 'error':
            raise ValueError('Provider stream error; see raw response')
    return dict(text=''.join(texts), model=model, usage=usage, finish=finish, response_id=response_id)


def call(args):
    import requests
    out = Path(args.out).resolve(); verify(out)
    c = load(out/'config.json'); request = load(out/'request.json')
    endpoint = os.environ[c['endpoint_env']]
    key = os.environ[c['key_env']]
    if not endpoint.startswith('https://'):
        raise ValueError('Supply the full HTTPS endpoint including /responses, /chat/completions or /messages')
    if request['model'] != c['model']:
        raise ValueError('Config model differs from frozen request')
    headers = {'Content-Type': 'application/json'}
    if c['api_style'] == 'anthropic':
        headers.update({'x-api-key': key, 'anthropic-version': '2023-06-01'})
    else:
        headers['Authorization'] = 'Bearer '+key
    # Exclusive creation prevents an accidental second request, including after timeout.
    with (out/'STARTED.json').open('x') as f:
        json.dump({'started': time.time(), 'model': c['model'], 'automatic_retries': 0}, f)
    start = time.monotonic()
    try:
        with requests.post(endpoint, json=request, headers=headers, stream=True,
                           timeout=(30, 1800), allow_redirects=False) as response:
            save(out/'http.json', {'status': response.status_code})
            if response.status_code != 200:
                (out/'raw_error.txt').write_text(response.text)
                raise RuntimeError('HTTP '+str(response.status_code)+'; no automatic retry')
            if request['stream']:
                events = []
                with (out/'events.jsonl').open('w') as f:
                    for line in response.iter_lines():
                        if not line.startswith(b'data:'):
                            continue
                        data = line[5:].strip()
                        if data == b'[DONE]':
                            continue
                        e = json.loads(data); events.append(e); f.write(json.dumps(e)+'\n'); f.flush()
            else:
                raw = response.json(); save(out/'raw_response.json', raw); events = [raw]
        result = parse_response(c['api_style'], events)
        result.update(seconds=time.monotonic()-start, cost_usd=None,
                      cost_status='pending provider settlement', requested_output_limit=128000)
        save(out/'response.json', result)
        if result['model'] not in c['accepted_response_models']:
            raise ValueError('Returned model ID mismatch; preserve receipt and check mapping')
        if not result['usage'] or not result['text'].strip():
            raise ValueError('Missing terminal usage or final program')
        from extract_code import extract_program
        (out/'program.py').write_text(extract_program(result['text']))
        save(out/'call_status.json', {'status': 'returned', 'finish': result['finish']})
        print(json.dumps({'status': 'returned', 'model': result['model'], 'finish': result['finish'], 'usage': result['usage']}))
    except Exception as e:
        # Do not echo connection strings, authorization headers or exception URL details.
        save(out/'call_status.json', {'status': 'needs_audit', 'error_type': type(e).__name__})
        raise RuntimeError('Request requires audit; inspect local receipts. Do not resend this case automatically.') from None


def execute(args):
    from PIL import Image
    import PIL
    import numpy as np
    from brush import render
    if sys.platform != 'linux' or PIL.__version__ != '9.0.1' or not shutil.which('bwrap'):
        raise RuntimeError('Execution requires Linux + bwrap + Pillow 9.0.1; see README')
    out = Path(args.out).resolve(); verify(out)
    work = out/'execution'; work.mkdir(exist_ok=False)
    sample = load(out/'sample.json')
    shutil.copy2(out/'program.py', work/'program.py')
    for p in out.glob('input[01].png'):
        shutil.copy2(p, work/p.name)
    save(work/'task.json', {'task': sample['task']})
    cmd = ['bwrap', '--unshare-all', '--die-with-parent']
    for p in ['/usr', '/lib', '/lib64', '/etc/alternatives', '/etc/ld.so.cache']:
        if Path(p).exists():
            cmd += ['--ro-bind', p, p]
    cmd += ['--dir', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--ro-bind', str(HERE), '/tools',
            '--bind', str(work), '/work', '--chdir', '/work', '--', '/usr/bin/python3', '/tools/worker.py']
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=70,
                           env={'PATH': '/usr/bin:/bin', 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
        result = {'status': 'failed', 'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}
    except subprocess.TimeoutExpired:
        result = {'status': 'failed', 'returncode': 124, 'stderr': '70 second wall timeout'}
    if result['returncode'] == 0:
        data = load(work/'strokes.json'); image = Image.open(work/'render.png')
        exact = np.array_equal(np.array(image), np.array(render(data)))
        result.update(replay_exact=exact, strokes=len(data['strokes']),
                      output_sha256=sha(work/'render.png'), status='completed' if exact else 'failed')
        if sample['task'] == 'flow' and exact:
            from flow_codec import decode
            np.save(work/'flow.npy', decode(np.array(image)))
    save(out/'execution_status.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('stdout', 'stderr')}))
    if result['status'] != 'completed':
        raise RuntimeError('Execution failed; original output retained')


def score(args):
    import numpy as np
    from PIL import Image
    out = Path(args.out); task = load(out/'sample.json')['task']
    status = load(out/'execution_status.json') if not args.prediction else {'status': 'completed'}
    if status['status'] != 'completed':
        raise ValueError('Record failed status with fixed-denominator success=0')
    if task == 'segmentation':
        pred = np.asarray(Image.open(args.prediction or out/'execution/render.png').convert('RGB')).mean(-1) >= 127.5
        gt = np.asarray(Image.open(args.gt).convert('L')) > 0
        if pred.shape != gt.shape or not gt.any():
            raise ValueError('LVIS rare positive GT must match frozen input dimensions and be nonempty')
        intersection = int((pred & gt).sum()); union = int((pred | gt).sum())
        result = dict(intersection=intersection, union=union, iou=intersection/union,
                      success_iou50=int(intersection/union >= .5))
    else:
        pred = np.load(args.prediction or out/'execution/flow.npy'); gt = np.load(args.gt)
        valid = np.load(args.valid).astype(bool)
        if pred.shape != gt.shape or valid.shape != gt.shape[:2] or not valid.any():
            raise ValueError('Flow/GT/valid shapes mismatch or no valid pixels')
        if not np.isfinite(gt[valid]).all() or not np.isfinite(pred).all():
            raise ValueError('Non-finite flow values')
        error = np.linalg.norm(pred[valid]-gt[valid], axis=-1)
        from flow_codec import encode, decode
        floor = np.linalg.norm(decode(encode(gt[valid]))-gt[valid], axis=-1)
        result = dict(epe=float(error.mean()), fraction_epe_lt3=float((error < 3).mean()),
                      codec_gt_epe=float(floor.mean()),
                      gt_out_of_range_fraction=float(((gt[valid] < -512) | (gt[valid] > 511.75)).any(-1).mean()))
    result.update(gt_sha256=sha(args.gt), valid_sha256=sha(args.valid) if args.valid else None)
    target = Path(args.prediction).with_suffix('.metrics.json') if args.prediction else out/'metrics.json'
    save(target, result); print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--sample', required=True); p.add_argument('--config', required=True); p.add_argument('--out', required=True)
    for name in ['call', 'execute', 'score']:
        p = sub.add_parser(name); p.add_argument('--out', required=True)
        if name == 'score':
            p.add_argument('--gt', required=True); p.add_argument('--valid'); p.add_argument('--prediction')
    args = parser.parse_args(); globals()[args.command](args)
