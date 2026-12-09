"""Run one CVI-Bench case or the entire nine-task benchmark with your model."""
import argparse
from collections import Counter, defaultdict
import csv
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
from statistics import mean
import sys

from cvi import execution, metrics, providers
from cvi.case import check_assets, verify_input
from cvi.leaderboard import TASKS, aggregate
from harness.flow.extract_code import extract_program

ROOT = execution.ROOT
CREATIVE = {'editing', 'generation'}
COHORT = {task: 20 if task == 'flow' else 50 for task in TASKS}
# Mean zero-motion EPE on the 20 frame pairs in the pinned release.
RELEASE_ZERO_EPE = 10.742635130882263


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    providers.atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', type=Path, default=Path('data/cvi_bench'))
    cli.add_argument('--model', required=True, help='Provider model ID or local adapter model name')
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument('--case', metavar='CASE_ID')
    selection.add_argument('--all', action='store_true')
    cli.add_argument('--seeds', nargs='+', type=int, choices=range(3), help='Repetition IDs; defaults to 0 for one case, 0 1 2 for --all')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--api', choices=['chat', 'responses'], default='chat')
    cli.add_argument('--adapter', metavar='MODULE:FUNCTION', help='Python function called with a public request dictionary')
    cli.add_argument('--max-output-tokens', type=int, help='Override the model budget; the flow protocol uses 128000')
    cli.add_argument('--reasoning-effort', choices=['high', 'medium', 'low', 'omit'])
    cli.add_argument('--plan', action='store_true', help='Print the selection without calling a model or writing files')
    cli.add_argument('--defer-judges', action='store_true', help='Render creative outputs now and score them on a later run')
    cli.add_argument('--retry-unanswered', action='store_true', help='Allow a new request for a prior attempt with no saved response')
    args = cli.parse_args()
    args.seeds = args.seeds or ([0, 1, 2] if args.all else [0])
    if len(args.seeds) != len(set(args.seeds)) or (args.max_output_tokens is not None and args.max_output_tokens < 1):
        cli.error('Use unique seed IDs and a positive output-token budget')
    return args


def select(args):
    index = args.dataset/'cases.jsonl'
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    if len({r['case_id'] for r in rows}) != len(rows) or any(r['task'] not in TASKS for r in rows):
        raise ValueError('Invalid case index')
    if args.all:
        if Counter(r['task'] for r in rows) != COHORT:
            raise ValueError('--all requires the released 420-case index')
    else:
        rows = [r for r in rows if r['case_id'] == args.case]
        if not rows:
            raise ValueError(f'Unknown case ID: {args.case}')
    return rows


def settings(args, case, archived):
    task = case['task']
    row = archived.get(case['case_id'], {})
    strokes = int(row.get('max_strokes', 100000))
    tokens = args.max_output_tokens or int(row.get('max_output_tokens', 128000 if task == 'flow' else 24576))
    effort = args.reasoning_effort or row.get('reasoning_effort', 'high')
    if task == 'flow':
        instructions = (ROOT/'harness/flow/COMMON_PROMPT.txt').read_text()
        instructions = instructions.replace('128000 total', f'{tokens} total').replace(
            'Reasoning effort is high.', '' if effort == 'omit' else f'Reasoning effort is {effort}.')
    elif task in CREATIVE:
        instructions = (ROOT/'docs/creation-instructions.txt').read_text().replace('24,576 total', f'{tokens:,} total')
    else:
        instructions = (ROOT/'docs/perception-instructions.txt').read_text().replace('50,000 generated', f'{strokes:,} generated')
    return dict(model=args.model, instructions=instructions, prompt=case['prompt'], task=task,
                case_id=case['case_id'], size=case['canvas_size_wh'], max_output_tokens=tokens,
                max_strokes=strokes, reasoning_effort=effort)


def ask_once(marker, response, call, retry):
    if response.exists():
        return response.read_text()
    if marker.exists() and not retry:
        raise RuntimeError(f'Unanswered request recorded in {marker}. Review it before using --retry-unanswered.')
    save(marker, {'request_started': True})
    text = call()
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Expected nonempty model response text')
    providers.atomic_text(response, text)
    return text


def run_case(args, case, folder, out, seed, archived, generate):
    task = case['task']
    out.mkdir(exist_ok=True, parents=True)
    record = out/'result.json'
    names = ['frame_0.png', 'frame_1.png'] if task == 'flow' else ([] if task == 'generation' else ['input.png'])
    images = [folder/name for name in names]
    request = settings(args, case, archived)
    request['seed'] = seed
    request['images'] = names
    request_path = out/'request.json'
    identity = dict(request, case_sha256=hashlib.sha256((folder/'case.json').read_bytes()).hexdigest())
    if request_path.exists() and load(request_path) != identity:
        raise ValueError(f'Saved case or request settings differ in {out}. Choose another --out.')
    if record.exists() and load(record)['status'] == 'scored':
        return load(record)
    save(request_path, identity)
    row = dict(model=args.model, seed=seed, task=task, case_id=case['case_id'])
    program = out/'program.py'
    stage = 'inputs'
    try:
        image_bytes = [image.read_bytes() for image in images]
        for name, data in zip(names, image_bytes):
            verify_input(data, name, case)
        if not program.exists():
            stage = 'model_request'
            text = ask_once(out/'model-attempt.json', out/'response.txt',
                            lambda: generate(dict(request, images=image_bytes)), args.retry_unanswered)
            stage = 'extract'
            providers.atomic_text(program, extract_program(text))
        replay_path = out/'replay.json'
        stage = 'render'
        if not replay_path.exists():
            save(replay_path, execution.execute(case, images, program, out, request['max_strokes']))
        row.update(load(replay_path))
        if task in CREATIVE and args.defer_judges:
            row['status'] = 'pending_judge'
        else:
            stage = 'score'
            if task == 'editing':
                marker = out/'judge-attempt.json'
                if marker.exists() and not (out/'judge-response.txt').exists() and not args.retry_unanswered:
                    raise RuntimeError(f'Unanswered judge request in {out}. Review before using --retry-unanswered.')
                save(marker, {'request_started': True})
            scorer = providers.creative_score if task in CREATIVE else metrics.score
            row.update(status='scored', metrics=scorer(case, folder, out))
    except Exception as error:
        row.update(status='failed', stage=stage, error=f'{type(error).__name__}: {error}')
    save(record, row)
    return row


def summary(rows, selected, seeds):
    counts = Counter(r['task'] for r in selected)
    report = {'requested': len(selected)*len(seeds), 'status': dict(Counter(r['status'] for r in rows)),
              'tasks': {}, 'VPS': None}
    groups = defaultdict(list)
    for r in rows:
        if r['status'] == 'scored':
            groups[r['task'], r['seed']].append(r)
    normalized = []
    for task, total in counts.items():
        native = []
        for seed in seeds:
            group = groups[task, seed]
            if len(group) == total:
                value, component = aggregate(task, group, RELEASE_ZERO_EPE)
                native.append(value)
                normalized.append(component)
        report['tasks'][task] = dict(scored=sum(len(groups[task, s]) for s in seeds), expected=total*len(seeds))
        if len(native) == len(seeds):
            report['tasks'][task]['native_score'] = mean(native) * (100 if task in TASKS[:4] else 1)
    if counts == COHORT and set(seeds) == {0, 1, 2} and len(normalized) == 27:
        report['VPS'] = 100*mean(normalized)
    return report


def main():
    args = arguments()
    rows = select(args)
    plan = dict(model=args.model, cases=len(rows), seeds=args.seeds, model_runs=len(rows)*len(args.seeds),
                by_task=dict(Counter(r['task'] for r in rows)))
    print(json.dumps(plan), flush=True)
    if args.plan:
        return 0
    cases = []
    for row in rows:
        path = args.dataset/row['metadata']
        case = load(path)
        if any(case[k] != row[k] for k in ('case_id', 'task')):
            raise ValueError(f'Case index and metadata disagree: {path}')
        check_assets(case, path.parent)
        cases.append((case, path.parent))
    execution.preflight()
    endpoint = os.getenv('CVI_MODEL_URL', '')
    adapter = None
    if args.adapter:
        module, function = args.adapter.split(':', 1)
        adapter = getattr(importlib.import_module(module), function)
    elif not endpoint:
        raise ValueError('Set CVI_MODEL_URL to a complete model endpoint or supply --adapter')
    generate = adapter or (lambda request: providers.generate(request, args.api, endpoint))
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(version=1, model=args.model, adapter=args.adapter, api=args.api, endpoint=endpoint if not adapter else None,
                      max_output_tokens=args.max_output_tokens, reasoning_effort=args.reasoning_effort,
                      index_sha256=hashlib.sha256((args.dataset/'cases.jsonl').read_bytes()).hexdigest())
        config_path = args.out/'config.json'
        if config_path.exists() and load(config_path) != config:
            raise ValueError('Output belongs to a different model, dataset or configuration. Choose another --out.')
        save(config_path, config)
        with (ROOT/'configs/base-settings.csv').open() as stream:
            archived = {r['case_id']: r for r in csv.DictReader(stream) if r['model'] == args.model}
        if not args.defer_judges:
            tasks = set()
            for case, _ in cases:
                if case['task'] in CREATIVE:
                    for seed in args.seeds:
                        result = args.out/f'seed_{seed}'/case['task']/case['case_id']/'result.json'
                        if not result.exists() or load(result)['status'] != 'scored':
                            tasks.add(case['task'])
                            break
            if 'editing' in tasks and not os.getenv('CVI_JUDGE_URL'):
                raise ValueError('Set CVI_JUDGE_URL for the editing judge or use --defer-judges.')
            if 'generation' in tasks:
                providers.vqa_model()
        results = []
        for seed in args.seeds:
            for case, folder in cases:
                out = args.out/f'seed_{seed}'/case['task']/case['case_id']
                result = run_case(args, case, folder, out, seed, archived, generate)
                results.append(result)
                print(f"[{len(results)}/{plan['model_runs']}] seed {seed} {case['case_id']}: {result['status']}", flush=True)
                if result.get('stage') == 'model_request':
                    print(result['error'], file=sys.stderr)
                    break
            if results[-1].get('stage') == 'model_request':
                break
        report = dict(model=args.model, seeds=args.seeds, **summary(results, rows, args.seeds))
        save(args.out/'summary.json', report)
        print(json.dumps(report))
        return int(any(r['status'] == 'failed' for r in results))


if __name__ == '__main__':
    sys.exit(main())
