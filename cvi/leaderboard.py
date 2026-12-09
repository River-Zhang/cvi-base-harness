"""Reproduce base-model scores from a pinned CVI-Bench dataset checkout."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

TASKS = ('semantic', 'instance', 'referring', 'reasoning', 'flow', 'editing', 'depth', 'normals', 'generation')
NATIVE = dict(instance='F1_IoU50', reasoning='IoU', depth='AbsRel', normals='mean_angle_degrees',
              editing='UGE', generation='VQAScore', flow='EPE')


def normal_accuracy(root, case_dir, rows):
    """The normal threshold statistic used by VPS is recovered from the raw renders."""
    target = np.load(case_dir / 'target.npy')
    with Image.open(case_dir / 'valid.png') as image:
        valid = np.asarray(image) > 0
    truth = target[valid].astype(np.float64)
    truth /= np.maximum(np.linalg.norm(truth, axis=1, keepdims=True), 1e-12)
    height, width = valid.shape
    cutoff = np.cos(np.deg2rad(11.25))
    for row in rows:
        with Image.open(root / row['prediction']) as image:
            rgb = np.asarray(image.convert('RGB').resize((width, height), Image.Resampling.BILINEAR))
        vec = rgb[valid].astype(np.float64) / 255 * 2 - 1
        length = np.linalg.norm(vec, axis=1)
        cosine = np.einsum('ij,ij->i', vec, truth) / np.maximum(length, 1e-12)
        row['metrics']['normal_accuracy'] = float(np.mean((length >= .01) & (cosine > cutoff)))


def aggregate(task, rows, zero_epe):
    values = [row['metrics'] for row in rows]
    if task == 'semantic':
        intersections = np.sum([m['intersection'] for m in values], axis=0)
        unions = np.sum([m['union'] for m in values], axis=0)
        included = unions > 0
        score = float(np.mean(intersections[included] / unions[included]))
    elif task == 'referring':
        score = sum(m['intersection'] for m in values) / sum(m['union'] for m in values)
    else:
        score = mean(m[NATIVE[task]] for m in values)
    if task == 'depth':
        normalized = mean(m['delta1'] for m in values)
    elif task == 'normals':
        normalized = mean(m['normal_accuracy'] for m in values)
    elif task == 'editing':
        normalized = (score - 1) / 4
    elif task == 'flow':
        normalized = max(0, 1 - score / zero_epe)
    else:
        normalized = score
    return score, normalized


def summarize(root):
    models = json.loads((root / 'models.json').read_text())
    cases = defaultdict(set)
    case_dir = {}
    with (root / 'cases.jsonl').open() as stream:
        for case in map(json.loads, stream):
            cases[case['task']].add(case['case_id'])
            case_dir[case['case_id']] = (root / case['metadata']).parent
    metrics = defaultdict(list)
    by_normal_case = defaultdict(list)
    seen = set()
    with (root / 'results.jsonl').open() as stream:
        for row in map(json.loads, stream):
            model, rep, task, case = (row[k] for k in ('model','seed','task','case_id'))
            identity = (model, rep, task, case)
            if identity in seen or model not in models or rep not in (0,1,2) or case not in cases[task]:
                raise ValueError(f'Unexpected index row: {identity}')
            seen.add(identity)
            if row['in_main_score']:
                if row['status'] != 'ok':
                    raise ValueError(f'Missing scored prediction: {identity}')
                metrics[model, rep, task].append(row)
                if task == 'normals':
                    by_normal_case[case].append(row)
    if len(seen) != 3 * len(models) * len(case_dir):
        raise ValueError('Incomplete results index')
    for case, rows in by_normal_case.items():
        normal_accuracy(root, case_dir[case], rows)

    zero_errors = []
    for case in sorted(cases['flow']):
        gt = np.load(case_dir[case] / 'target.npy')
        valid = np.load(case_dir[case] / 'valid.npy').astype(bool)
        zero_errors.append(float(np.linalg.norm(gt[valid], axis=1).mean()))
    zero_epe = mean(zero_errors)

    scores = []
    for model in models:
        result = dict(model=model)
        normalized = []
        for task in TASKS:
            native = []
            for rep in range(3):
                group = metrics[model, rep, task]
                expected = cases[task]
                if model == 'kimi-k3.1-pro' and task == 'flow':
                    expected = expected - {'sintel_bamboo_2_frame_0045_final'}
                if {r['case_id'] for r in group} != expected:
                    raise ValueError(f'Unexpected scoring cohort: {model}/{task}/{rep}')
                score, component = aggregate(task, group, zero_epe)
                native.append(score)
                normalized.append(component)
            result[task] = mean(native) * (100 if task in TASKS[:4] else 1)
        result['VPS'] = 100 * mean(normalized)
        scores.append(result)
    for row in scores:
        ranks = []
        for task in TASKS:
            direction = 1 if task in ('depth','normals','flow') else -1
            values = [direction * other[task] for other in scores]
            target = direction * row[task]
            ranks.append(1 + sum(x < target for x in values) + (values.count(target) - 1) / 2)
        row['average_rank'] = mean(ranks)
    return sorted(scores, key=lambda r: -r['VPS'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset', type=Path)
    rows = summarize(cli.parse_args().dataset)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
