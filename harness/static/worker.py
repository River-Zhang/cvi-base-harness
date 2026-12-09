"""Execute a single model program in the isolated flat-brush environment."""
import ast
import json
import math
import random
import resource
from pathlib import Path

import numpy as np
from PIL import Image

import brush
from brush_render_bounded import render
from task_contracts import runtime_globals


def parse_program(source):
    tree = ast.parse(source)
    blocked = {'open', 'eval', 'exec', 'compile', 'globals', 'locals', 'getattr',
               'setattr', 'delattr', 'vars', 'dir', 'input', 'breakpoint'}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            if any(name.split('.')[0] not in ('math', 'random', 'numpy') for name in names):
                raise ValueError('Only math, random and numpy imports are available')
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ValueError('Private attributes unavailable')
        if isinstance(node, ast.Name) and (node.id.startswith('__') or node.id in blocked):
            raise ValueError('Unavailable Python capability: ' + node.id)
    return tree


def main():
    resource.setrlimit(resource.RLIMIT_CPU, (55, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2,) * 2)
    meta = json.loads(Path('task.json').read_text())
    task = meta['task']
    w, h = meta['size']
    brush.MAX_STROKES = meta['max_strokes']
    canvas = brush.Canvas(w, h, base='input' if task == 'editing' else None)
    env = dict(canvas=canvas, W=w, H=h, math=math, random=random, np=np)
    if task != 'generation':
        image = Image.open('input.png').convert('RGB')
        if image.size != (w, h):
            raise ValueError('Input dimensions disagree with the case')
        def rgb(x, y):
            return image.getpixel((min(w-1, max(0, int(x))), min(h-1, max(0, int(y)))))
        env.update(rgb=rgb, input_rgb=np.asarray(image).copy())
    if 'output_contract' in meta:
        env.update(runtime_globals(meta['output_contract']))
    random.seed(20261115)
    np.random.seed(20261115)
    exec(compile(parse_program(Path('program.py').read_text()), 'program.py', 'exec'), env)
    if not 0 < len(canvas.strokes) <= brush.MAX_STROKES:
        raise ValueError('Expected at least one stroke within the configured budget')
    canvas.save('strokes.json')
    render(json.loads(Path('strokes.json').read_text()), 'input.png').save('render.png')


if __name__ == '__main__':
    main()
