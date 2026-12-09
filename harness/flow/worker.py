"""Run only inside the bwrap command in run.py; generated code never sees API keys/GT."""
import ast
import json
import math
import random
import resource
from pathlib import Path

import numpy as np
from PIL import Image
import PIL
import brush
from flow_codec import flow_color


def validate(source):
    tree = ast.parse(source)
    blocked = {'open', 'eval', 'exec', 'compile', 'globals', 'locals', 'getattr',
               'setattr', 'delattr', 'vars', 'dir', 'input', 'breakpoint'}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            raise ValueError('Use the preloaded globals; zero imports are allowed')
        if isinstance(n, ast.Attribute) and n.attr.startswith('_'):
            raise ValueError('Private attributes unavailable')
        if isinstance(n, ast.Name) and (n.id.startswith('__') or n.id in blocked):
            raise ValueError('Unavailable Python capability: ' + n.id)
    return tree


def main():
    if PIL.__version__ != '9.0.1':
        raise RuntimeError('Formal execution requires Pillow 9.0.1')
    resource.setrlimit(resource.RLIMIT_CPU, (55, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024**2, 64 * 1024**2))
    meta = json.loads(Path('task.json').read_text())
    im = Image.open('input0.png').convert('RGB')
    W, H = im.size
    brush.MAX_STROKES = 100000
    canvas = brush.Canvas(W, H)
    arr = np.array(im)

    def rgb(x, y):
        return tuple(arr[min(H-1, max(0, int(y))), min(W-1, max(0, int(x)))])

    ns = dict(canvas=canvas, np=np, math=math, random=random, W=W, H=H,
              input_rgb=arr, rgb=rgb)
    if meta['task'] == 'flow':
        ns.update(input_rgb0=arr, input_rgb1=np.array(Image.open('input1.png').convert('RGB')),
                  flow_color=flow_color)
    random.seed(20261115)
    np.random.seed(20261115)
    tree = validate(Path('program.py').read_text())
    exec(compile(tree, 'program.py', 'exec'), ns)
    if not 0 < len(canvas.strokes) <= 100000:
        raise ValueError('A valid program produces 1..100000 strokes')
    if meta['task'] == 'flow' and any(s['opacity'] != 1 for s in canvas.strokes):
        raise ValueError('Flow packed RGB requires opacity=1 for every stroke')
    canvas.save('strokes.json')
    data = json.loads(Path('strokes.json').read_text())
    brush.render(data).save('render.png')
    print(json.dumps({'strokes': len(canvas.strokes), 'size': [W, H], 'pillow': PIL.__version__}))


if __name__ == '__main__':
    main()
