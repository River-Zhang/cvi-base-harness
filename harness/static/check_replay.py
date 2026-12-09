"""Independent replay in a fresh worker from the recorded brush marks."""
import json
import resource
from pathlib import Path

import numpy as np
from PIL import Image

resource.setrlimit(resource.RLIMIT_CPU, (55, 60))
meta = json.loads(Path('task.json').read_text())
strokes = json.loads(Path('strokes.json').read_text())
size = tuple(meta['size'])
if (strokes['width'], strokes['height']) != size or not 0 < len(strokes['strokes']) <= meta['max_strokes']:
    raise ValueError('Stroke dimensions or count disagree with the case')
if strokes['base'] != ('input' if meta['task'] == 'editing' else 'black'):
    raise ValueError('Unexpected canvas base')
if meta['task'] == 'flow':
    from brush import render
    if any(s['opacity'] != 1 for s in strokes['strokes']):
        raise ValueError('Flow strokes require full opacity')
else:
    from brush_render_bounded import render
expected = render(strokes, 'input.png' if meta['task'] == 'editing' else None)
with Image.open('render.png') as image:
    if image.mode != 'RGB' or image.size != size or not np.array_equal(np.asarray(image), np.asarray(expected)):
        raise ValueError('Rendered pixels disagree with the stroke replay')
print(json.dumps({'replay_exact': True, 'strokes': len(strokes['strokes'])}))
