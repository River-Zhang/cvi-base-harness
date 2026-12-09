"""Replay the archived ten-triangles generation example without a model call."""
import argparse
import hashlib
import json
from pathlib import Path

from cvi import brush
from cvi.brush_render_bounded import render
from examples.generation_030 import draw

EXPECTED_RGB_SHA256 = '569330f4e2af44bd6a8dff151d40f8ba79f1fe49075a2abb19fe319bbd093b70'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs/generation_030'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    brush.MAX_STROKES = 100_000
    canvas = brush.Canvas(1024, 1024)
    draw(canvas, canvas.width, canvas.height)
    canvas.save(out / 'strokes.json')
    image = render(json.loads((out / 'strokes.json').read_text()))
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    if digest != EXPECTED_RGB_SHA256:
        raise ValueError(f'Archived pixels differ: {digest}')
    image.save(out / 'prediction.png')
    print(f'{len(canvas.strokes):,} strokes; RGB pixels match the archived prediction.')
    print(out / 'prediction.png')

if __name__ == '__main__':
    main()
