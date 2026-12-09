"""Write the shared task prompt and the ordered input images for one case."""
import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

from PIL import Image

def check_assets(case, folder, names=None):
    """Report missing case files before any model or judge calls."""
    names = case['assets_sha256'] if names is None else names
    missing = [name for name in names if not (folder / name).is_file()]
    if not missing and case.get('prompt'):
        return
    absent = ', '.join(missing) if missing else 'restored prompt'
    if case.get('upstream'):
        hint = 'See SOURCES.md in the dataset and run tools/restore.py before inference.'
    else:
        hint = 'Download the full case directory from the pinned CVI-Bench release.'
    raise ValueError(f"{case['case_id']} requires {absent}. {hint}")


def verify_input(data, name, case):
    if hashlib.sha256(data).hexdigest() == case['assets_sha256'][name]:
        return
    # Upstream restoration also accepts lossless encodings of the frozen pixels.
    expected = case.get('upstream', {}).get('decoded_sha256', {}).get(name)
    if expected:
        with Image.open(io.BytesIO(data)) as image:
            if image.mode == 'P':
                image = image.convert('RGBA')
            descriptor = json.dumps([image.mode, list(image.size)]).encode()
            digest = hashlib.sha256(descriptor + b"\0" + image.tobytes()).hexdigest()
        if digest == expected:
            return
    raise ValueError(f"Input checksum mismatch for {case['case_id']}/{name}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dataset', type=Path)
    cli.add_argument('case_id')
    cli.add_argument('--model', help='Print archived base settings for this model and case')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    with (args.dataset / 'cases.jsonl').open() as stream:
        match = next((r for r in map(json.loads, stream) if r['case_id'] == args.case_id), None)
    if not match:
        cli.error(f'Unknown case ID: {args.case_id}')
    path = args.dataset / match['metadata']
    case = json.loads(path.read_text())
    task = case['task']
    images = ['frame_0.png', 'frame_1.png'] if task == 'flow' else ([] if task == 'generation' else ['input.png'])
    check_assets(case, path.parent, images)
    if args.model:
        settings = Path(__file__).resolve().parents[1] / 'configs/base-settings.csv'
        with settings.open() as stream:
            recorded = next((r for r in csv.DictReader(stream) if r['model'] == args.model and r['case_id'] == args.case_id), None)
        if recorded is None:
            cli.error(f'No archived settings for {args.model}/{args.case_id}')
        print('Run configuration:', json.dumps(recorded))
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        cli.error('Choose a new or empty output directory to avoid mixing inputs from different cases.')
    for name in images:
        verify_input((path.parent / name).read_bytes(), name, case)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'prompt.txt').write_text(case['prompt'])
    for name in images:
        shutil.copyfile(path.parent / name, args.out / name)
    if task == 'flow':
        (args.out / 'sample.json').write_text(json.dumps({'id': args.case_id, 'task': task, 'images': images}, indent=2))
        shutil.copyfile(Path(__file__).resolve().parents[1] / 'harness/flow/COMMON_PROMPT.txt', args.out / 'instructions.txt')
    print(f"{args.case_id}: canvas {case['canvas_size_wh']}; ordered images: {images}")

if __name__ == '__main__':
    main()
