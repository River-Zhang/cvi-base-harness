"""Run the archived brush interfaces under Linux, then independently verify replay."""
import functools
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / 'harness/static'
FLOW = ROOT / 'harness/flow'


def isolated_command():
    if not shutil.which('bwrap'):
        raise RuntimeError('The drawing worker requires Linux and bubblewrap (bwrap).')
    cmd = ['bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
           '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'OPENBLAS_NUM_THREADS', '1',
           '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    for path in ('/usr', '/lib', '/lib64', '/etc/ld.so.cache', '/etc/alternatives'):
        if Path(path).exists():
            cmd.extend(['--ro-bind', path, path])
    return cmd + ['--dir', '/proc', '--dev', '/dev', '--tmpfs', '/tmp']


@functools.lru_cache(maxsize=1)
def preflight():
    cmd = isolated_command() + ['--', '/usr/bin/python3', '-c',
        'import numpy,PIL; assert PIL.__version__ == "9.0.1", "worker requires Pillow 9.0.1"']
    subprocess.run(cmd, check=True, timeout=15)


def execute(case, images, program, output, max_strokes):
    task = case['task']
    meta = dict(task=task, size=case['canvas_size_wh'], max_strokes=max_strokes)
    if 'output_contract' in case:
        meta['output_contract'] = case['output_contract']
    workers = {'check.py': STATIC/'check_replay.py'}
    if task == 'flow':
        workers.update({name: FLOW/name for name in ('worker.py', 'brush.py', 'flow_codec.py')})
    else:
        workers.update({name: STATIC/name for name in ('worker.py', 'task_contracts.py')})
        workers.update({name: ROOT/'cvi'/name for name in ('brush.py', 'brush_render_bounded.py')})
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        work = stage/'work'
        work.mkdir()
        metadata = stage/'task.json'
        metadata.write_text(json.dumps(meta))
        cmd = isolated_command() + ['--dir', '/tools', '--bind', str(work), '/work', '--chdir', '/work']
        for name, src in workers.items():
            cmd.extend(['--ro-bind', str(src), '/tools/'+name])
        files = {'task.json': metadata, 'program.py': program}
        for i, image in enumerate(images):
            files[f'input{i}.png' if task == 'flow' else 'input.png'] = image
        for name, src in files.items():
            cmd.extend(['--ro-bind', str(src.resolve()), '/work/'+name])
        for action in ('worker.py', 'check.py'):
            process = subprocess.run(cmd + ['--', '/usr/bin/python3', '/tools/'+action],
                                     capture_output=True, text=True, timeout=70)
            if process.returncode:
                raise RuntimeError(f'{action} exited {process.returncode}: {process.stderr[-1500:]}')
            for name in ('strokes.json', 'render.png'):
                info = (work/name).lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024**2:
                    raise ValueError(f'Invalid worker artifact: {name}')
        replay = json.loads(process.stdout)
        os.replace(work/'render.png', output/'prediction.png')
        os.replace(work/'strokes.json', output/'strokes.json')
        return replay
