"""Recompute valid-pixel flow metrics on the evaluation grid."""
import argparse
from pathlib import Path
import numpy as np

def score(case_dir, prediction):
    gt = np.load(case_dir / 'target.npy', allow_pickle=False)
    valid = np.load(case_dir / 'valid.npy', allow_pickle=False).astype(bool)
    pred = np.load(prediction, allow_pickle=False)
    if pred.shape != gt.shape or gt.shape != (*valid.shape, 2):
        raise ValueError('Expected matching flow arrays of shape (height, width, 2)')
    if not valid.any() or not np.isfinite(pred).all():
        raise ValueError('Expected a finite prediction and a nonempty valid mask')
    errors = np.linalg.norm(pred[valid] - gt[valid], axis=-1)
    return float(errors.mean()), float((errors < 3).mean())

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('case_dir', type=Path)
    cli.add_argument('prediction', type=Path)
    args = cli.parse_args()
    epe, acc3 = score(args.case_dir, args.prediction)
    print(f'EPE: {epe:.8f} px; fraction below 3 px: {acc3:.8f}')
