"""Compute native scores for predictions on the released evaluation targets."""
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from cvi.flow import score as score_flow
from harness.flow.flow_codec import decode


def read_image(path):
    with Image.open(path) as image:
        return np.array(image)


def nearest_palette(rgb, palette):
    rgb = rgb.astype(np.float32)
    distance = np.full(rgb.shape[:2], np.inf)
    labels = np.zeros(rgb.shape[:2], np.int16)
    for i, color in enumerate(palette):
        candidate = np.square(rgb - color).sum(-1)
        take = candidate < distance
        distance[take] = candidate[take]
        labels[take] = i
    return labels


def instance_score(rgb, valid, truth, palette):
    labels = nearest_palette(rgb, [[0, 0, 0]] + palette)
    instances = [labels == k for k in np.unique(labels[valid]) if k != 0]
    iou = np.zeros((len(truth), len(instances)))
    for i, gt in enumerate(truth):
        for j, pred in enumerate(instances):
            iou[i, j] = (gt & pred & valid).sum() / max(1, ((gt | pred) & valid).sum())
    match = iou >= .5
    rows, cols = linear_sum_assignment(-(min(iou.shape) + 1) * match - iou)
    tp = int(match[rows, cols].sum())
    return dict(F1_IoU50=2*tp / max(1, len(truth) + len(instances)), TP=tp,
                FP=len(instances)-tp, FN=len(truth)-tp)


def score(case, folder, out):
    task = case['task']
    path = out/'prediction.png'
    rgb = read_image(path)
    if task == 'flow':
        np.save(out/'flow.npy', decode(rgb))
        epe, acc3 = score_flow(folder, out/'flow.npy')
        return dict(EPE=epe, fraction_below_3=acc3)
    valid = read_image(folder/'valid.png') > 0
    if task == 'depth':
        truth = np.load(folder/'target.npy')
        h, w = valid.shape
        y = np.floor(np.arange(h) * rgb.shape[0] / h).astype(int)
        x = np.floor(np.arange(w) * rgb.shape[1] / w).astype(int)
        signal = (rgb.astype(np.float32).mean(-1)/255)[y[:, None], x][valid].astype(np.float64)
        gt = truth[valid].astype(np.float64)
        scale, shift = np.linalg.lstsq(np.stack([signal, np.ones_like(signal)], -1), 1/gt, rcond=None)[0]
        low, high = case['depth_range_metres']
        d = np.clip(1/np.maximum(scale*signal + shift, 1e-6), low, gt.max() if high is None else high)
        return dict(AbsRel=float((np.abs(d-gt)/gt).mean()), delta1=float((np.maximum(d/gt, gt/d)<1.25).mean()))
    sampling = getattr(Image, 'Resampling', Image)
    rgb = np.asarray(Image.fromarray(rgb).resize(tuple(case['original_size']),
                     sampling.BILINEAR if task == 'normals' else sampling.NEAREST))
    if task == 'normals':
        gt = np.load(folder/'target.npy')[valid].astype(float)
        gt /= np.maximum(np.linalg.norm(gt, axis=1, keepdims=True), 1e-12)
        vec = rgb[valid].astype(float)/255*2-1
        length = np.linalg.norm(vec, axis=1)
        cosine = np.einsum('ij,ij->i', vec, gt)/np.maximum(length, 1e-12)
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        angles[length < .01] = 90
        return dict(mean_angle_degrees=float(angles.mean()), normal_accuracy=float((angles < 11.25).mean()))
    if task == 'instance':
        with np.load(folder/'target.npz') as target:
            return instance_score(rgb, valid, target['masks'].astype(bool), case['output_contract']['instance_palette'])
    gt = read_image(folder/'target.png')
    if task == 'semantic':
        palette = list(case['output_contract']['palette'].values())
        pred = nearest_palette(rgb, palette)
        intersection = np.bincount(gt[pred == gt], minlength=len(palette))
        union = np.bincount(pred.ravel(), minlength=len(palette)) + np.bincount(gt.ravel(), minlength=len(palette)) - intersection
        return dict(intersection=intersection.tolist(), union=union.tolist(),
                    mIoU=float((intersection[union > 0] / union[union > 0]).mean()))
    if task not in ('reasoning', 'referring'):
        raise ValueError(f'Unknown perception task {task}')
    pred = rgb.mean(-1) >= 127.5
    inter = int((pred & (gt == 1) & valid).sum())
    union = int(((pred | (gt == 1)) & valid).sum())
    return dict(intersection=inter, union=union, IoU=inter / max(1, union))
