"""flow-rgb12-q025-v1: two signed 12-bit components packed into RGB."""
import numpy as np

VERSION = 'flow-rgb12-q025-v1'


def flow_color(u, v):
    a = int(np.clip(np.rint(float(u) * 4), -2048, 2047)) + 2048
    b = int(np.clip(np.rint(float(v) * 4), -2048, 2047)) + 2048
    return (a >> 4, ((a & 15) << 4) | (b >> 8), b & 255)


def encode(flow):
    q = np.clip(np.rint(np.asarray(flow) * 4), -2048, 2047).astype(np.int32) + 2048
    a, b = q[..., 0], q[..., 1]
    return np.stack([a >> 4, ((a & 15) << 4) | (b >> 8), b & 255], -1).astype(np.uint8)


def decode(rgb):
    p = np.asarray(rgb).astype(np.int32)
    a = (p[..., 0] << 4) | (p[..., 1] >> 4)
    b = ((p[..., 1] & 15) << 8) | p[..., 2]
    return (np.stack([a, b], -1).astype(np.float32) - 2048) / 4
