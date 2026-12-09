# Dense, coarse-to-fine, edge-aware TV-L1 optical flow.
canvas.polygon([(0, 0), (W, 0), (W, H), (0, H)],
               flow_color(0, 0), opacity=1)

def soften(a):
    p = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    b = 0.125 * p[:, :-2] + 0.75 * p[:, 1:-1] + 0.125 * p[:, 2:]
    p = np.pad(b, ((1, 1), (0, 0)), mode="edge")
    return (0.125 * p[:-2] + 0.75 * p[1:-1] + 0.125 * p[2:]).astype(np.float32)

def reduce_image(a):
    p = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    b = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    p = np.pad(b, ((1, 1), (0, 0)), mode="edge")
    b = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return b[::2, ::2].copy()

def gradient(a):
    gx = np.empty_like(a)
    gy = np.empty_like(a)
    gx[:, 1:-1] = 0.5 * (a[:, 2:] - a[:, :-2])
    gx[:, 0] = a[:, 1] - a[:, 0]
    gx[:, -1] = a[:, -1] - a[:, -2]
    gy[1:-1] = 0.5 * (a[2:] - a[:-2])
    gy[0] = a[1] - a[0]
    gy[-1] = a[-1] - a[-2]
    return gx, gy

def sample(a, xx, yy):
    hh, ww = a.shape
    xx = np.clip(xx, 0, ww - 1)
    yy = np.clip(yy, 0, hh - 1)
    ix = xx.astype(np.int32)
    iy = yy.astype(np.int32)
    jx = np.minimum(ix + 1, ww - 1)
    jy = np.minimum(iy + 1, hh - 1)
    ax = xx - ix
    ay = yy - iy
    return ((1 - ay) * ((1 - ax) * a[iy, ix] + ax * a[iy, jx]) +
            ay * ((1 - ax) * a[jy, ix] + ax * a[jy, jx])).astype(np.float32)

def enlarge(a, shape):
    hh, ww = shape
    oh, ow = a.shape
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    return sample(a, xx * (ow / float(ww)), yy * (oh / float(hh)))

im0 = np.asarray(input_rgb0, dtype=np.float32)
im1 = np.asarray(input_rgb1, dtype=np.float32)
gray0 = (0.299 * im0[:, :, 0] + 0.587 * im0[:, :, 1] +
         0.114 * im0[:, :, 2]) / 255.0
gray1 = (0.299 * im1[:, :, 0] + 0.587 * im1[:, :, 1] +
         0.114 * im1[:, :, 2]) / 255.0

pyr0 = [soften(gray0)]
pyr1 = [soften(gray1)]
while len(pyr0) < 5 and min(pyr0[-1].shape) >= 48:
    pyr0.append(reduce_image(pyr0[-1]))
    pyr1.append(reduce_image(pyr1[-1]))

u = None
v = None
theta = 0.3
dual_step = 0.125 / theta
data_bound = 40.0 * theta

for level in range(len(pyr0) - 1, -1, -1):
    a = pyr0[level]
    b = pyr1[level]
    hh, ww = a.shape
    if u is None:
        u = np.zeros_like(a)
        v = np.zeros_like(a)
    else:
        oh, ow = u.shape
        u = enlarge(u, a.shape) * (ww / float(ow))
        v = enlarge(v, a.shape) * (hh / float(oh))

    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    bx, by = gradient(b)
    ax, ay = gradient(a)
    edge = np.sqrt(ax * ax + ay * ay)
    tv_weight = (0.45 + 0.55 * np.exp(-edge / 0.055)).astype(np.float32)

    pux = np.zeros_like(a)
    puy = np.zeros_like(a)
    pvx = np.zeros_like(a)
    pvy = np.zeros_like(a)
    dux = np.zeros_like(a)
    duy = np.zeros_like(a)
    dvx = np.zeros_like(a)
    dvy = np.zeros_like(a)

    for warp in range(6):
        wx = xx + u
        wy = yy + v
        bw = sample(b, wx, wy)
        gx = sample(bx, wx, wy)
        gy = sample(by, wx, wy)
        g2 = gx * gx + gy * gy
        rho_constant = bw - a - gx * u - gy * v
        denominator = np.maximum(g2, 1.0e-10)

        for iteration in range(65):
            rho = rho_constant + gx * u + gy * v
            correction = np.clip(rho / denominator, -data_bound, data_bound)
            proximal_u = u - correction * gx
            proximal_v = v - correction * gy

            div_u = pux + puy
            div_u[:, 1:] -= pux[:, :-1]
            div_u[1:] -= puy[:-1]
            div_v = pvx + pvy
            div_v[:, 1:] -= pvx[:, :-1]
            div_v[1:] -= pvy[:-1]

            new_u = proximal_u + theta * div_u
            new_v = proximal_v + theta * div_v

            dux[:, :-1] = new_u[:, 1:] - new_u[:, :-1]
            duy[:-1] = new_u[1:] - new_u[:-1]
            dvx[:, :-1] = new_v[:, 1:] - new_v[:, :-1]
            dvy[:-1] = new_v[1:] - new_v[:-1]

            norm_u = np.sqrt(dux * dux + duy * duy)
            norm_v = np.sqrt(dvx * dvx + dvy * dvy)
            denom_u = 1.0 + dual_step * norm_u / tv_weight
            denom_v = 1.0 + dual_step * norm_v / tv_weight
            pux = (pux + dual_step * dux) / denom_u
            puy = (puy + dual_step * duy) / denom_u
            pvx = (pvx + dual_step * dvx) / denom_v
            pvy = (pvy + dual_step * dvy) / denom_v

            u = new_u
            v = new_v

# Suppress numerical residuals in genuinely stationary image patches.
difference = np.mean(np.abs(im1 - im0), axis=2)
pad = np.pad(difference, ((3, 3), (3, 3)), mode="edge")
integral = np.pad(pad, ((1, 0), (1, 0)), mode="constant")
integral = integral.cumsum(axis=0).cumsum(axis=1)
local_difference = (integral[7:, 7:] - integral[:-7, 7:] -
                    integral[7:, :-7] + integral[:-7, :-7]) / 49.0
stationary = (local_difference < 0.12) & (u * u + v * v < 0.64)
u[stationary] = 0.0
v[stationary] = 0.0
u = np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0)
v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)

qu = np.clip(np.rint(4.0 * u), -2048, 2047).astype(np.int32)
qv = np.clip(np.rint(4.0 * v), -2048, 2047).astype(np.int32)
keys = (qu + 2048) * 4096 + qv + 2048
zero_key = 2048 * 4096 + 2048

# Quantized horizontal runs preserve quarter-pixel precision while keeping
# the saved brush representation compact.
number_runs = int(np.count_nonzero(keys[:, 1:] != keys[:, :-1])) + H
if number_runs + H + 16 <= 99000:
    for y in range(H):
        row = keys[y]
        bounds = np.concatenate((
            np.array([0], dtype=np.int32),
            np.flatnonzero(row[1:] != row[:-1]) + 1,
            np.array([W], dtype=np.int32)))
        for k in range(len(bounds) - 1):
            left = int(bounds[k])
            right = int(bounds[k + 1])
            if int(row[left]) == zero_key:
                continue
            color = flow_color(float(qu[y, left]) / 4.0,
                               float(qv[y, left]) / 4.0)
            canvas.stroke([(left, y), (max(left + 0.01, right - 1), y)],
                          color, width=1, opacity=1)
else:
    # A bounded representation for unusually large or highly varied inputs.
    block = max(2, int(math.ceil(math.sqrt(W * H / 45000.0))))
    for top in range(0, H, block):
        bottom = min(H, top + block)
        for left in range(0, W, block):
            right = min(W, left + block)
            fu = float(np.median(u[top:bottom, left:right]))
            fv = float(np.median(v[top:bottom, left:right]))
            color = flow_color(fu, fv)
            cy = (top + bottom - 1) * 0.5
            canvas.stroke([(left, cy), (max(left + 0.01, right - 1), cy)],
                          color, width=bottom - top, opacity=1)
