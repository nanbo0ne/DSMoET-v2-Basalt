"""Derive the W2.25 dictionary locally from a deterministic Preview sample."""

import numpy as np
from format_v2 import ensure


def magnitude_pairs(sample):
    mag = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    y = mag[np.hstack((sample[:, 1:] & 7, (sample[:, 1:] >> 4) & 7))]
    z = y.sum(1)
    ss = np.maximum(1e-20, (y * y).sum(1))
    best = np.full(len(y), 1e10, np.float32)
    lo = np.zeros_like(best)
    hi = np.zeros_like(best)
    for boundary in range(7):
        mask = y <= mag[boundary]
        n = mask.sum(1)
        s = (y * mask).sum(1)
        low = s / np.maximum(1, n)
        high = (z - s) / np.maximum(1, 32 - n)
        err = ss - (low * s + high * (z - s))
        pick = err < best
        best[pick] = err[pick]
        lo[pick] = low[pick]
        hi[pick] = high[pick]
    scale = np.exp2(sample[:, 0].astype("f4") - 120)
    return lo * scale, hi * scale


def generate(read_blocks):
    # 15 layers, three matrices, 8192 groups per matrix. No sample is exported.
    sample = np.concatenate(
        [
            read_blocks(layer, (layer * 29 + w * 71) % 256, w, 8192)
            for layer in range(0, 43, 3)
            for w in (1, 3, 2)
        ]
    )
    ensure(sample.shape == (368640, 17), "Wrong sample geometry")
    lo, hi = magnitude_pairs(sample)
    ok = (hi > 0) & (hi > lo)
    ratio = lo[ok] / hi[ok]
    power = np.log2(hi[ok])
    hist, x, y = np.histogram2d(power, ratio, bins=(150, 100), range=((-2, 5), (0, 0.75)))
    p, t = np.where(hist > 0)
    feat = np.stack([(x[p] + x[p + 1]) * 0.5, (y[t] + y[t + 1]) * 0.5], axis=1)
    feat[:, 1] *= 3.0
    rng = np.random.default_rng(177)
    weights = hist[p, t] ** 0.55
    points = list(feat[rng.choice(len(feat), 244, replace=False, p=weights / weights.sum())])
    # Lloyd iterations in log-magnitude/ratio space.
    for _ in range(25):
        d = np.sum((feat[:, None, :] - np.array(points)[None, :, :]) ** 2, axis=2)
        rank = d.argmin(1)
        for i in range(len(points)):
            hit = rank == i
            if hit.any():
                points[i] = np.average(feat[hit], axis=0, weights=weights[hit])
    points.extend([(e, 0.90) for e in (-4, -3, -2, -1, 0, 1, 3.4, 4.0, 4.5, 5.0, 6.0, 7.0)])
    points = np.array(points)
    high = np.exp2(points[:, 0])
    low = high * points[:, 1] / 3
    qlo = np.rint(low / high * 127).astype("i1")
    qhi = np.full_like(qlo, 127)
    q = np.stack([qlo, qhi, -qlo, -qhi], axis=1).copy().view("<u4").ravel()
    sc = (high / (128.0 * 127.0)).astype("<f4")
    low = high * qlo / 127
    index = np.zeros((8, 64, 64), "u1")
    for e in range(8):
        scale = 2.0 ** (e + 117 - 120)
        ml = (np.arange(64)[:, None, None] / 16) * scale
        mh = (np.arange(64)[None, :, None] / 8) * scale
        index[e] = np.argmin((ml - low) ** 2 * 2.4 + (mh - high) ** 2, axis=-1)
    limits = ((low + high) / 256).astype("<f4")
    return b"".join(t.tobytes() for t in (index, q, sc, limits))
