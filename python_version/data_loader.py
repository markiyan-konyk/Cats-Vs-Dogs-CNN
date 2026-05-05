import struct
from pathlib import Path

import numpy as np


_HEADER = struct.Struct("<III")


def load_class(path):
    path = Path(path)
    with path.open("rb") as f:
        n, size, channels = _HEADER.unpack(f.read(_HEADER.size))
        raw = f.read(n * size * size * channels)
    return np.frombuffer(raw, dtype=np.uint8).reshape(n, size, size, channels)


def load_dataset(cats_path, dogs_path, test_frac=0.2, seed=42):
    cats = load_class(cats_path)
    dogs = load_class(dogs_path)
    X = np.concatenate([cats, dogs], axis=0)
    y = np.concatenate([
        np.zeros(len(cats), dtype=np.int64),
        np.ones(len(dogs), dtype=np.int64),
    ])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    n_test = int(round(len(X) * test_frac))
    return (X[n_test:], y[n_test:]), (X[:n_test], y[:n_test])


def flip_horizontal(img):
    return img[:, ::-1, :]


def rotate(img, angle_deg):
    H, W = img.shape[:2]
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0

    ys, xs = np.indices((H, W), dtype=np.float32)
    yc, xc = ys - cy, xs - cx
    # Inverse map: ask each output pixel where it came from in the input.
    x_src = c * xc + s * yc + cx
    y_src = -s * xc + c * yc + cy

    x0 = np.floor(x_src).astype(np.int32)
    y0 = np.floor(y_src).astype(np.int32)
    x1, y1 = x0 + 1, y0 + 1
    wx = (x_src - x0)[..., None]
    wy = (y_src - y0)[..., None]

    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y1, 0, H - 1)

    Ia = img[y0c, x0c].astype(np.float32)
    Ib = img[y0c, x1c].astype(np.float32)
    Ic = img[y1c, x0c].astype(np.float32)
    Id = img[y1c, x1c].astype(np.float32)

    out = (Ia * (1 - wx) * (1 - wy)
         + Ib * wx       * (1 - wy)
         + Ic * (1 - wx) * wy
         + Id * wx       * wy)

    in_bounds = (
        (x_src >= 0) & (x_src <= W - 1) &
        (y_src >= 0) & (y_src <= H - 1)
    )[..., None]
    out = np.where(in_bounds, out, 0.0)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def augment(img, rng, flip_prob=0.5, rotate_prob=0.5, max_angle_deg=90.0):
    if rng.random() < flip_prob:
        img = flip_horizontal(img)
    if rng.random() < rotate_prob:
        img = rotate(img, rng.uniform(-max_angle_deg, max_angle_deg))
    return np.ascontiguousarray(img)


def augment_batch(X, rng, flip_prob=0.5, rotate_prob=0.5, max_angle_deg=90.0):
    out = np.empty_like(X)
    for i in range(len(X)):
        out[i] = augment(X[i], rng, flip_prob, rotate_prob, max_angle_deg)
    return out


def iterate_batches(X, y, batch_size, rng, shuffle=True, drop_last=False):
    n = len(X)
    order = rng.permutation(n) if shuffle else np.arange(n)
    end = n - (n % batch_size) if drop_last else n
    for start in range(0, end, batch_size):
        idx = order[start:start + batch_size]
        yield X[idx], y[idx]
