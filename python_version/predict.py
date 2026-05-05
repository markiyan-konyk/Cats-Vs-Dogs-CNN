from pathlib import Path

import numpy as np
from PIL import Image

from cnn import CNN


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.npz"
LABELS = {0: "cat", 1: "dog"}


def load_model(path):
    data = np.load(path)
    model = CNN(
        in_shape=tuple(int(v) for v in data["in_shape"]),
        n_classes=int(data["n_classes"]),
        conv_channels=tuple(int(v) for v in data["conv_channels"]),
    )
    for k in list(model.params.keys()):
        model.params[k] = data[k].astype(np.float32)
    return model


def _resize_weights_1d(in_n, out_n):
    s = in_n / out_n
    W = np.zeros((out_n, in_n), dtype=np.float32)
    for i in range(out_n):
        lo = i * s
        hi = lo + s
        k0 = int(np.floor(lo))
        k1 = min(in_n, int(np.ceil(hi)))
        for k in range(k0, k1):
            w = min(k + 1, hi) - max(k, lo)
            if w > 0:
                W[i, k] = w
    W /= W.sum(axis=1, keepdims=True)
    return W


def resize_area_rgb(img, out_h, out_w):
    ih, iw = img.shape[:2]
    Wx = _resize_weights_1d(iw, out_w)
    Wy = _resize_weights_1d(ih, out_h)

    arr = img.astype(np.float32)
    tmp = np.tensordot(arr, Wx, axes=([1], [1])).transpose(0, 2, 1)
    out = np.tensordot(Wy, tmp, axes=([1], [0]))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def preprocess(path, out_size):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)

    H, W = arr.shape[:2]
    M = max(H, W)
    canvas = np.zeros((M, M, 3), dtype=np.uint8)
    off_y = (M - H) // 2
    off_x = (M - W) // 2
    canvas[off_y:off_y + H, off_x:off_x + W, :] = arr

    resized = resize_area_rgb(canvas, out_size, out_size)
    return (resized.astype(np.float32) / np.float32(255.0))[None, ...]


def softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"trained model not found at {MODEL_PATH}. Run main.py first.")

    jpgs = sorted(
        p for p in HERE.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not jpgs:
        print(f"no .jpg files found in {HERE}")
        return

    print(f"loading model from {MODEL_PATH.name}...")
    model = load_model(MODEL_PATH)
    out_size = model.in_shape[0]

    for path in jpgs:
        x = preprocess(path, out_size)
        logits = model.forward(x)
        probs = softmax(logits)[0]
        cls = int(probs.argmax())
        print(f"{path.name}: {LABELS[cls]}  "
              f"(cat={probs[0]:.3f}  dog={probs[1]:.3f})")


if __name__ == "__main__":
    main()
