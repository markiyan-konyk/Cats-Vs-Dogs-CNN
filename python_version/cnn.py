import numpy as np


def conv2d_forward(X, W, b, stride=1, pad=1):
    N, H, Win, C_in = X.shape
    kh, kw, _, C_out = W.shape
    H_out = (H + 2 * pad - kh) // stride + 1
    W_out = (Win + 2 * pad - kw) // stride + 1

    Xp = np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else X

    out = np.zeros((N, H_out, W_out, C_out), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            x_slice = Xp[:,
                         i:i + stride * H_out:stride,
                         j:j + stride * W_out:stride,
                         :]
            out += np.tensordot(x_slice, W[i, j], axes=([3], [0]))
    out += b
    return out


def conv2d_backward(dout, X, W, stride=1, pad=1):
    N, H, Win, C_in = X.shape
    kh, kw, _, C_out = W.shape
    H_out, W_out = dout.shape[1], dout.shape[2]

    Xp = np.pad(X, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad else X
    dXp = np.zeros_like(Xp)
    dW = np.zeros_like(W)

    for i in range(kh):
        for j in range(kw):
            x_slice = Xp[:,
                         i:i + stride * H_out:stride,
                         j:j + stride * W_out:stride,
                         :]
            dW[i, j] = np.tensordot(x_slice, dout, axes=([0, 1, 2], [0, 1, 2]))
            dXp[:,
                i:i + stride * H_out:stride,
                j:j + stride * W_out:stride,
                :] += np.tensordot(dout, W[i, j], axes=([3], [1]))

    db = dout.sum(axis=(0, 1, 2))
    dX = dXp[:, pad:-pad, pad:-pad, :] if pad else dXp
    return dX, dW, db


def maxpool2d_forward(X, size=2):
    N, H, W_in, C = X.shape
    Hp, Wp = H // size, W_in // size
    blocks = X.reshape(N, Hp, size, Wp, size, C)
    out = blocks.max(axis=(2, 4))
    mask = (blocks == out[:, :, None, :, None, :])
    return out, mask


def maxpool2d_backward(dout, mask):
    N, Hp, s1, Wp, s2, C = mask.shape
    dX = mask * dout[:, :, None, :, None, :]
    return dX.reshape(N, Hp * s1, Wp * s2, C)


class CNN:
    def __init__(self, in_shape=(128, 128, 3), n_classes=2,
                 conv_channels=(16, 32, 64), seed=0):
        self.in_shape = in_shape
        self.n_classes = n_classes
        self.conv_channels = tuple(conv_channels)

        rng = np.random.default_rng(seed)
        self.params = {}
        self.grads = {}
        self.velocity = {}
        self.cache = {}

        prev_c = in_shape[2]
        for i, c_out in enumerate(self.conv_channels, start=1):
            scale = np.sqrt(2.0 / (3 * 3 * prev_c)).astype(np.float32)
            self.params[f"W{i}"] = (
                rng.standard_normal((3, 3, prev_c, c_out)).astype(np.float32) * scale
            )
            self.params[f"b{i}"] = np.zeros(c_out, dtype=np.float32)
            prev_c = c_out

        self._n_stages = len(self.conv_channels)
        self._gap_channels = prev_c
        scale = np.sqrt(1.0 / prev_c).astype(np.float32)
        self.params["W_out"] = (
            rng.standard_normal((prev_c, n_classes)).astype(np.float32) * scale
        )
        self.params["b_out"] = np.zeros(n_classes, dtype=np.float32)

        for k, v in self.params.items():
            self.velocity[k] = np.zeros_like(v)

    def forward(self, X):
        if X.dtype != np.float32:
            X = X.astype(np.float32)
        self.cache.clear()

        a = X
        n_stages = self._n_stages
        for i in range(1, n_stages + 1):
            self.cache[f"conv_in{i}"] = a
            z = conv2d_forward(a, self.params[f"W{i}"], self.params[f"b{i}"])
            self.cache[f"z{i}"] = z
            a_relu = np.maximum(z, 0.0, dtype=np.float32)
            if i < n_stages:
                a, mask = maxpool2d_forward(a_relu)
                self.cache[f"mask{i}"] = mask
            else:
                a = a_relu

        self.cache["gap_in_shape"] = a.shape
        gap = a.mean(axis=(1, 2)).astype(np.float32)
        self.cache["gap"] = gap

        return gap @ self.params["W_out"] + self.params["b_out"]

    @staticmethod
    def loss(logits, y):
        # Shift by per-row max so exp doesn't blow up.
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        N = logits.shape[0]
        loss = float(-np.log(probs[np.arange(N), y] + 1e-12).mean())
        return loss, probs

    def backward(self, probs, y):
        N = probs.shape[0]

        # Fused softmax + CE: dL/dlogits = (probs - onehot) / N.
        dlogits = probs.copy()
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N
        dlogits = dlogits.astype(np.float32)

        gap = self.cache["gap"]
        self.grads["W_out"] = gap.T @ dlogits
        self.grads["b_out"] = dlogits.sum(axis=0)
        d_gap = dlogits @ self.params["W_out"].T

        # GAP backward: every spatial position gets an equal share of d_gap.
        _, H, W, C = self.cache["gap_in_shape"]
        d_next = np.broadcast_to(
            d_gap[:, None, None, :] / np.float32(H * W),
            (N, H, W, C),
        ).astype(np.float32, copy=True)

        for i in reversed(range(1, self._n_stages + 1)):
            if i < self._n_stages:
                d_relu = maxpool2d_backward(d_next, self.cache[f"mask{i}"])
            else:
                d_relu = d_next
            dz = d_relu * (self.cache[f"z{i}"] > 0)
            dX, dW, db = conv2d_backward(dz, self.cache[f"conv_in{i}"], self.params[f"W{i}"])
            self.grads[f"W{i}"] = dW
            self.grads[f"b{i}"] = db
            d_next = dX

    def step(self, lr, momentum=0.9):
        for k, p in self.params.items():
            self.velocity[k] = momentum * self.velocity[k] - lr * self.grads[k]
            p += self.velocity[k]

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def num_params(self):
        return sum(p.size for p in self.params.values())
