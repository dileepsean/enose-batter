"""
Small 1D convolutional network for a sensor fingerprint.

The input is one settled reading, arranged as a sequence of 10 numbers
(see ml/features.py). Two convolution layers mix neighbouring channels,
a global average pools them, and a linear layer produces four class scores.

NumPy only, so the notebook runs without a GPU library. This is a real
trained network, sized for a few hundred simulated rows. It is not a
deep model and it is not trained on laboratory data.
"""

from __future__ import annotations

import numpy as np

CLASSES = 4


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class CNN1D:
    def __init__(self, n_features, n_classes=CLASSES, filters=12, kernel=3, seed=42, l2=1e-4):
        self.n_features = n_features
        self.n_classes = n_classes
        self.filters = filters
        self.kernel = kernel
        self.l2 = l2
        rng = np.random.default_rng(seed)
        # He initialisation for ReLU layers.
        scale1 = np.sqrt(2.0 / kernel)
        scale2 = np.sqrt(2.0 / (filters * kernel))
        self.w1 = rng.normal(0.0, scale1, size=(filters, 1, kernel))
        self.b1 = np.zeros(filters)
        self.w2 = rng.normal(0.0, scale2, size=(filters, filters, kernel))
        self.b2 = np.zeros(filters)
        self.w3 = rng.normal(0.0, np.sqrt(2.0 / filters), size=(filters, n_classes))
        self.b3 = np.zeros(n_classes)
        self._adam = {
            name: {"m": np.zeros_like(value), "v": np.zeros_like(value)}
            for name, value in self._params().items()
        }
        self._step = 0

    def _params(self):
        return {
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "w3": self.w3,
            "b3": self.b3,
        }

    def forward(self, x_features):
        """x_features: (N, F) standardised features. Returns probabilities and a cache."""
        x = x_features.astype(float)[:, None, :]  # (N, 1, F)
        h1, cache1 = _conv_forward(x, self.w1, self.b1)
        a1, mask1 = _relu(h1)
        h2, cache2 = _conv_forward(a1, self.w2, self.b2)
        a2, mask2 = _relu(h2)
        pooled = a2.mean(axis=2)
        logits = pooled @ self.w3 + self.b3
        probs = _softmax(logits)
        cache = {
            "x": x,
            "cache1": cache1,
            "mask1": mask1,
            "a1": a1,
            "cache2": cache2,
            "mask2": mask2,
            "a2": a2,
            "pooled": pooled,
            "probs": probs,
        }
        return probs, cache

    def loss_and_grad(self, x_features, y, class_weight):
        probs, cache = self.forward(x_features)
        n = len(y)
        weights = class_weight[y]
        weights = weights / weights.mean()
        # Weighted cross-entropy.
        picked = probs[np.arange(n), y]
        loss = -np.mean(weights * np.log(np.clip(picked, 1e-12, 1.0)))
        loss += 0.5 * self.l2 * (
            np.sum(self.w1 ** 2) + np.sum(self.w2 ** 2) + np.sum(self.w3 ** 2)
        )

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits *= weights[:, None] / n

        grads = {}
        grads["w3"] = cache["pooled"].T @ dlogits + self.l2 * self.w3
        grads["b3"] = dlogits.sum(axis=0)
        dpooled = dlogits @ self.w3.T
        da2 = np.repeat(dpooled[:, :, None], cache["a2"].shape[2], axis=2)
        da2 /= cache["a2"].shape[2]
        dh2 = da2 * cache["mask2"]
        da1, grads["w2"], grads["b2"] = _conv_backward(dh2, cache["cache2"])
        grads["w2"] += self.l2 * self.w2
        dh1 = da1 * cache["mask1"]
        _, grads["w1"], grads["b1"] = _conv_backward(dh1, cache["cache1"])
        grads["w1"] += self.l2 * self.w1
        return float(loss), grads, probs

    def _adam_update(self, grads, learning_rate):
        self._step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name, param in self._params().items():
            state = self._adam[name]
            grad = grads[name]
            state["m"] = beta1 * state["m"] + (1.0 - beta1) * grad
            state["v"] = beta2 * state["v"] + (1.0 - beta2) * (grad * grad)
            mhat = state["m"] / (1.0 - beta1 ** self._step)
            vhat = state["v"] / (1.0 - beta2 ** self._step)
            param -= learning_rate * mhat / (np.sqrt(vhat) + eps)

    def fit(self, x_train, y_train, epochs=50, batch_size=64, learning_rate=0.01, seed=42):
        rng = np.random.default_rng(seed)
        counts = np.bincount(y_train, minlength=self.n_classes).astype(float)
        counts[counts == 0] = 1.0
        class_weight = counts.sum() / (self.n_classes * counts)
        n = len(y_train)
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                batch = order[start : start + batch_size]
                _, grads, _ = self.loss_and_grad(x_train[batch], y_train[batch], class_weight)
                self._adam_update(grads, learning_rate)
        return self

    def predict_proba(self, x_features):
        probs, _ = self.forward(x_features)
        return probs

    def predict(self, x_features):
        return self.predict_proba(x_features).argmax(axis=1)


def _conv_forward(x, weight, bias):
    """Valid conv. x (N, C, L), weight (F, C, K), bias (F,)."""
    n, channels, length = x.shape
    filters, _, kernel = weight.shape
    out_len = length - kernel + 1
    windows = np.stack([x[:, :, i : i + out_len] for i in range(kernel)], axis=3)
    y = np.einsum("nclk,fck->nfl", windows, weight) + bias[None, :, None]
    return y, (x, weight, windows)


def _conv_backward(dy, cache):
    x, weight, windows = cache
    dw = np.einsum("nfl,nclk->fck", dy, windows)
    db = dy.sum(axis=(0, 2))
    dx = np.zeros_like(x)
    kernel = weight.shape[2]
    for k in range(kernel):
        out_len = dy.shape[2]
        dx[:, :, k : k + out_len] += np.einsum("nfl,fc->ncl", dy, weight[:, :, k])
    return dx, dw, db


def _relu(x):
    mask = (x > 0).astype(x.dtype)
    return x * mask, mask


def gradient_check(seed=0):
    """Finite-difference check on one batch. Used by the unit test, not training."""
    rng = np.random.default_rng(seed)
    model = CNN1D(n_features=10, filters=4, kernel=3, seed=seed, l2=0.0)
    x = rng.normal(size=(5, 10))
    y = rng.integers(0, 4, size=5)
    weight = np.ones(4)
    _, grads, _ = model.loss_and_grad(x, y, weight)
    eps = 1e-5
    # Check a handful of weights in the first kernel and the final layer.
    probes = [("w1", (0, 0, 1)), ("w2", (1, 0, 2)), ("w3", (2, 3)), ("b3", (1,))]
    for name, index in probes:
        param = getattr(model, name)
        original = param[index]
        param[index] = original + eps
        loss_plus, _, _ = model.loss_and_grad(x, y, weight)
        param[index] = original - eps
        loss_minus, _, _ = model.loss_and_grad(x, y, weight)
        param[index] = original
        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = grads[name][index]
        if abs(numeric - analytic) > 1e-5 * max(1.0, abs(numeric)):
            raise AssertionError(f"Gradient mismatch on {name}{index}: numeric {numeric}, analytic {analytic}")
    return True


if __name__ == "__main__":
    gradient_check()
    print("1D-CNN gradient check passed")
