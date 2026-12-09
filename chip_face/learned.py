"""Learned viseme model (the trainable layer).

A small temporal network over stacked phonetic features:
  input  : 9 features x 11 frames (+-50 ms context), standardized
  hidden : 2 x 96 units, tanh
  output : 15 viseme posteriors (softmax)
Pure numpy (train + infer), ~20k parameters, < 0.2 ms per 10 ms frame on CPU.

Labels are free: Piper's phoneme alignments for the production voice
(en_US-joe-medium) give exact per-sample phoneme identity, so the model is
trained on unlimited speech in the exact voice it will hear in production.
On this dev box it is trained against espeak-ng phoneme events instead
(bench/train_visemes.py) to prove the pipeline end to end.
"""
from __future__ import annotations
import numpy as np
from .visemes import NV

CTX = 5


def stack(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0)
    f1, f2 = X[:, 6:7], X[:, 7:8]
    X = np.concatenate([X[:, :6], np.log1p(f1) / 7, np.log1p(f2) / 8, X[:, 8:9],
                        (f1 > 0).astype(np.float32)], axis=1)
    X[:, 0] = X[:, 0] / 20
    X[:, 5] = X[:, 5] / 4000
    pad = np.pad(X, ((CTX, CTX), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, (2 * CTX + 1, X.shape[1])).reshape(len(X), -1)


class LearnedVisemeModel:
    def __init__(self, n_in: int | None = None, hidden: int = 96, seed: int = 0):
        self.params: dict[str, np.ndarray] = {}
        self.hidden = hidden
        self.seed = seed
        if n_in:
            self._init(n_in)

    def _init(self, n_in):
        r = np.random.default_rng(self.seed)
        h = self.hidden
        self.params = {
            "W1": r.normal(0, 1 / np.sqrt(n_in), (n_in, h)).astype(np.float32), "b1": np.zeros(h, np.float32),
            "W2": r.normal(0, 1 / np.sqrt(h), (h, h)).astype(np.float32), "b2": np.zeros(h, np.float32),
            "W3": r.normal(0, 1 / np.sqrt(h), (h, NV)).astype(np.float32), "b3": np.zeros(NV, np.float32),
            "mu": np.zeros(n_in, np.float32), "sd": np.ones(n_in, np.float32),
        }

    def _forward(self, Z):
        p = self.params
        h1 = np.tanh(Z @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        lo = h2 @ p["W3"] + p["b3"]
        lo -= lo.max(axis=1, keepdims=True)
        e = np.exp(lo)
        return h1, h2, e / e.sum(axis=1, keepdims=True)

    def posteriors(self, feats: np.ndarray) -> np.ndarray:
        if len(feats) == 0:
            return np.zeros((0, NV), np.float32)
        Z = (stack(feats) - self.params["mu"]) / self.params["sd"]
        return self._forward(Z)[2].astype(np.float32)

    def fit(self, feats_list, labels_list, epochs: int = 40, lr: float = 2e-3, batch: int = 256,
            class_weight: np.ndarray | None = None, log=print):
        Xs = np.concatenate([stack(f) for f in feats_list])
        Y = np.concatenate(labels_list).astype(np.int64)
        if not self.params:
            self._init(Xs.shape[1])
        self.params["mu"] = Xs.mean(0)
        self.params["sd"] = Xs.std(0) + 1e-4
        Z = (Xs - self.params["mu"]) / self.params["sd"]
        cw = np.ones(NV, np.float32) if class_weight is None else class_weight.astype(np.float32)
        keys = ["W1", "b1", "W2", "b2", "W3", "b3"]
        m = {k: np.zeros_like(self.params[k]) for k in keys}
        v = {k: np.zeros_like(self.params[k]) for k in keys}
        r = np.random.default_rng(self.seed)
        step = 0
        for ep in range(epochs):
            idx = r.permutation(len(Z))
            tot = 0.0
            for s in range(0, len(Z), batch):
                b = idx[s:s + batch]
                z, y = Z[b] + r.normal(0, 0.05, Z[b].shape).astype(np.float32), Y[b]
                h1, h2, pr = self._forward(z)
                w = cw[y][:, None]
                tot += float(-(np.log(pr[np.arange(len(y)), y] + 1e-9) * w[:, 0]).sum())
                d3 = pr.copy()
                d3[np.arange(len(y)), y] -= 1
                d3 *= w / len(y)
                g = {"W3": h2.T @ d3, "b3": d3.sum(0)}
                d2 = (d3 @ self.params["W3"].T) * (1 - h2 ** 2)
                g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
                d1 = (d2 @ self.params["W2"].T) * (1 - h1 ** 2)
                g["W1"], g["b1"] = z.T @ d1, d1.sum(0)
                step += 1
                for k in keys:
                    gk = g[k] + (1e-4 * self.params[k] if k.startswith("W") else 0)
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v[k] = 0.999 * v[k] + 0.001 * gk * gk
                    mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                    self.params[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
            if log and (ep % 10 == 9 or ep == epochs - 1):
                log(f"epoch {ep + 1}: loss {tot / len(Z):.3f}")
        return self

    def save(self, path: str) -> None:
        np.savez_compressed(path, hidden=self.hidden, **self.params)

    @classmethod
    def load(cls, path: str) -> "LearnedVisemeModel":
        d = np.load(path)
        m = cls(hidden=int(d["hidden"]))
        m.params = {k: d[k] for k in d.files if k != "hidden"}
        return m
