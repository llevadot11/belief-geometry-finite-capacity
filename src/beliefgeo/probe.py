"""Linear probes from residual-stream activations to belief states.

We fit an affine map ``b ~ W a + c`` (Shai et al., Sec. 2.3) by *weighted* least
squares, weighting every (sequence, position) pair by the true probability of its
sequence. Minimising the weighted squared error is minimising the expected squared
error under the data distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import Transformer

__all__ = ["AffineProbe", "residual_activations", "fit_probe", "probe_metrics", "shuffle_control", "cross_validate",
           "context_ids"]


@torch.no_grad()
def residual_activations(model: Transformer, tokens: np.ndarray, layers: list[int] | None = None,
                         batch: int = 8192) -> dict[int, np.ndarray]:
    """Residual stream at the requested layers, each of shape ``(N, L, d_model)``.

    Layer ``0`` is the embedding; layer ``l`` is the stream after block ``l``. The
    last layer (``n_layers``) is the final stream *before* the final LayerNorm.
    """
    model.eval()
    n_layers = model.cfg.n_layers
    layers = list(range(n_layers + 1)) if layers is None else layers
    outs: dict[int, list[np.ndarray]] = {l: [] for l in layers}
    tok = torch.as_tensor(tokens)
    for i in range(0, len(tok), batch):
        _, res = model(tok[i : i + batch], return_residuals=True)
        for l in layers:
            outs[l].append(res[l].numpy())
    return {l: np.concatenate(v) for l, v in outs.items()}


@dataclass
class AffineProbe:
    W: np.ndarray  # (d, S)
    c: np.ndarray  # (S,)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.c


def fit_probe(X: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None, ridge: float = 1e-8) -> AffineProbe:
    """Weighted affine least squares via the normal equations (d is small)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    w = np.ones(len(X)) if w is None else np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    mx, my = w @ X, w @ Y
    Xc, Yc = X - mx, Y - my
    A = (Xc * w[:, None]).T @ Xc
    A += ridge * np.trace(A) / len(A) * np.eye(len(A))
    W = np.linalg.solve(A, (Xc * w[:, None]).T @ Yc)
    return AffineProbe(W=W, c=my - mx @ W)


def probe_metrics(pred: np.ndarray, Y: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    """Weighted MSE (per coordinate), RMS distance, and R^2."""
    w = np.ones(len(Y)) if w is None else np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    sq = ((pred - Y) ** 2).sum(axis=1)
    sst = ((Y - w @ Y) ** 2).sum(axis=1)
    return {
        "mse": float(w @ sq / Y.shape[1]),
        "rmse_dist": float(np.sqrt(w @ sq)),
        "r2": float(1.0 - (w @ sq) / (w @ sst)),
    }


def context_ids(tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    """A unique integer id for every (sequence, position) *context* = prefix ``tokens[:t+1]``.

    The activation at position t depends only on this prefix, so two points with the
    same id have identical activations and beliefs. Shape ``(N * L,)``, row-major.
    """
    N, L = tokens.shape
    codes = np.zeros((N, L), dtype=np.int64)
    acc = np.zeros(N, dtype=np.int64)
    for t in range(L):
        acc = acc * vocab_size + tokens[:, t]
        codes[:, t] = acc * L + t  # include t so prefixes of different length never collide
    return codes.reshape(-1)


def cross_validate(X, Y, w, groups, train_frac: float = 0.2, n_repeats: int = 10, seed: int = 0, contexts=None):
    """Fit on a random ``train_frac`` of the *sequences*, evaluate on the rest (as in the paper).

    If ``contexts`` (see :func:`context_ids`) is given, evaluation uses only points whose
    context never occurs in the training set. Without this, short prefixes shared by
    training and test sequences leak (identical activation and target on both sides).
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    res = []
    for _ in range(n_repeats):
        train_ids = rng.choice(uniq, size=int(train_frac * len(uniq)), replace=False)
        mask = np.isin(groups, train_ids)
        test = ~mask
        if contexts is not None:
            test &= ~np.isin(contexts, contexts[mask])
        probe = fit_probe(X[mask], Y[mask], w[mask])
        res.append(probe_metrics(probe.predict(X[test]), Y[test], w[test]) | {"n_test_points": int(test.sum())})
    return {k: (float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))) for k in res[0]}


def shuffle_control(X, Y, w, n_repeats: int = 10, seed: int = 0):
    """Refit after randomly permuting which belief goes with which activation.

    If the geometry were an artefact of fitting a flexible map, the shuffled probe
    would still reproduce the fractal. Instead it collapses towards the mean belief.
    Returns the metrics (mean, std) and the predictions of the last repeat.
    """
    rng = np.random.default_rng(seed)
    res, pred = [], None
    for _ in range(n_repeats):
        perm = rng.permutation(len(Y))
        probe = fit_probe(X, Y[perm], w)
        pred = probe.predict(X)
        res.append(probe_metrics(pred, Y[perm], w))
    summary = {k: (float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))) for k in res[0]}
    return summary, pred
