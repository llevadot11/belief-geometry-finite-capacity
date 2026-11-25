"""Edge-emitting hidden Markov models (HMMs) used as data-generating processes.

Convention
----------
An HMM with hidden states ``S = {0..n-1}`` and alphabet ``A = {0..V-1}`` is given by
labelled transition matrices ``T[a]`` (shape ``(n, n)``) with

    T[a, i, j] = P(emit symbol a, move to state j | current state i).

Summing over symbols gives the hidden-state transition matrix ``T = sum_a T[a]``,
which must be row-stochastic. The probability of a word ``w = a_1 ... a_L``
starting from a state distribution ``eta`` (row vector) is

    P(w) = eta @ T[a_1] @ ... @ T[a_L] @ 1.

This is the convention of Shai et al. (2024) and of the computational-mechanics
literature (Riechers, Crutchfield, Marzen).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

__all__ = ["HMM", "mess3", "rrxor"]


@dataclass(frozen=True)
class HMM:
    """A finite, edge-emitting hidden Markov model."""

    T: np.ndarray
    name: str = "hmm"
    alphabet: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        T = np.asarray(self.T, dtype=np.float64)
        if T.ndim != 3 or T.shape[1] != T.shape[2]:
            raise ValueError(f"T must have shape (V, n, n); got {T.shape}")
        if np.any(T < -1e-12):
            raise ValueError("Transition probabilities must be non-negative.")
        row_sums = T.sum(axis=(0, 2))
        if not np.allclose(row_sums, 1.0, atol=1e-9):
            raise ValueError(f"sum_a T[a] must be row-stochastic; row sums = {row_sums}")
        object.__setattr__(self, "T", T)
        if not self.alphabet:
            object.__setattr__(self, "alphabet", tuple(str(a) for a in range(T.shape[0])))
        if len(self.alphabet) != T.shape[0]:
            raise ValueError("alphabet length must equal the number of symbols")

    # basics
    @property
    def vocab_size(self) -> int:
        return self.T.shape[0]

    @property
    def n_states(self) -> int:
        return self.T.shape[1]

    @cached_property
    def transition(self) -> np.ndarray:
        """Hidden-state transition matrix ``T = sum_a T[a]``."""
        return self.T.sum(axis=0)

    @cached_property
    def stationary(self) -> np.ndarray:
        """Stationary distribution ``pi`` with ``pi T = pi`` (assumes a unique one)."""
        n = self.n_states
        # Solve pi (T - I) = 0 together with sum(pi) = 1 in the least-squares sense.
        A = np.vstack([(self.transition - np.eye(n)).T, np.ones((1, n))])
        b = np.zeros(n + 1)
        b[-1] = 1.0
        pi, *_ = np.linalg.lstsq(A, b, rcond=None)
        pi = np.clip(pi, 0.0, None)
        return pi / pi.sum()

    # probabilities
    def word_prob(self, word: np.ndarray | list[int], init: np.ndarray | None = None) -> float:
        """Exact probability of a word under the process started from ``init`` (default: stationary)."""
        v = self.stationary if init is None else np.asarray(init, dtype=np.float64)
        for a in word:
            v = v @ self.T[a]
        return float(v.sum())

    # sampling
    def sample(
        self,
        n_seqs: int,
        length: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample ``n_seqs`` token sequences of a given length (vectorised).

        The initial hidden state is drawn from the stationary distribution, so the
        sampled sequences are draws from the stationary process.
        """
        V, n = self.vocab_size, self.n_states
        # For each current state i, a categorical over the V*n (symbol, next-state) pairs.
        joint = self.T.transpose(1, 0, 2).reshape(n, V * n)
        cdf = np.cumsum(joint, axis=1)
        cdf[:, -1] = 1.0  # guard against round-off

        states = rng.choice(n, size=n_seqs, p=self.stationary)
        tokens = np.empty((n_seqs, length), dtype=np.int64)
        for t in range(length):
            u = rng.random(n_seqs)
            idx = (u[:, None] > cdf[states]).sum(axis=1)
            tokens[:, t] = idx // n
            states = idx % n
        return tokens


# 
# Concrete processes
# 

def mess3(x: float = 0.05, alpha: float = 0.85) -> HMM:
    """The Mess3 process (Marzen & Crutchfield, 2017).

    Three hidden states and three symbols {A, B, C}. With ``beta = (1 - alpha)/2``
    and ``y = 1 - 2x``,

        T[a, i, j] = (alpha if j == a else beta) * (y if i == j else x).

    The emitted symbol "points at" the next hidden state with probability weight
    ``alpha``; ``x`` controls how often the hidden state switches. The defaults
    ``x = 0.05, alpha = 0.85`` reproduce the matrices in Appendix A.3 of
    Shai et al. (2024) exactly (e.g. ``T[A, 0, 0] = 0.765``).
    """
    if not (0.0 <= x <= 0.5 and 0.0 <= alpha <= 1.0):
        raise ValueError("need 0 <= x <= 1/2 and 0 <= alpha <= 1")
    beta = (1.0 - alpha) / 2.0
    y = 1.0 - 2.0 * x
    emit = np.full((3, 3), beta) + np.eye(3) * (alpha - beta)  # emit[a, j]
    move = np.full((3, 3), x) + np.eye(3) * (y - x)  # move[i, j]
    T = emit[:, None, :] * move[None, :, :]
    return HMM(T=T, name=f"mess3(x={x:g},alpha={alpha:g})", alphabet=("A", "B", "C"))


def rrxor() -> HMM:
    """Random-Random-XOR process: two fair random bits followed by their XOR.

    Five hidden states, binary alphabet. Matrices copied from Appendix A.3 of
    Shai et al. (2024). Its mixed-state presentation has 36 belief states.
    """
    T0 = np.zeros((5, 5))
    T1 = np.zeros((5, 5))
    T0[0, 1] = 0.5
    T1[0, 2] = 0.5
    T0[1, 4] = 0.5
    T1[1, 3] = 0.5
    T0[2, 3] = 0.5
    T1[2, 4] = 0.5
    T1[3, 0] = 1.0
    T0[4, 0] = 1.0
    return HMM(T=np.stack([T0, T1]), name="rrxor", alphabet=("0", "1"))
