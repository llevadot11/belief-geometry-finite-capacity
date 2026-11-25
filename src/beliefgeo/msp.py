"""Bayesian belief states and the mixed-state presentation (MSP).

After observing a word ``w``, an ideal observer who knows the HMM holds a *belief*
(a.k.a. mixed state) over hidden states,

    eta_w = P(hidden state | w)  =  pi T[w_1] ... T[w_t] / (pi T[w_1] ... T[w_t] 1),

and updates it after each new symbol ``a`` with Bayes' rule

    eta_{wa} = eta_w T[a] / (eta_w T[a] 1),        P(a | w) = eta_w T[a] 1.

``eta_w`` is a sufficient statistic of the past for predicting the future, which
is why a good next-token predictor is expected to (implicitly) compute it.

Everything here is *exact*: for small alphabets and context lengths we enumerate
all ``V**L`` sequences together with their probabilities instead of sampling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .processes import HMM

__all__ = [
    "BeliefData",
    "all_sequences",
    "belief_update",
    "compute_beliefs",
    "exact_dataset",
    "optimal_loss_per_position",
    "msp_states",
]


def belief_update(eta: np.ndarray, T_a: np.ndarray) -> tuple[np.ndarray, float]:
    """One step of Bayesian filtering. Returns ``(new_belief, P(a | eta))``."""
    unnorm = eta @ T_a
    p = float(unnorm.sum())
    if p <= 0:
        raise ValueError("Symbol has zero probability under this belief.")
    return unnorm / p, p


def all_sequences(vocab_size: int, length: int) -> np.ndarray:
    """All ``vocab_size**length`` sequences in lexicographic order, shape ``(V**L, L)``.

    Row index ``k`` is the base-``V`` expansion of ``k`` (most significant digit first),
    so flipping the token at position ``p`` changes the index by a multiple of
    ``V**(L-1-p)``.
    """
    idx = np.arange(vocab_size**length)
    powers = vocab_size ** np.arange(length - 1, -1, -1)
    return (idx[:, None] // powers[None, :]) % vocab_size


@dataclass
class BeliefData:
    """Exact belief-state quantities for a batch of sequences.

    Attributes
    ----------
    tokens:      (N, L) int     input sequences
    beliefs:     (N, L, S)      belief after observing tokens[:, :t+1]
    next_probs:  (N, L, V)      P(next token | tokens[:, :t+1])
    seq_probs:   (N,)           probability of each full sequence
    """

    tokens: np.ndarray
    beliefs: np.ndarray
    next_probs: np.ndarray
    seq_probs: np.ndarray


def compute_beliefs(hmm: HMM, tokens: np.ndarray, init: np.ndarray | None = None) -> BeliefData:
    """Vectorised Bayesian filtering along every sequence in ``tokens``."""
    tokens = np.asarray(tokens)
    N, L = tokens.shape
    S, V = hmm.n_states, hmm.vocab_size
    eta = np.tile(hmm.stationary if init is None else init, (N, 1))
    beliefs = np.empty((N, L, S))
    next_probs = np.empty((N, L, V))
    log_p = np.zeros(N)
    for t in range(L):
        unnorm = np.einsum("ns,nsr->nr", eta, hmm.T[tokens[:, t]])
        p = unnorm.sum(axis=1)
        with np.errstate(divide="ignore"):
            log_p += np.log(p)
        safe = np.where(p > 0, p, 1.0)
        eta = unnorm / safe[:, None]
        beliefs[:, t] = eta
        # P(a | eta) = eta T[a] 1  for every symbol a
        next_probs[:, t] = np.einsum("ns,asr->na", eta, hmm.T)
    return BeliefData(tokens=tokens, beliefs=beliefs, next_probs=next_probs, seq_probs=np.exp(log_p))


def exact_dataset(hmm: HMM, length: int, drop_zero_prob: bool = True) -> BeliefData:
    """Enumerate every sequence of a given length with its exact beliefs and probability."""
    data = compute_beliefs(hmm, all_sequences(hmm.vocab_size, length))
    if drop_zero_prob:
        keep = data.seq_probs > 0
        data = BeliefData(
            tokens=data.tokens[keep],
            beliefs=data.beliefs[keep],
            next_probs=data.next_probs[keep],
            seq_probs=data.seq_probs[keep],
        )
    return data


def _entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=axis)


def optimal_loss_per_position(hmm: HMM, length: int) -> np.ndarray:
    """Bayes-optimal next-token cross-entropy (nats) at each context position.

    Entry ``t`` (0-indexed, ``t = 0..length-1``) is ``H(X_{t+1} | X_0..X_t)``, the
    lowest achievable expected loss when predicting token ``t+1`` from tokens
    ``0..t``. This is a hard lower bound for the transformer's per-position loss.
    """
    data = exact_dataset(hmm, length)
    w = data.seq_probs / data.seq_probs.sum()
    H = _entropy(data.next_probs)  # (N, L)
    return (w[:, None] * H).sum(axis=0)


def msp_states(hmm: HMM, max_depth: int, decimals: int = 10) -> np.ndarray:
    """Distinct belief states reachable in at most ``max_depth`` steps (incl. the prior).

    For non-unifilar processes such as Mess3 this grows like ``V**depth`` (the true
    MSP is infinite); for RRXOR it saturates at a finite number.
    """
    seen = {tuple(np.round(hmm.stationary, decimals))}
    frontier = [hmm.stationary]
    for _ in range(max_depth):
        nxt = []
        for eta in frontier:
            for a in range(hmm.vocab_size):
                unnorm = eta @ hmm.T[a]
                p = unnorm.sum()
                if p <= 0:
                    continue
                new = unnorm / p
                key = tuple(np.round(new, decimals))
                if key not in seen:
                    seen.add(key)
                    nxt.append(new)
        frontier = nxt
        if not frontier:
            break
    return np.array(sorted(seen))
