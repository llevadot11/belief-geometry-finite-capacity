"""Processes, exact Bayesian beliefs and the Bayes-optimal loss (src/beliefgeo/processes.py, msp.py)."""

import itertools

import numpy as np
import pytest

from beliefgeo.msp import (
    all_sequences,
    belief_update,
    compute_beliefs,
    exact_dataset,
    msp_states,
    optimal_loss_per_position,
)
from beliefgeo.processes import HMM, mess3, rrxor

# Matrices printed in Appendix A.3 of Shai et al. (2024).
PAPER_MESS3 = np.array(
    [
        [[0.765, 0.00375, 0.00375], [0.0425, 0.0675, 0.00375], [0.0425, 0.00375, 0.0675]],
        [[0.0675, 0.0425, 0.00375], [0.00375, 0.765, 0.00375], [0.00375, 0.0425, 0.0675]],
        [[0.0675, 0.00375, 0.0425], [0.00375, 0.0675, 0.0425], [0.00375, 0.00375, 0.765]],
    ]
)


def random_hmm(seed: int = 3) -> HMM:
    """A generic HMM with no symmetry: 4 states, 2 symbols."""
    T = np.random.default_rng(seed).random((2, 4, 4))
    T /= T.sum(axis=(0, 2))[None, :, None]
    return HMM(T=T)


def brute_joint(hmm: HMM, word) -> np.ndarray:
    """P(word, final hidden state), by summing over every hidden path."""
    out = np.zeros(hmm.n_states)
    for path in itertools.product(range(hmm.n_states), repeat=len(word) + 1):
        p = hmm.stationary[path[0]]
        for t, a in enumerate(word):
            p *= hmm.T[a, path[t], path[t + 1]]
        out[path[-1]] += p
    return out


# ----- processes -----

def test_mess3_matches_paper():
    np.testing.assert_allclose(mess3(0.05, 0.85).T, PAPER_MESS3, atol=1e-12)


@pytest.mark.parametrize("hmm", [mess3(), mess3(0.15, 0.6), rrxor(), random_hmm()])
def test_stationary_and_normalisation(hmm):
    pi = hmm.stationary
    np.testing.assert_allclose(pi @ hmm.transition, pi, atol=1e-12)
    total = sum(hmm.word_prob(w) for w in itertools.product(range(hmm.vocab_size), repeat=4))
    assert total == pytest.approx(1.0, abs=1e-12)


def test_mess3_stationary_is_uniform():
    np.testing.assert_allclose(mess3().stationary, np.ones(3) / 3, atol=1e-12)


@pytest.mark.parametrize("hmm", [mess3(), random_hmm()])
def test_sampling_matches_exact_probabilities(hmm):
    V, L = hmm.vocab_size, 3
    tok = hmm.sample(200_000, L, np.random.default_rng(0))
    emp = np.bincount(tok @ V ** np.arange(L - 1, -1, -1), minlength=V**L) / len(tok)
    exact = [hmm.word_prob(w) for w in itertools.product(range(V), repeat=L)]
    np.testing.assert_allclose(emp, exact, atol=5e-3)


def test_sampling_rrxor_never_emits_zero_probability_words():
    tok = rrxor().sample(5000, 10, np.random.default_rng(0))
    assert np.all(compute_beliefs(rrxor(), tok).seq_probs > 0)


# ----- beliefs -----

def test_all_sequences_order():
    np.testing.assert_array_equal(all_sequences(3, 4), np.array(list(itertools.product(range(3), repeat=4))))


def test_belief_update_is_bayes_rule():
    hmm, word = mess3(0.1, 0.7), [0, 2, 2, 1]
    eta = hmm.stationary
    for a in word:
        eta, _ = belief_update(eta, hmm.T[a])
    post = brute_joint(hmm, word)
    np.testing.assert_allclose(eta, post / post.sum(), atol=1e-12)


@pytest.mark.parametrize("hmm", [mess3(), mess3(0.15, 0.6), rrxor()])
def test_beliefs_and_next_token_probabilities_vs_path_sum(hmm):
    L = 4 if hmm.n_states == 3 else 5
    seqs = all_sequences(hmm.vocab_size, L)
    d = compute_beliefs(hmm, seqs)
    for k, w in enumerate(seqs):
        for t in range(L):
            j = brute_joint(hmm, w[: t + 1])
            if j.sum() == 0:
                continue
            np.testing.assert_allclose(d.beliefs[k, t], j / j.sum(), atol=1e-12)
            nxt = [brute_joint(hmm, list(w[: t + 1]) + [a]).sum() / j.sum() for a in range(hmm.vocab_size)]
            np.testing.assert_allclose(d.next_probs[k, t], nxt, atol=1e-12)
        np.testing.assert_allclose(d.seq_probs[k], brute_joint(hmm, w).sum(), atol=1e-14)


def test_exact_dataset_is_normalised():
    for hmm in (mess3(), rrxor()):
        data = exact_dataset(hmm, 6)
        assert data.seq_probs.sum() == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(data.beliefs.sum(-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(data.next_probs.sum(-1), 1.0, atol=1e-12)


def test_rrxor_msp_has_36_states():
    assert len(msp_states(rrxor(), 20)) == 36


# ----- optimal loss -----

@pytest.mark.parametrize("hmm", [mess3(), mess3(0.15, 0.6), mess3(0.02, 0.95), rrxor()])
def test_optimal_loss_equals_block_entropy_differences(hmm):
    """H(X_{t+1} | X_0..X_t) = H(X_0..X_{t+1}) - H(X_0..X_t), block entropies by brute force."""
    L = 6

    def block_entropy(n):
        p = np.array([hmm.word_prob(w) for w in itertools.product(range(hmm.vocab_size), repeat=n)])
        p = p[p > 0]
        return -(p * np.log(p)).sum()

    ref = np.diff([block_entropy(n) for n in range(1, L + 2)])
    np.testing.assert_allclose(optimal_loss_per_position(hmm, L), ref, atol=1e-10)


def test_optimal_loss_is_decreasing_and_bounded():
    opt = optimal_loss_per_position(mess3(), 8)
    assert np.all(np.diff(opt) <= 1e-12)  # more context never hurts
    assert np.all(opt <= np.log(3) + 1e-12)
