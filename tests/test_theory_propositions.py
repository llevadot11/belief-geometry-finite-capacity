"""Numerical checks of every statement in docs/theory.md."""

import numpy as np
import pytest

from beliefgeo.geometry import birkhoff_coefficient, lag_decomposition, truncation_baseline
from beliefgeo.msp import all_sequences, compute_beliefs
from beliefgeo.processes import mess3

PARAMS = [(0.05, 0.85), (0.2, 0.85), (0.05, 0.6), (0.15, 0.7), (0.25, 0.85)]


def _final(x, alpha, L=6):
    d = compute_beliefs(mess3(x, alpha), all_sequences(3, L))
    return d.beliefs[:, -1], d.seq_probs


def _hilbert(u, v):
    r = u / v
    return np.log(r.max() / r.min())


def _birkhoff_constants(hmm):
    phi = []
    for A in hmm.T:
        ratio = (A[:, None, :, None] * A[None, :, None, :]) / (A[:, None, None, :] * A[None, :, :, None])
        phi.append(ratio.min())
    Phi = min(phi)
    delta_h = np.log(1.0 / Phi)
    tau = (1 - np.sqrt(Phi)) / (1 + np.sqrt(Phi))
    return delta_h, tau


def test_hilbert_metric_controls_l1_distance():
    """Fact 1: ||u - v||_1 <= exp(d_H(u, v)) - 1 on the open simplex."""
    rng = np.random.default_rng(0)
    for _ in range(5000):
        u, v = rng.dirichlet(np.ones(3) * rng.uniform(0.2, 5), size=2)
        assert np.abs(u - v).sum() <= np.expm1(_hilbert(u, v)) + 1e-12


@pytest.mark.parametrize("x,alpha", PARAMS)
def test_birkhoff_constants(x, alpha):
    """tau = tanh(Delta_H / 4); diagonal scaling does not change it; each f_a contracts d_H by tau."""
    hmm = mess3(x, alpha)
    delta_h, tau = _birkhoff_constants(hmm)
    assert tau == pytest.approx(np.tanh(delta_h / 4))
    y = 1 - 2 * x
    move = np.full((3, 3), x) + np.eye(3) * (y - x)
    for a in range(3):
        assert birkhoff_coefficient(hmm.T[a]) == pytest.approx(birkhoff_coefficient(move))
    rng = np.random.default_rng(1)
    for _ in range(2000):
        u, v = rng.dirichlet(np.ones(3), size=2)
        a = rng.integers(3)
        fu, fv = u @ hmm.T[a], v @ hmm.T[a]
        fu, fv = fu / fu.sum(), fv / fv.sum()
        assert _hilbert(fu, fv) <= tau * _hilbert(u, v) + 1e-10
        assert _hilbert(fu, fv) <= delta_h + 1e-10  # image diameter


@pytest.mark.parametrize("x,alpha", PARAMS)
def test_proposition3_signal_decays_geometrically(x, alpha):
    true, w = _final(x, alpha, L=7)
    s = lag_decomposition(true, true, w, 3)["signal"]
    delta_h, tau = _birkhoff_constants(mess3(x, alpha))
    K = delta_h**2 * np.exp(2 * delta_h)
    for j in range(1, len(s)):
        bound = np.expm1(tau ** (j - 1) * delta_h) ** 2
        assert s[j] <= bound + 1e-15
        assert bound <= K * tau ** (2 * (j - 1)) + 1e-15


@pytest.mark.parametrize("x,alpha", PARAMS)
def test_corollary4_truncation_error_bound(x, alpha):
    true, w = _final(x, alpha, L=7)
    wn = w / w.sum()
    delta_h, tau = _birkhoff_constants(mess3(x, alpha))
    K = delta_h**2 * np.exp(2 * delta_h)
    s = lag_decomposition(true, true, w, 3)["signal"]
    for k in range(1, 7):
        err = wn @ ((truncation_baseline(true, w, 3, k) - true) ** 2).sum(1)
        assert err == pytest.approx(s[k:].sum(), rel=1e-9, abs=1e-15)  # Lemma 1
        assert err <= K * tau ** (2 * (k - 1)) / (1 - tau**2) + 1e-15


@pytest.mark.parametrize("x,alpha", PARAMS)
def test_proposition2_precision_forces_memory(x, alpha):
    """Any representation with E|e|^2 <= eps^2 has fidelity >= 1/2 wherever s_j >= 2 eps^2."""
    true, w = _final(x, alpha, L=6)
    rng = np.random.default_rng(2)
    N = len(true)
    checked = 0
    for trial in range(60):
        k = rng.integers(0, 7)
        rep = truncation_baseline(true, w, 3, k)  # forget old lags ...
        A = np.eye(3) + rng.normal(scale=rng.uniform(0, 0.3), size=(3, 3))  # ... distort linearly ...
        rep = rep @ A + rng.normal(scale=rng.uniform(0, 0.2), size=3)
        rep = rep + rng.normal(scale=10 ** rng.uniform(-4, -1), size=(N, 3))  # ... and add noise
        dec = lag_decomposition(rep, true, w, 3)
        eps2 = dec["total_error"]
        for j, (sj, fj) in enumerate(zip(dec["signal"], dec["fidelity"])):
            if sj >= 2 * eps2:
                assert fj >= 0.5 - 1e-12
                checked += 1
    assert checked > 0


@pytest.mark.parametrize("x", [0.02, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45])
def test_mess3_birkhoff_closed_form(x):
    """tau(M D_a) = |1 - 3x| / (1 - x) for every symbol, independently of alpha."""
    for alpha in (0.5, 0.85):
        hmm = mess3(x, alpha)
        for a in range(3):
            assert birkhoff_coefficient(hmm.T[a]) == pytest.approx(abs(1 - 3 * x) / (1 - x))
