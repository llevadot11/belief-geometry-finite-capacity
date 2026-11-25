"""Fractal geometry and the per-lag error decomposition (src/beliefgeo/geometry.py).

The fast vectorised implementations are compared against slow, literal reimplementations.
"""

import numpy as np
import pytest

from beliefgeo.geometry import (
    birkhoff_coefficient,
    cylinder_radii,
    fit_contraction_rate,
    lag_decomposition,
    truncation_baseline,
)
from beliefgeo.msp import all_sequences, compute_beliefs
from beliefgeo.processes import mess3


def final_beliefs(hmm, L):
    seqs = all_sequences(hmm.vocab_size, L)
    d = compute_beliefs(hmm, seqs)
    return seqs, d.beliefs[:, -1], d.seq_probs


def slow_conditional_mean(seqs, values, w, j):
    """E[values | last j tokens], by explicit grouping (w normalised)."""
    L = seqs.shape[1]
    out = np.zeros_like(values)
    groups = {}
    for i, s in enumerate(seqs):
        groups.setdefault(tuple(s[L - j:]), []).append(i)
    for idx in groups.values():
        idx = np.array(idx)
        out[idx] = (w[idx, None] * values[idx]).sum(0) / w[idx].sum()
    return out


# ----- Birkhoff contraction -----

def test_birkhoff_coefficient_limits():
    assert birkhoff_coefficient(np.ones((3, 3))) == pytest.approx(0.0)  # rank one: collapses
    assert birkhoff_coefficient(np.eye(3)) == 1.0  # has zeros: no contraction guaranteed
    for a in range(3):
        assert 0 < birkhoff_coefficient(mess3().T[a]) < 1


def test_birkhoff_coefficient_bounds_the_hilbert_contraction():
    rng = np.random.default_rng(0)

    def hilbert(u, v):
        q = u / v
        return np.log(q.max() / q.min())

    for _ in range(20):
        M = rng.random((3, 3)) + 0.05
        D = np.diag(rng.random(3) + 0.1)
        assert birkhoff_coefficient(M @ D) == pytest.approx(birkhoff_coefficient(M), rel=1e-10)
        tau = birkhoff_coefficient(M)
        for _ in range(50):
            u, v = rng.dirichlet(np.ones(3)), rng.dirichlet(np.ones(3))
            assert hilbert(u @ M, v @ M) <= tau * hilbert(u, v) + 1e-10


def test_mess3_updates_are_not_euclidean_contractions():
    """Each update contracts the Hilbert metric, but can locally stretch Euclidean distances."""
    T = mess3().T[1]
    f = lambda e: (e @ T) / (e @ T).sum()
    u = np.array([1.25e-4, 2e-7, 1 - 1.25e-4 - 2e-7])
    d = np.array([-3.6e-5, 8.15e-5, -4.55e-5])
    assert np.linalg.norm(f(u + d) - f(u)) / np.linalg.norm(d) > 4  # ~4.6x expansion


# ----- cylinders -----

def test_cylinders_shrink():
    L = 7
    _, Y, p = final_beliefs(mess3(), L)
    radii = cylinder_radii(Y, p, 3)
    assert radii[L] == pytest.approx(0.0, abs=1e-12)  # level L: a single sequence
    assert np.all(np.diff(radii) < 0)
    assert 0 < fit_contraction_rate(radii) < 1


def test_fit_contraction_rate_on_exact_geometric():
    radii = 2.0 * 0.4 ** np.arange(11)
    radii[-1] = 0
    assert fit_contraction_rate(radii) == pytest.approx(0.4, rel=1e-10)


# ----- per-lag decomposition -----

@pytest.mark.parametrize("x,alpha", [(0.05, 0.85), (0.15, 0.6)])
def test_lag_decomposition_vs_slow_reference(x, alpha):
    L = 5
    seqs, Y, p = final_beliefs(mess3(x, alpha), L)
    w = p / p.sum()
    rng = np.random.default_rng(1)
    pred = Y @ rng.normal(size=(3, 3)) + 0.01 * rng.normal(size=Y.shape)  # an arbitrary representation
    e = pred - Y
    dec = lag_decomposition(pred, Y, p, 3)

    def increments(v):
        return [w @ ((slow_conditional_mean(seqs, v, w, j + 1) - slow_conditional_mean(seqs, v, w, j)) ** 2).sum(1)
                for j in range(L)]

    np.testing.assert_allclose(dec["signal"], increments(Y), rtol=1e-10)
    np.testing.assert_allclose(dec["error"], increments(e), rtol=1e-10)
    # Lemma 1: both decompositions are exact
    assert dec["signal"].sum() == pytest.approx(w @ ((Y - w @ Y) ** 2).sum(1), rel=1e-10)
    assert dec["bias"] + dec["error"].sum() == pytest.approx(dec["total_error"], rel=1e-10)
    assert np.all(dec["fidelity"] <= 1 + 1e-12)
    # signal at lag j = r_j^2 - r_{j+1}^2 for the cylinder radii
    rad = cylinder_radii(Y, p, 3)
    np.testing.assert_allclose(dec["signal"], rad[:-1] ** 2 - rad[1:] ** 2, rtol=1e-8, atol=1e-15)


def test_lag_decomposition_perfect_and_constant_representations():
    _, Y, p = final_beliefs(mess3(), 6)
    np.testing.assert_allclose(lag_decomposition(Y, Y, p, 3)["fidelity"], 1.0, atol=1e-12)
    constant = np.zeros_like(Y) + (p / p.sum()) @ Y
    np.testing.assert_allclose(lag_decomposition(constant, Y, p, 3)["fidelity"], 0.0, atol=1e-12)


@pytest.mark.parametrize("k", [0, 1, 3, 5])
def test_truncated_representation_has_step_fidelity(k):
    """E[b | last k tokens] resolves exactly lags 0..k-1, and its error is the level-k cylinder radius."""
    _, Y, p = final_beliefs(mess3(0.1, 0.75), 6)
    dec = lag_decomposition(truncation_baseline(Y, p, 3, k), Y, p, 3)
    np.testing.assert_allclose(dec["fidelity"], [1.0] * k + [0.0] * (6 - k), atol=1e-9)
    assert np.sqrt(dec["total_error"]) == pytest.approx(cylinder_radii(Y, p, 3)[k], rel=1e-10, abs=1e-14)


def test_lag_decomposition_attributes_information_by_suffix():
    """Averaging out only the token at lag 2 leaves lags 0-1 intact; lag 2 is still partly
    resolved (fidelity > 1/2) because correlated older tokens carry information about it.
    This is the documented caveat: fidelity_j is not a test of whether one token is used."""
    L, pos = 5, 2
    seqs, Y, p = final_beliefs(mess3(), L)
    place = 3 ** np.arange(L - 1, -1, -1)
    pred = np.zeros_like(Y)
    for i, s in enumerate(seqs):
        idx = []
        for b in range(3):
            q = s.copy()
            q[L - 1 - pos] = b
            idx.append(int(q @ place))
        pred[i] = (p[idx, None] * Y[idx]).sum(0) / p[idx].sum()
    fid = lag_decomposition(pred, Y, p, 3)["fidelity"]
    np.testing.assert_allclose(fid[:pos], 1.0, atol=1e-10)
    assert 0.5 < fid[pos] < 1


def test_geometry_rejects_incomplete_enumeration():
    _, Y, p = final_beliefs(mess3(), 4)
    with pytest.raises(ValueError):
        cylinder_radii(Y[:-1], p[:-1], 3)
    with pytest.raises(ValueError):
        lag_decomposition(Y[:-1], Y[:-1], p[:-1], 3)
