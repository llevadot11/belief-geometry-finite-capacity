"""The transformer, its training loss, and the linear probe (src/beliefgeo/model.py, train.py, probe.py)."""

import json

import numpy as np
import pytest
import torch

import beliefgeo.probe as P
from beliefgeo.model import Transformer, TransformerConfig
from beliefgeo.msp import all_sequences, exact_dataset
from beliefgeo.probe import context_ids, cross_validate, fit_probe, probe_metrics, residual_activations, shuffle_control
from beliefgeo.processes import mess3
from beliefgeo.train import TrainConfig, cosine_lr_factor, exact_loss_per_position, train

# ----- model -----

def test_shapes_and_residual_stream():
    torch.manual_seed(0)
    cfg = TransformerConfig(d_model=16, d_head=4, d_mlp=32, n_layers=3, n_ctx=6)
    model = Transformer(cfg).eval()
    tok = torch.randint(0, 3, (8, 6))
    with torch.no_grad():
        logits, res = model(tok, return_residuals=True)
        for l, block in enumerate(model.blocks):  # each residual is the previous one plus a block
            torch.testing.assert_close(block(res[l]), res[l + 1])
    assert logits.shape == (8, 6, 3)
    assert len(res) == cfg.n_layers + 1 and all(r.shape == (8, 6, 16) for r in res)


def test_causal_mask():
    """Changing the token at position p changes outputs from p on, never before."""
    torch.manual_seed(0)
    model = Transformer(TransformerConfig(d_model=16, d_head=4, d_mlp=32, n_layers=2, n_ctx=6)).eval()
    tok = torch.randint(0, 3, (8, 6))
    with torch.no_grad():
        base = model(tok)
        for p in range(6):
            tok2 = tok.clone()
            tok2[:, p] = (tok2[:, p] + 1) % 3
            out = model(tok2)
            torch.testing.assert_close(out[:, :p], base[:, :p])
            assert not torch.allclose(out[:, p], base[:, p])


def test_inputs_shorter_than_context():
    model = Transformer(TransformerConfig(d_model=8, d_mlp=32, n_layers=1, n_ctx=10)).eval()
    assert model(torch.zeros(2, 4, dtype=torch.long)).shape == (2, 4, 3)


def test_final_residual_is_taken_before_the_last_layernorm():
    model = Transformer(TransformerConfig(d_model=16, d_head=4, d_mlp=32, n_layers=2))
    tok = np.random.default_rng(0).integers(0, 3, (7, 10))
    acts = residual_activations(model, tok, layers=[2])
    with torch.no_grad():
        logits = model.unembed(model.ln_f(torch.from_numpy(acts[2])))
        ref = model(torch.from_numpy(tok))
    torch.testing.assert_close(logits, ref)


# ----- training -----

def test_cosine_lr_factor():
    assert cosine_lr_factor(0, 100, 0.02) == pytest.approx(1.0)
    assert cosine_lr_factor(50, 100, 0.02) == pytest.approx(0.51)
    assert cosine_lr_factor(100, 100, 0.02) == pytest.approx(0.02)
    assert cosine_lr_factor(500, 100, 0.02) == pytest.approx(0.02)  # stays at the floor


def test_exact_loss_covers_every_position():
    """A model with uniform logits has loss log(V) at all n_ctx positions."""

    class Uniform(torch.nn.Module):
        def forward(self, tok):
            return torch.zeros(*tok.shape, 3)

    d = exact_dataset(mess3(), 5)
    loss = exact_loss_per_position(Uniform(), torch.from_numpy(d.tokens), torch.from_numpy(d.seq_probs),
                                   torch.from_numpy(d.next_probs))
    assert loss.shape == (5,)
    np.testing.assert_allclose(loss, np.log(3), atol=1e-10)


def test_training_trains_the_last_position(tmp_path):
    cfg = TrainConfig(model={"d_model": 16, "d_mlp": 64, "d_head": 4, "n_layers": 1, "n_ctx": 6},
                      steps=150, lr=3e-3, n_checkpoints=2, log_every=10**9, out_dir=str(tmp_path / "run"))
    train(cfg, verbose=False)
    logs = [json.loads(line) for line in open(tmp_path / "run" / "metrics.jsonl")]
    first, last = np.array(logs[0]["loss_per_position"]), np.array(logs[-1]["loss_per_position"])
    assert len(last) == 6
    assert last[-1] < first[-1] - 0.05


# ----- probe -----

def test_probe_recovers_an_affine_map():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 8))
    W, c = rng.normal(size=(8, 3)), rng.normal(size=3)
    Y = X @ W + c
    w = rng.random(2000)
    probe = fit_probe(X, Y, w)
    np.testing.assert_allclose(probe.W, W, atol=1e-6)
    np.testing.assert_allclose(probe.c, c, atol=1e-6)
    assert probe_metrics(probe.predict(X), Y, w)["r2"] > 1 - 1e-10


def test_weighted_probe_matches_lstsq_with_sqrt_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6))
    Y = X @ rng.normal(size=(6, 3)) + 0.3 * rng.normal(size=(500, 3)) + 1.0
    w = rng.random(500)
    p = fit_probe(X, Y, w, ridge=0.0)
    A = np.hstack([X, np.ones((500, 1))]) * np.sqrt(w)[:, None]
    sol, *_ = np.linalg.lstsq(A, Y * np.sqrt(w)[:, None], rcond=None)
    np.testing.assert_allclose(p.W, sol[:6], atol=1e-10)
    np.testing.assert_allclose(p.c, sol[6], atol=1e-10)


def test_probe_handles_collinear_features_and_ignores_zero_weights():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    X = np.hstack([X, X[:, :2]])  # collinear columns
    assert probe_metrics(fit_probe(X, X[:, :3], None).predict(X), X[:, :3])["r2"] > 1 - 1e-6
    Y = rng.normal(size=(300, 2))
    w = rng.random(300)
    w[:50] = 0
    Y2 = Y.copy()
    Y2[:50] = 1e6  # garbage in zero-weight rows
    np.testing.assert_allclose(fit_probe(X, Y, w).W, fit_probe(X, Y2, 7 * w).W, atol=1e-8)


def test_cross_validation_and_shuffle_control():
    rng = np.random.default_rng(0)
    nseq, L = 400, 5
    X = rng.normal(size=(nseq * L, 8))
    Y = X[:, :3] @ rng.normal(size=(3, 3))
    w, groups = np.ones(len(X)), np.repeat(np.arange(nseq), L)
    assert cross_validate(X, Y, w, groups, n_repeats=3)["r2"][0] > 1 - 1e-8
    shuffled, pred = shuffle_control(X, Y, w, n_repeats=3)
    assert shuffled["r2"][0] < 0.05 and pred.shape == Y.shape


def test_cross_validation_splits_whole_sequences(monkeypatch):
    seen = {}
    original = P.fit_probe

    def spy(X, Y, w, **kw):
        seen["n"] = len(X)
        return original(X, Y, w, **kw)

    monkeypatch.setattr(P, "fit_probe", spy)
    X = np.random.default_rng(0).normal(size=(400, 3))
    P.cross_validate(X, X.copy(), np.ones(400), np.repeat(np.arange(100), 4), train_frac=0.2, n_repeats=1)
    assert seen["n"] == 20 * 4


def test_context_ids_and_leak_free_cross_validation():
    tok = all_sequences(2, 4)  # 16 sequences, 4 positions
    ids = context_ids(tok, 2).reshape(16, 4)
    for i in range(16):
        for j in range(16):
            for t in range(4):
                assert (ids[i, t] == ids[j, t]) == np.array_equal(tok[i, : t + 1], tok[j, : t + 1])
    assert len(np.unique(ids)) == 2 + 4 + 8 + 16  # number of distinct prefixes
    # A one-hot lookup table of the context fits seen contexts perfectly but knows nothing
    # about unseen ones: only the leak-free split reveals this.
    flat = ids.reshape(-1)
    uniq, inv = np.unique(flat, return_inverse=True)
    X = (flat[:, None] == uniq[None, :]).astype(float)
    Y = np.random.default_rng(0).normal(size=(len(uniq), 2))[inv]
    w, groups = np.ones(len(flat)), np.repeat(np.arange(16), 4)
    leaky = cross_validate(X, Y, w, groups, train_frac=0.5, n_repeats=3)
    clean = cross_validate(X, Y, w, groups, train_frac=0.5, n_repeats=3, contexts=flat)
    assert clean["n_test_points"][0] < leaky["n_test_points"][0]
    assert leaky["r2"][0] > 0.3
    assert clean["r2"][0] < 0.05
