"""End-to-end runs of the scripts on tiny models (outputs go to tmp_path), and the memory helpers."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from beliefgeo.processes import mess3

REPO = Path(__file__).resolve().parents[1]
slow = pytest.mark.slow  # ~2 min in total; skip with: pytest -m "not slow"


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tiny_run(tmp_path, process, n_ctx=5, steps=60):
    from beliefgeo.train import TrainConfig, train
    cfg = TrainConfig(process=process, model={"d_model": 8, "d_mlp": 32, "d_head": 4, "n_layers": 2, "n_ctx": n_ctx},
                      steps=steps, lr=3e-3, n_checkpoints=3, log_every=10**9, out_dir=str(tmp_path / "run"))
    return train(cfg, verbose=False)


@slow
def test_train_load_and_exact_loss_consistent(tmp_path):
    import torch
    from beliefgeo.train import load_run, exact_loss_per_position
    from beliefgeo.msp import exact_dataset
    out = tiny_run(tmp_path, {"name": "mess3", "x": 0.05, "alpha": 0.85})
    logs = [json.loads(l) for l in open(out / "metrics.jsonl")]
    assert logs[0]["step"] == 0 and logs[-1]["step"] == 60
    model, meta = load_run(out)
    m_ck, _ = load_run(out, step=60)
    for a, b in zip(model.state_dict().values(), m_ck.state_dict().values()):
        assert torch.equal(a, b)
    d = exact_dataset(mess3(), 5)
    per = exact_loss_per_position(model, torch.from_numpy(d.tokens), torch.from_numpy(d.seq_probs), torch.from_numpy(d.next_probs))
    np.testing.assert_allclose(per, logs[-1]["loss_per_position"], atol=1e-10)
    # exact loss must be >= Bayes optimum at every position
    assert np.all(per >= np.array(meta["optimal_loss_per_position"]) - 1e-9)
    # Monte Carlo check of exact loss on fresh samples (logits at t predict token t+1)
    s = torch.from_numpy(mess3().sample(40000, 6, np.random.default_rng(5)))
    with torch.no_grad():
        lp = model(s[:, :-1]).log_softmax(-1)
    mc = -lp.gather(-1, s[:, 1:, None]).squeeze(-1).mean(0).numpy()
    np.testing.assert_allclose(mc, per, atol=0.02)


@slow
@pytest.mark.parametrize("process", [{"name": "mess3", "x": 0.05, "alpha": 0.85}, {"name": "rrxor"}])
def test_analyze_run_script(tmp_path, monkeypatch, process):
    out = tiny_run(tmp_path, process)
    mod = load_script("analyze_run")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "FIG", tmp_path / "figs")
    extra = ["--all-layers"] if process["name"] == "rrxor" else []
    monkeypatch.setattr(sys, "argv", ["analyze_run.py", str(out), "--tag", "t", "--repeats", "2", *extra])
    mod.main()
    res = json.loads((tmp_path / "results" / "t_analysis.json").read_text())
    assert {"final_layer", "probe_per_layer", "evolution"} <= set(res)
    if process["name"] == "rrxor":
        assert "concat" in res["probe_per_layer"]
    else:
        assert len(res["lag_decomposition_final_position"]["fidelity"]) == 5
    assert len(list((tmp_path / "figs").glob("t_*.png"))) == 4


@slow
def test_sweep_run_one_and_fig_extension(tmp_path, monkeypatch):
    sw = load_script("sweep_capacity")
    monkeypatch.setattr(sw, "ROOT", tmp_path)
    monkeypatch.setattr(sw, "OUT", tmp_path / "results" / "sweep")
    for (x, a) in sw.FAMILY[:2]:
        for d in (4, 8):
            r = sw.run_one(x, a, d, 0, steps=20, keep_runs=False)
            assert 0 < r["rho"] < 1
    # resumable: a second call must load the stored result and never train again
    def _no_training(*args, **kwargs):
        raise AssertionError("run_one retrained a finished run")

    monkeypatch.setattr(sw, "train", _no_training)
    x0, a0 = sw.FAMILY[0]
    assert sw.run_one(x0, a0, 8, 0, steps=20, keep_runs=False)["steps"] == 20
    fe = load_script("fig_extension")
    monkeypatch.setattr(fe, "ROOT", tmp_path)
    monkeypatch.setattr(fe, "FIG", tmp_path / "figs")
    fe.main()
    assert list((tmp_path / "figs").glob("*.png")), "fig_extension produced no figures"


def test_memory_helpers():
    fe = load_script("fig_extension")
    assert fe.first_crossing(np.array([1.0, 0.8, 0.2, 0.1]), 0.5) == pytest.approx(1.5)
    assert fe.first_crossing(np.array([1.0, 0.9]), 0.5) == 2.0  # never crosses: censored at len
    assert fe.first_crossing(np.array([0.1, 0.9]), 0.5) == 0.0
    assert fe.first_crossing(np.array([1.0, 1e-2, 1e-4]), 1e-3, log=True) == pytest.approx(1.5)
    # memory on the count scale: number of leading lags with fidelity >= 1/2
    assert fe.memory_count([0.9, 0.8, 0.3]) == pytest.approx(2.6)  # 2 lags resolved, crossing 0.6 of the way to lag 2
    assert fe.memory_count([0.9, 0.9]) == 2.0  # every lag resolved: censored
    assert fe.memory_count([0.2, 0.9]) == 0.0
