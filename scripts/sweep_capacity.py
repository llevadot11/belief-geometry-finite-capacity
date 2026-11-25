"""Extension: capacity (d_model) x contraction (process) sweep.

Question: when a small transformer cannot represent the belief fractal exactly, *what*
does it lose?

  H_memory     the model integrates a fixed number of past tokens k(d_model), so its
               memory k* does not depend on the process.
  precision    the model has a precision floor eps which, relative to the signal scale C,
               does not depend on the process; since per-lag signals decay like rho^j, its
               memory k* ~ log(eps/C)/log(rho) grows with rho (docs/theory.md, Proposition 2).

For every (process, d_model, seed) we train, then measure on the final position:
  * the exact per-lag error decomposition (geometry.lag_decomposition) of a probe
    fitted on the final position only  ->  representational memory k*_repr;
  * the model's excess loss at the final position, compared with the exact excess
    loss of the optimal order-k predictor  ->  behavioural memory k*_loss.
These are two readouts of the same final residual vector (a linear probe vs. the model's
own LayerNorm + unembedding), not independent measurements.
Baselines: the same probe on the untrained (step-0) model.

Runs are resumable (finished results in results/sweep/ are skipped).
Usage:  python scripts/sweep_capacity.py [--steps 15000] [--widths 4 8 16 64] [--seeds 0 1]   (~4 h on a 2-core CPU)
Then:   python scripts/fig_extension.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from beliefgeo.geometry import cylinder_radii, fit_contraction_rate, lag_conditional_means, lag_decomposition
from beliefgeo.msp import exact_dataset
from beliefgeo.probe import fit_probe, probe_metrics, residual_activations
from beliefgeo.processes import HMM
from beliefgeo.train import TrainConfig, load_run, make_process, train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sweep"
L = 10
# Seven processes spanning the contraction rate rho, chosen from a grid scan for a clean
# geometric decay of cylinder radii: rho ~ 0.11, 0.19, 0.30, 0.41, 0.51 (paper parameters),
# 0.60, 0.73 (see scripts/scan_processes.py).
FAMILY = [(0.25, 0.85), (0.20, 0.85), (0.20, 0.70), (0.15, 0.70), (0.05, 0.85), (0.10, 0.60), (0.05, 0.60)]


def order_k_excess_loss(hmm: HMM, data) -> list[float]:
    """Exact excess loss (nats) at the final position of the optimal order-k predictor, k = 0..L.

    P(next | last k tokens) = E[eta | last k tokens] T 1, because the next-token
    distribution is linear in the belief.
    """
    w = data.seq_probs / data.seq_probs.sum()
    p_true = data.next_probs[:, -1]  # (N, V), Bayes-optimal next-token distribution

    def expected_ce(q: np.ndarray) -> float:
        return float(-(w @ np.sum(p_true * np.log(np.clip(q, 1e-300, None)), axis=1)))

    h_opt = expected_ce(p_true)  # conditional entropy H(X_{L+1} | X_1..X_L)
    return [expected_ce(m) - h_opt for m in lag_conditional_means(p_true, data.seq_probs, hmm.vocab_size)]


def final_position_analysis(model, data) -> dict:
    X = residual_activations(model, data.tokens, layers=[model.cfg.n_layers])[model.cfg.n_layers][:, -1]
    Y = data.beliefs[:, -1]
    probe = fit_probe(X, Y, data.seq_probs)
    pred = probe.predict(X)
    dec = lag_decomposition(pred, Y, data.seq_probs, 3)
    return {"probe": probe_metrics(pred, Y, data.seq_probs),
            **{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in dec.items()}}


def run_one(x: float, alpha: float, d_model: int, seed: int, steps: int, keep_runs: bool) -> dict:
    name = f"mess3_x{x}_a{alpha}_d{d_model}_s{seed}"
    res_path = OUT / f"{name}.json"
    if res_path.exists():
        return json.loads(res_path.read_text())
    run_dir = ROOT / "runs" / "sweep" / name
    cfg = TrainConfig(
        process={"name": "mess3", "x": x, "alpha": alpha},
        model={"d_model": d_model, "d_mlp": 4 * d_model, "d_head": min(8, d_model),
               "n_layers": 4, "n_heads": 1, "n_ctx": L},
        steps=steps, batch_size=64, optimizer="adam", lr=1e-3, lr_schedule="cosine", seed=seed,
        n_checkpoints=3, log_every=10**9, out_dir=str(run_dir),
    )
    train(cfg, verbose=False)
    hmm = make_process(cfg.process)
    data = exact_dataset(hmm, L, drop_zero_prob=False)
    model, meta = load_run(run_dir)
    init_model, _ = load_run(run_dir, step=0)
    logs = [json.loads(line) for line in open(run_dir / "metrics.jsonl")]
    optimal = np.array(meta["optimal_loss_per_position"])
    final_loss = np.array(logs[-1]["loss_per_position"])
    result = {
        "x": x, "alpha": alpha, "d_model": d_model, "seed": seed, "steps": steps, "n_params": meta["n_params"],
        "rho": fit_contraction_rate(cylinder_radii(data.beliefs[:, -1], data.seq_probs, 3)),
        "excess_loss_mean": logs[-1]["excess_loss"],
        "excess_loss_final_position": float(final_loss[-1] - optimal[-1]),
        "order_k_excess_loss_final_position": order_k_excess_loss(hmm, data),
        "trained": final_position_analysis(model, data),
        "untrained": final_position_analysis(init_model, data),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(result, indent=2))
    if not keep_runs:
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15_000)
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 64])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--keep-runs", action="store_true")
    args = ap.parse_args()
    jobs = [(x, a, d, s) for (x, a) in FAMILY for s in args.seeds for d in args.widths]
    for i, (x, a, d, s) in enumerate(jobs, 1):
        r = run_one(x, a, d, s, args.steps, args.keep_runs)
        print(f"[{i}/{len(jobs)}] x={x} a={a} d={d} s={s}  excess(final pos)={r['excess_loss_final_position']:.2e}  "
              f"fidelity={np.round(r['trained']['fidelity'], 2).tolist()}", flush=True)


if __name__ == "__main__":
    main()
