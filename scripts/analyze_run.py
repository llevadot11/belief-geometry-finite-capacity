"""Analyse a trained run: probes, controls, layers, training evolution.

Usage:  python scripts/analyze_run.py runs/mess3_paper --tag mess3
        python scripts/analyze_run.py runs/rrxor --tag rrxor --all-layers --cv-train-frac 0.8

Writes figures to results/figures/<tag>_*.png and numbers to results/<tag>_analysis.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beliefgeo.geometry import lag_decomposition, pca_basis, simplex_to_2d
from beliefgeo.msp import exact_dataset
from beliefgeo.plots import belief_colors, draw_simplex, savefig, setup_style
from beliefgeo.probe import context_ids, cross_validate, fit_probe, probe_metrics, residual_activations, shuffle_control
from beliefgeo.train import load_run, make_process

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"


def flat(acts: np.ndarray) -> np.ndarray:
    return acts.reshape(-1, acts.shape[-1])


class Projector:
    """Draws beliefs in 2D: barycentric for 3 states, PCA of the true beliefs otherwise."""

    def __init__(self, Y, w):
        self.three = Y.shape[1] == 3
        if not self.three:
            self.mean, self.basis = pca_basis(Y, w)

    def __call__(self, P):
        return simplex_to_2d(P) if self.three else (P - self.mean) @ self.basis.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tag")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--all-layers", action="store_true",
                    help="also probe all layers concatenated, with held-out numbers (used for RRXOR)")
    ap.add_argument("--cv-train-frac", type=float, default=0.2,
                    help="fraction of sequences used to fit the probe in cross-validation (paper: 0.2). "
                         "Use 0.8 for RRXOR, which has only 436 sequences with non-zero probability.")
    args = ap.parse_args()
    run = Path(args.run)
    tag = args.tag or run.name
    setup_style()

    model, meta = load_run(run)
    hmm = make_process(meta["train_config"]["process"])
    L = meta["model_config"]["n_ctx"]
    n_layers = meta["model_config"]["n_layers"]
    is_mess3 = hmm.vocab_size == 3 and hmm.n_states == 3
    data = exact_dataset(hmm, L, drop_zero_prob=not is_mess3)
    N = len(data.tokens)
    Y = data.beliefs.reshape(-1, hmm.n_states)
    w = np.repeat(data.seq_probs, L)  # weight of (sequence, position) = P(sequence)
    groups = np.repeat(np.arange(N), L)
    ctx = context_ids(data.tokens, hmm.vocab_size)  # held-out = contexts never seen in training
    proj = Projector(Y, w)
    out: dict = {"run": str(run), "process": hmm.name, "n_sequences": N}

    # ---- 1. Probe per layer (+ all layers concatenated) -----------------------------
    per_layer, acts_all = {}, {}
    for l in range(n_layers + 1):
        X = flat(residual_activations(model, data.tokens, layers=[l])[l])
        probe = fit_probe(X, Y, w)
        per_layer[l] = probe_metrics(probe.predict(X), Y, w)
        if args.all_layers:
            acts_all[l] = X
    if acts_all:
        Xc = np.concatenate([acts_all[l] for l in range(n_layers + 1)], axis=1)
        per_layer["concat"] = probe_metrics(fit_probe(Xc, Y, w).predict(Xc), Y, w)
        # Many features relative to distinct beliefs: report held-out numbers too.
        out["cv_train_frac"] = args.cv_train_frac
        out["concat_cv"] = cross_validate(Xc, Y, w, groups, train_frac=args.cv_train_frac, n_repeats=args.repeats, contexts=ctx)
        out["per_layer_cv"] = {
            str(l): cross_validate(acts_all[l], Y, w, groups, train_frac=args.cv_train_frac, n_repeats=args.repeats, contexts=ctx)
            for l in range(n_layers + 1)
        }
        # Baseline: how much of the belief is explained by the next-token prediction and position alone?
        pos = np.tile(np.eye(L), (N, 1))
        nxt = data.next_probs.reshape(-1, hmm.vocab_size)
        B = np.concatenate([nxt, pos] + [nxt[:, a : a + 1] * pos for a in range(hmm.vocab_size - 1)], axis=1)
        out["baseline_next_token_x_position"] = cross_validate(B, Y, w, groups, train_frac=args.cv_train_frac,
                                                               n_repeats=args.repeats, contexts=ctx)
        # The paper's 20/80 split, for reference (too little training data for 320 features on RRXOR).
        out["concat_cv_paper_split_20_80"] = cross_validate(Xc, Y, w, groups, train_frac=0.2, n_repeats=args.repeats,
                                                            contexts=ctx)
    out["probe_per_layer"] = {str(k): v for k, v in per_layer.items()}

    # ---- 2. Main figure: final layer (pre-LN) -------------------------------------
    X = flat(residual_activations(model, data.tokens, layers=[n_layers])[n_layers])
    probe = fit_probe(X, Y, w)
    pred = probe.predict(X)
    cv = cross_validate(X, Y, w, groups, train_frac=args.cv_train_frac, n_repeats=args.repeats, contexts=ctx)
    sh, sh_pred = shuffle_control(X, Y, w, n_repeats=args.repeats)
    out["final_layer"] = {"fit": probe_metrics(pred, Y, w), "cv": cv, "shuffle": sh}

    if is_mess3:
        cols = belief_colors(Y)
    else:  # colour = first three principal coordinates of the true belief, mapped to RGB
        m3, b3 = pca_basis(Y, w, k=3)
        z = (Y - m3) @ b3.T
        cols = (z - z.min(0)) / np.maximum(z.max(0) - z.min(0), 1e-12)
    pt = 0.15 if is_mess3 else 6.0  # few distinct beliefs (RRXOR) need bigger markers
    panels = [("Ground truth: Bayesian beliefs", Y),
              (f"Linear probe, final layer\n(R²={out['final_layer']['fit']['r2']:.3f}, held-out "
               f"{out['final_layer']['cv']['r2'][0]:.3f})", pred)]
    if acts_all:  # also show the all-layers probe (the key RRXOR result)
        panels.append((f"Linear probe, all layers\n(held-out R²={out['concat_cv']['r2'][0]:.3f})",
                       fit_probe(Xc, Y, w).predict(Xc)))
    panels.append(("Control: probe fit to shuffled beliefs", sh_pred))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.2))
    ref = proj(Y)
    pad = 0.25 * (ref.max(0) - ref.min(0))
    for ax, (title, P) in zip(axes, panels):
        draw_simplex(ax, points_2d=proj(P), colors=cols, s=pt if P is Y else pt * 0.5, outline=is_mess3, title=title)
        ax.set_xlim(ref[:, 0].min() - pad[0], ref[:, 0].max() + pad[0])  # same scale in every panel
        ax.set_ylim(ref[:, 1].min() - pad[1], ref[:, 1].max() + pad[1])
    savefig(fig, FIG / f"{tag}_main.png")

    # Layer-wise bar chart: held-out R^2 when available (RRXOR), otherwise in-sample R^2.
    keys = [str(k) for k in per_layer]
    held = out.get("per_layer_cv")
    vals = []
    for k in keys:
        if held is not None:
            vals.append(out["concat_cv"]["r2"][0] if k == "concat" else held[k]["r2"][0])
        else:
            vals.append(per_layer[int(k)]["r2"])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.bar(range(len(keys)), vals, color=["C1" if k == "concat" else "C0" for k in keys])
    ax.set_xticks(range(len(keys)), ["embed" if k == "0" else ("all layers" if k == "concat" else f"L{k}") for k in keys])
    if "baseline_next_token_x_position" in out:
        ax.axhline(out["baseline_next_token_x_position"]["r2"][0], color="k", ls="--", lw=1,
                   label="baseline: next-token prediction × position")
        ax.legend(fontsize=7, loc="upper left")
    ax.set_ylim(0, 1)
    ax.set_ylabel("held-out R²" if held is not None else "R² (in-sample)")
    ax.set_title(f"{hmm.name}: where is the belief geometry?")
    savefig(fig, FIG / f"{tag}_layers.png")

    # ---- 3. Loss vs Bayes-optimal -------------------------------------------------
    logs = [json.loads(line) for line in open(run / "metrics.jsonl")]
    opt = np.array(meta["optimal_loss_per_position"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(range(1, L + 1), opt, "k--", label="Bayes-optimal")
    axes[0].plot(range(1, L + 1), logs[-1]["loss_per_position"], "o-", ms=3, label="trained transformer")
    axes[0].set_xlabel("context length (tokens seen)"); axes[0].set_ylabel("cross-entropy (nats)")
    axes[0].legend(); axes[0].set_title("Per-position loss")
    steps = [r["step"] for r in logs][1:]
    axes[1].loglog(steps, [max(r["excess_loss"], 1e-7) for r in logs][1:], "o-", ms=3)
    axes[1].set_xlabel("training step"); axes[1].set_ylabel("excess loss over optimum (nats)")
    axes[1].set_title("Convergence to the Bayes-optimal predictor")
    savefig(fig, FIG / f"{tag}_loss.png")
    out["final_excess_loss"] = logs[-1]["excess_loss"]

    # ---- 4. Training evolution -----------------------------------------------------
    evo = []
    ck_steps = [r["step"] for r in logs]
    show = [ck_steps[i] for i in np.unique(np.linspace(0, len(ck_steps) - 1, 5).round().astype(int))]
    fig, axes = plt.subplots(1, len(show), figsize=(3.2 * len(show), 3.4))
    for step in ck_steps:
        m, _ = load_run(run, step=step)
        Xs = flat(residual_activations(m, data.tokens, layers=[n_layers])[n_layers])
        ps = fit_probe(Xs, Y, w).predict(Xs)
        evo.append({"step": step, **probe_metrics(ps, Y, w)})
        if step in show:
            ax = axes[show.index(step)]
            draw_simplex(ax, points_2d=proj(ps), colors=cols, s=0.1, outline=is_mess3, title=f"step {step}")
    fig.suptitle("Emergence of belief geometry during training (final-layer probe)")
    savefig(fig, FIG / f"{tag}_evolution.png")
    out["evolution"] = evo

    # ---- 5. Per-lag error decomposition (extension metric), Mess3 only -----------
    # Uses a probe fitted on the final position only, where all L lags exist.
    if is_mess3:
        Xf = X.reshape(N, L, -1)[:, -1]
        pf = fit_probe(Xf, data.beliefs[:, -1], data.seq_probs)
        dec = lag_decomposition(pf.predict(Xf), data.beliefs[:, -1], data.seq_probs, 3)
        out["lag_decomposition_final_position"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in dec.items()}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{tag}_analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("final_layer", "probe_per_layer", "final_excess_loss")}, indent=2))


if __name__ == "__main__":
    main()
