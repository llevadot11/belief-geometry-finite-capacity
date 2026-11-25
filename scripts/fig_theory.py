"""Exact theory figures (no neural networks involved).

Produces
  results/figures/01_mess3_belief_fractal.png    the belief set of Mess3 (paper parameters)
  results/figures/02_mess3_family.png            how (x, alpha) reshape the fractal
  results/figures/03_cylinder_scaling.png        cylinder radius vs depth  ->  contraction rate rho
  results/figures/04_rrxor_msp.png               the 36 belief states of RRXOR (PCA projection)
  results/theory.json                            rho, Birkhoff tau, optimal losses
Usage:  python scripts/fig_theory.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beliefgeo.geometry import (
    TRIANGLE,
    birkhoff_coefficient,
    cylinder_radii,
    fit_contraction_rate,
    pca_basis,
)
from beliefgeo.msp import all_sequences, compute_beliefs, msp_states, optimal_loss_per_position
from beliefgeo.plots import draw_simplex, savefig, setup_style
from beliefgeo.processes import mess3, rrxor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
L = 10

# Six Mess3 processes illustrating how (x, alpha) shape the fractal (figures 02-03). The
# extension sweep (scripts/sweep_capacity.py) uses seven processes; three of them are here.
FAMILY = [(0.05, 0.85), (0.15, 0.60), (0.05, 0.60), (0.10, 0.75), (0.02, 0.95), (0.20, 0.85)]


def mess3_summary(x: float, alpha: float) -> dict:
    hmm = mess3(x, alpha)
    data = compute_beliefs(hmm, all_sequences(3, L))
    radii = cylinder_radii(data.beliefs[:, -1], data.seq_probs, 3)
    opt = optimal_loss_per_position(hmm, L)
    return {
        "x": x, "alpha": alpha,
        "rho": fit_contraction_rate(radii),
        "birkhoff_tau": max(birkhoff_coefficient(hmm.T[a]) for a in range(3)),
        "cylinder_radii": radii.tolist(),
        "optimal_loss_per_position": opt.tolist(),
        "entropy_rate_estimate": float(opt[-1]),
        "_data": data,
    }


def main() -> None:
    setup_style()
    summaries = [mess3_summary(x, a) for x, a in FAMILY]

    # 1. The main fractal (all prefixes of all length-L sequences).
    paper = summaries[0]
    pts = paper["_data"].beliefs.reshape(-1, 3)
    fig, ax = plt.subplots(figsize=(5, 4.6))
    draw_simplex(ax, beliefs=pts, s=0.15, title="Mess3 (x=0.05, α=0.85): exact belief states")
    for v, lab in zip(TRIANGLE, ["state 0", "state 1", "state 2"]):
        ax.annotate(lab, v, textcoords="offset points", xytext=(0, -12 if v[1] == 0 else 6), ha="center", fontsize=8)
    savefig(fig, FIG / "01_mess3_belief_fractal.png")

    # 2. The family.
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6))
    for ax, s in zip(axes.flat, summaries):
        draw_simplex(ax, beliefs=s["_data"].beliefs.reshape(-1, 3), s=0.1,
                     title=f"x={s['x']}, α={s['alpha']}   ρ≈{s['rho']:.2f}")
    fig.suptitle("Mess3 family: contraction rate ρ controls the fractal's scale structure")
    savefig(fig, FIG / "02_mess3_family.png")

    # 3. Cylinder scaling.
    fig, ax = plt.subplots(figsize=(5.5, 4))
    js = np.arange(L + 1)
    for s in summaries:
        r = np.array(s["cylinder_radii"])
        ax.semilogy(js[:-1], r[:-1], "o-", ms=3, label=f"x={s['x']}, α={s['alpha']} (ρ≈{s['rho']:.2f})")
    ax.set_xlabel("cylinder level j  (= number of most recent tokens fixed)")
    ax.set_ylabel("RMS radius of level-j cylinder")
    ax.set_title("Fine scales of the fractal are set by old tokens")
    ax.legend(fontsize=7)
    savefig(fig, FIG / "03_cylinder_scaling.png")

    # 4. RRXOR mixed-state presentation.
    hmm = rrxor()
    states = msp_states(hmm, 20)
    mean, basis = pca_basis(states)
    proj = (states - mean) @ basis.T
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.scatter(proj[:, 0], proj[:, 1], s=25, c="C3")
    ax.set_title(f"RRXOR: {len(states)} belief states (PCA of the 4-simplex)")
    ax.set_xticks([]); ax.set_yticks([])
    savefig(fig, FIG / "04_rrxor_msp.png")

    out = {
        "mess3": [{k: v for k, v in s.items() if not k.startswith("_")} for s in summaries],
        "rrxor": {"n_msp_states": int(len(states)),
                  "optimal_loss_per_position": optimal_loss_per_position(hmm, L).tolist()},
    }
    (ROOT / "results" / "theory.json").write_text(json.dumps(out, indent=2))
    for s in summaries:
        print(f"x={s['x']:<5} alpha={s['alpha']:<5} rho={s['rho']:.3f}  tau={s['birkhoff_tau']:.3f}  "
              f"h≈{s['entropy_rate_estimate']:.4f} nats")
    print("RRXOR MSP states:", len(states))


if __name__ == "__main__":
    main()
