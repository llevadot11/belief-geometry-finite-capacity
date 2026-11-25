"""Grid scan of Mess3 parameters used to choose the seven sweep processes.

For each (x, alpha) prints the fitted contraction rate rho of the cylinder radii and the
standard deviation of successive log-ratios ("step-std"; small = clean geometric decay).
The sweep (scripts/sweep_capacity.py) uses processes spread over rho with small step-std.
Usage:  python scripts/scan_processes.py
"""

from __future__ import annotations

import numpy as np

from beliefgeo.geometry import cylinder_radii, fit_contraction_rate
from beliefgeo.msp import all_sequences, compute_beliefs
from beliefgeo.processes import mess3

L = 10  # same context length as the sweep, so rho matches the values it reports


def main() -> None:
    seqs = all_sequences(3, L)
    rows = []
    for x in (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25):
        for a in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
            d = compute_beliefs(mess3(x, a), seqs)
            r = cylinder_radii(d.beliefs[:, -1], d.seq_probs, 3)
            step_std = float(np.std(np.diff(np.log(r[1 : L - 1]))))
            rows.append((fit_contraction_rate(r), x, a, step_std))
    for rho, x, a, sd in sorted(rows):
        print(f"rho={rho:.3f}  x={x:.2f}  alpha={a:.2f}  step-std={sd:.2f}")


if __name__ == "__main__":
    main()
