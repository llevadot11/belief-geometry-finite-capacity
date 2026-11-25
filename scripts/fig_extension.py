"""Figures for the capacity x contraction extension.

Reads results/sweep/*.json (from sweep_capacity.py) and writes
  results/figures/10_fidelity_by_lag.png      per-lag fidelity, one panel per process
  results/figures/11_error_budget.png         per-lag signal vs. error (paper process)
  results/figures/12_memory_vs_rho.png        fixed memory vs rho-dependent laws
  results/figures/13_repr_vs_loss_memory.png  representational vs behavioural memory
  results/figures/14_guaranteed_memory.png    Proposition 2 (docs/theory.md): guaranteed vs measured memory
  results/extension_summary.json
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beliefgeo.plots import savefig, setup_style

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"


def first_crossing(ys, level: float, log: bool = False) -> float:
    """Interpolated first index where a decreasing curve drops below ``level``.

    Returns len(ys) if it never does (right-censored: "remembers everything we can test").
    """
    ys = np.asarray(ys, dtype=float)
    if log:
        ys, level = np.log(np.clip(ys, 1e-300, None)), np.log(level)
    for j in range(len(ys)):
        if ys[j] < level:
            return 0.0 if j == 0 else (j - 1) + (ys[j - 1] - level) / (ys[j - 1] - ys[j])
    return float(len(ys))


def memory_count(fid) -> float:
    """Representational memory on the *count* scale: how many leading lags are resolved.

    With integer count k_int (leading lags with fidelity >= 1/2), the interpolated value
    lies in [k_int, k_int + 1): if fidelity drops below 1/2 between lag k_int - 1 and lag
    k_int, we add the fractional position of the crossing. A run that resolves every
    measurable lag is right-censored at the number of measurable lags. This is the same
    scale as J(eps) (Proposition 2) and as the behavioural memory (order k = number of
    tokens seen), so all three are directly comparable.
    """
    fid = np.asarray(fid, dtype=float)
    c = first_crossing(fid, 0.5)
    if c >= len(fid):
        return float(len(fid))  # censored
    if fid[0] < 0.5:
        return 0.0
    return c + 1.0


# Lags whose true signal is below this mean-squared size (RMS ~3e-5 in the simplex) are
# treated as unmeasurable: there the fidelity ratio error_j / signal_j becomes dominated by
# tiny residuals (values of -1e3 to -1e10 are common). This is a heuristic cutoff, not a
# precision limit; the conclusions are insensitive to it (1e-8 and 1e-10 give the same
# rejection of H_memory, see README). Masked lags are NaN, and a memory estimate that never
# crosses before the mask is right-censored there.
SIGNAL_FLOOR = 1e-9

# One-parameter rho-dependent laws k = a * u(rho). "1/|log ρ|" is the precision-budget law
# (k = log(eps/C)/log(rho)); the others are alternatives with the same number of parameters,
# used to check whether the data identify the functional form (they do not, see README).
LAWS = {
    "1/|log ρ|": lambda r: 1.0 / -np.log(r),
    "1/(1−ρ)": lambda r: 1.0 / (1.0 - r),
    "ρ/(1−ρ)": lambda r: r / (1.0 - r),
    "1/(1−ρ)²": lambda r: 1.0 / (1.0 - r) ** 2,
}


def guaranteed_and_measured(rep: dict) -> tuple[int, int, bool]:
    """Proposition 2 of docs/theory.md, checked on one representation.

    Returns (J, k_int, ok): J = number of leading lags whose signal is at least
    2 * total squared error (and measurable), k_int = number of leading measurable
    lags with fidelity >= 1/2, and ok = every lag with s_j >= 2 eps^2 has fidelity >= 1/2.
    """
    s = np.array(rep["signal"]); f = np.array(rep["fidelity"]); eps2 = rep["total_error"]
    meas = s >= SIGNAL_FLOOR
    J = 0
    while J < len(s) and meas[J] and s[J] >= 2 * eps2:
        J += 1
    k_int = 0
    while k_int < len(s) and meas[k_int] and f[k_int] >= 0.5:
        k_int += 1
    ok = bool(np.all(f[(s >= 2 * eps2) & meas] >= 0.5 - 1e-12))
    return J, k_int, ok


def main() -> None:
    setup_style()
    res = [json.loads(p.read_text()) for p in sorted((ROOT / "results" / "sweep").glob("*.json"))]
    if not res:
        raise SystemExit("no sweep results found; run scripts/sweep_capacity.py first")
    procs = sorted({(r["x"], r["alpha"]) for r in res}, key=lambda p: next(r["rho"] for r in res if (r["x"], r["alpha"]) == p))
    widths = sorted({r["d_model"] for r in res})
    wcol = dict(zip(widths, plt.cm.viridis(np.linspace(0.05, 0.85, len(widths)))))
    rho_of = {p: next(r["rho"] for r in res if (r["x"], r["alpha"]) == p) for p in procs}

    def measurable_fidelity(r, which="trained"):
        fid = np.array(r[which]["fidelity"], dtype=float)
        fid[np.array(r[which]["signal"]) < SIGNAL_FLOOR] = np.nan
        return fid

    rows = []
    for r in res:
        fid = measurable_fidelity(r)
        valid = fid[~np.isnan(fid)]
        k_repr = memory_count(valid)
        # behavioural memory: k at which the optimal order-k predictor has the model's excess loss
        k_loss = first_crossing(np.array(r["order_k_excess_loss_final_position"]),
                                max(r["excess_loss_final_position"], 1e-12), log=True)
        rows.append({k: r[k] for k in ("x", "alpha", "d_model", "seed", "rho", "n_params",
                                       "excess_loss_mean", "excess_loss_final_position")}
                    | {"eps": float(np.sqrt(r["trained"]["total_error"])), "k_repr": k_repr, "k_loss": k_loss,
                       "k_repr_untrained": memory_count(measurable_fidelity(r, "untrained")[~np.isnan(fid)]),
                       "n_measurable_lags": int(len(valid)), "fidelity": fid.tolist()})

    # ---------- 10. per-lag fidelity ----------
    fig, axes = plt.subplots(1, len(procs), figsize=(4 * len(procs), 3.6), squeeze=False, sharey=True)
    for ax, p in zip(axes[0], procs):
        for d in widths:
            F = np.array([q["fidelity"] for q in rows if (q["x"], q["alpha"]) == p and q["d_model"] == d])
            if len(F) == 0:
                continue
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m, lo, hi = np.nanmean(F, 0), np.nanmin(F, 0), np.nanmax(F, 0)
            ax.plot(m, "o-", ms=3, color=wcol[d], label=f"d_model={d}")
            if len(F) > 1:
                ax.fill_between(range(F.shape[1]), lo, hi, color=wcol[d], alpha=0.2, lw=0)
        ax.axhline(0.5, color="0.6", ls="--", lw=0.8)
        ax.set_ylim(-0.3, 1.05)
        ax.set_title(f"x={p[0]}, α={p[1]}  (ρ≈{rho_of[p]:.2f})")
        ax.set_xlabel("lag j (tokens back)")
    axes[0][0].set_ylabel("per-lag fidelity  1 − error_j / signal_j")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Which lags (= scales of the belief fractal) does the final-position representation keep?")
    savefig(fig, FIG / "10_fidelity_by_lag.png")

    # ---------- 11. error budget for the paper process ----------
    p0 = (0.05, 0.85) if (0.05, 0.85) in procs else procs[len(procs) // 2]
    fig, ax = plt.subplots(figsize=(5.6, 4))
    sig = np.array(next(r for r in res if (r["x"], r["alpha"]) == p0)["trained"]["signal"])
    ax.semilogy(sig, "k.-", lw=1.5, label="signal_j  (what lag j adds to the belief)")
    for d in widths:
        E = np.array([r["trained"]["error"] for r in res if (r["x"], r["alpha"]) == p0 and r["d_model"] == d])
        if len(E):
            ax.semilogy(np.clip(E.mean(0), 1e-12, None), "o-", ms=3, color=wcol[d], label=f"error_j, d_model={d}")
    ax.set_xlabel("lag j"); ax.set_ylabel("mean squared distance (exact, orthogonal per lag)")
    ax.set_title(f"Error budget by lag — Mess3 x={p0[0]}, α={p0[1]}")
    ax.legend(fontsize=7)
    savefig(fig, FIG / "11_error_budget.png")

    # ---------- 12. fixed memory vs rho-dependent laws (trained and untrained) ----------
    def fit_hypotheses(ax, key):
        """Fit, per width, H_memory (k = c) and each law in LAWS (k = a * u(rho)) to k = rows[key].

        One free parameter per model, fitted by grid least squares with right-censoring: if the
        representation keeps every measurable lag (k >= n_meas) we only know k* >= n_meas, so the
        residual is max(0, n_meas - prediction). For the 1/|log rho| law, a = -log(eps/C).
        """
        tests = {}
        grid = np.linspace(min(rho_of.values()) * 0.95, max(rho_of.values()) * 1.02, 50)
        for d in widths:
            R = [q for q in rows if q["d_model"] == d]
            rhos = np.array([q["rho"] for q in R]); k = np.array([q[key] for q in R])
            n_meas = np.array([q["n_measurable_lags"] for q in R], dtype=float)
            cens = k >= n_meas

            def sse(pred):
                res = np.where(cens, np.maximum(0.0, n_meas - pred), k - pred)
                return float(np.sum(res**2))

            c_grid = np.linspace(0, 30, 3001)
            sse_mem = np.array([sse(np.full_like(k, c)) for c in c_grid])
            c_hat = float(c_grid[sse_mem.argmin()])
            laws = {}
            for name, ufun in LAWS.items():
                u = ufun(rhos)
                a_grid = np.linspace(0.0, 30.0 / u.min(), 6001)  # predictions span k in [0, >= 30]
                errs = np.array([sse(a * u) for a in a_grid])
                laws[name] = {"sse": float(errs.min()), "a": float(a_grid[errs.argmin()])}
            a = -laws["1/|log ρ|"]["a"]  # k = a / log(rho) with a = log(eps/C) < 0
            tests[d] = {"sse_memory": float(sse_mem.min()),
                        "sse_by_law": {n: v["sse"] for n, v in laws.items()},
                        "c_memory": c_hat, "a_precision": a, "implied_eps_over_C": float(np.exp(a)),
                        "n_points": int(len(k)), "n_censored": int(cens.sum())}
            ax.scatter(rhos[~cens], k[~cens], color=wcol[d], s=22, edgecolor="k", lw=0.3, label=f"d_model={d}", zorder=3)
            ax.scatter(rhos[cens], k[cens], marker="^", s=40, facecolor="none", edgecolor=wcol[d], zorder=4)
            ax.plot(grid, a / np.log(grid), color=wcol[d], lw=1, alpha=0.8)
            ax.axhline(c_hat, color=wcol[d], lw=0.8, ls=":")
        ax.set_xlabel("contraction rate ρ of the process")
        ax.set_ylim(0, 13)
        return tests

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    tests = fit_hypotheses(axes[0], "k_repr")
    tests_untrained = fit_hypotheses(axes[1], "k_repr_untrained")
    axes[0].set_title("Trained models")
    axes[1].set_title("Same architecture, untrained (baseline)")
    axes[0].set_ylabel("representational memory k* (lags resolved, fidelity ≥ ½)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Dotted: H_memory (k constant).  Solid: k ∝ 1/|log ρ| (shown; see README for the other one-parameter laws).  "
                 "△ = censored", fontsize=9)
    savefig(fig, FIG / "12_memory_vs_rho.png")

    # ---------- 14. Proposition 2: guaranteed vs measured memory ----------
    guar = {"trained": [], "untrained": []}
    for r in res:
        for which in guar:
            J, k_int, ok = guaranteed_and_measured(r[which])
            guar[which].append({"rho": r["rho"], "d_model": r["d_model"], "J": J, "k_int": k_int, "ok": ok})
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
    rng_j = np.random.default_rng(0)
    for ax, which in zip(axes, guar):
        G = guar[which]
        Jv = np.array([g["J"] for g in G]) + rng_j.uniform(-0.15, 0.15, len(G))
        Kv = np.array([g["k_int"] for g in G]) + rng_j.uniform(-0.15, 0.15, len(G))
        sc = ax.scatter(Jv, Kv, c=[g["rho"] for g in G], cmap="plasma", s=22, edgecolor="k", lw=0.3)
        ax.plot([0, 10.5], [0, 10.5], color="0.5", ls="--", lw=0.8)
        ax.fill_between([0, 10.5], [0, 0], [0, 10.5], color="0.85", alpha=0.6, lw=0)
        n_bad = sum(not g["ok"] for g in G)
        ax.set_title(f"{which}: mean gap (measured − guaranteed) = {np.mean([g['k_int'] - g['J'] for g in G]):.1f} lags")
        ax.set_xlabel("guaranteed memory J(ε)  (lags with s_j ≥ 2ε²)")
        ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.5, 10.5)
    axes[0].set_ylabel("measured memory (leading lags with fidelity ≥ ½)")
    fig.colorbar(sc, ax=axes, label="contraction rate ρ")
    fig.suptitle("Proposition 2: precision forces memory (grey region = forbidden by the theorem)", fontsize=10)
    savefig(fig, FIG / "14_guaranteed_memory.png")
    guarantee_summary = {
        w: {"n": len(G), "violations": int(sum(not g["ok"] for g in G)),
            "mean_gap_lags": float(np.mean([g["k_int"] - g["J"] for g in G])),
            "max_gap_lags": int(max(g["k_int"] - g["J"] for g in G))}
        for w, G in guar.items()
    }

    # ---------- 13. representational vs behavioural memory ----------
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    kr = np.array([q["k_repr"] for q in rows]); kl = np.array([q["k_loss"] for q in rows])
    ax.scatter(kl, kr, c=[wcol[q["d_model"]] for q in rows], s=24, edgecolor="k", lw=0.3)
    ax.plot([0, 10.5], [0, 10.5], color="0.6", ls="--", lw=0.8)
    ax.set_xlim(0, 10.5); ax.set_ylim(0, 10.5)
    ax.set_xlabel("behavioural memory (tokens, from excess loss)")
    ax.set_ylabel("representational memory (lags resolved, residual stream)")
    corr = float(np.corrcoef(kl, kr)[0, 1]) if len(rows) > 2 and np.std(kl) > 0 and np.std(kr) > 0 else float("nan")
    # Pooled r is inflated by the shared dependence on rho: also report r after removing each
    # process's mean, using uncensored runs only.
    unc = [q for q in rows if q["k_repr"] < q["n_measurable_lags"]]
    dr, dl = [], []
    for p in procs:
        G = [q for q in unc if (q["x"], q["alpha"]) == p]
        if len(G) >= 2:
            dr += [q["k_repr"] - np.mean([g["k_repr"] for g in G]) for q in G]
            dl += [q["k_loss"] - np.mean([g["k_loss"] for g in G]) for q in G]
    corr_within = float(np.corrcoef(dl, dr)[0, 1]) if len(dr) > 2 else float("nan")
    ax.set_title(f"Two readouts of the final residual vector\n(pooled r = {corr:.2f}; within-process r = {corr_within:.2f})",
                 fontsize=10)
    savefig(fig, FIG / "13_repr_vs_loss_memory.png")

    summary = {"n_runs": len(rows), "hypothesis_test_by_width": tests,
               "hypothesis_test_by_width_untrained": tests_untrained,
               "pearson_repr_vs_loss": corr, "pearson_repr_vs_loss_within_process": corr_within,
               "proposition2_check": guarantee_summary, "rows": rows}
    (ROOT / "results" / "extension_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("n_runs", "hypothesis_test_by_width", "hypothesis_test_by_width_untrained",
                                              "pearson_repr_vs_loss", "pearson_repr_vs_loss_within_process",
                                              "proposition2_check")}, indent=2))


if __name__ == "__main__":
    main()
