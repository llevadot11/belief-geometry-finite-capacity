# Belief-state geometry under finite capacity

*I came across Shai et al.'s paper and was struck by one idea: a network trained only to predict the next token ends up drawing a fractal of its own uncertainty. I decided to learn interpretability the hard way: rebuild that result from scratch, see it with my own eyes, and then push one step past it by asking what breaks when the network is too small to draw the fractal perfectly.*

This repository replicates **Shai et al. (2024), *Transformers represent belief state geometry in their residual stream*** ([arXiv:2405.15943](https://arxiv.org/abs/2405.15943)) from scratch. It then asks a follow-up question: **when a transformer is too small to represent the belief fractal exactly, what does it lose?** A short theory section explains the answer.

All quantities that can be computed exactly are computed exactly. Every length-10 sequence is enumerated (3¹⁰ = 59,049 for Mess3; 2¹⁰ for RRXOR, of which 436 have non-zero probability), together with:

* its true probability,
* its Bayesian belief,
* its Bayes-optimal next-token distribution.

Losses, probes and metrics therefore have no sampling noise.

![Mess3: belief geometry recovered from the residual stream](results/figures/mess3_main.png)

## Summary

* **Replication.** The Mess3 belief fractal is linearly decodable from the final residual stream, with R² = 0.9988 on unseen contexts. For RRXOR, concatenating all layers recovers more of the belief geometry than the final layer alone (0.708 vs 0.586), as the paper reports.
* **Extension.** A small transformer does not keep a fixed number of past tokens. It keeps the belief up to a precision floor. Because the process forgets geometrically, this floor translates into a memory length that grows with the process's contraction rate ρ (how slowly the belief forgets old tokens):
  * ρ ≈ 0.11: about 2 tokens remembered;
  * ρ ≈ 0.73: the whole 10-token context (models with d_model ≥ 8).

  This holds across 56 models (7 processes × 4 widths × 2 seeds).
* **Theory.** Any representation with mean squared error ε² must resolve (decode with fidelity ≥ ½, defined below) every lag whose signal exceeds 2ε². This explains why even untrained networks show the same dependence on ρ. What training changes is ε.

## Background

Mess3 is a hidden Markov model with 3 hidden states that emits the tokens A, B and C. It has two parameters: x sets how often the hidden state switches, and α how strongly a token reveals the state. RRXOR emits two random bits followed by their XOR (5 hidden states, 36 distinct beliefs).

An observer who knows the model keeps a *belief* η, a probability distribution over the hidden states. After each token a, the observer updates it by Bayes' rule:

η ↦ ηT⁽ᵃ⁾ / ηT⁽ᵃ⁾**1**

Here T⁽ᵃ⁾ᵢⱼ = P(emit a, move to j | in state i) and **1** is the all-ones vector.

Each update is a projective map that contracts the Hilbert projective metric (Birkhoff's theorem). The Euclidean distance is not always contracted. For Mess3, the three maps form an iterated function system, so the reachable beliefs accumulate on a self-similar fractal.

Beliefs are exactly what is needed to predict the next token optimally, so an optimal predictor must keep different beliefs apart. The finding of Shai et al. is stronger: transformers represent beliefs *linearly*, preserving their geometry.

![Exact belief sets for several Mess3 processes](results/figures/02_mess3_family.png)

## Replication

**Setup.** The configurations are `configs/mess3_paper.yaml` and `configs/rrxor.yaml`. The architecture follows Appendix A.6 of the paper:

* 4 layers and 1 attention head;
* d_model 64, d_head 8, d_mlp 256;
* context of 10 tokens;
* ReLU, pre-LayerNorm, learned positional embeddings.

That gives 143,075 parameters for Mess3 and 142,946 for RRXOR. The model is written from scratch in PyTorch (`src/beliefgeo/model.py`). For Mess3 we use the paper's matrices exactly; they correspond to x = 0.05, α = 0.85, which a test checks.

| | Mess3 | RRXOR |
|---|---|---|
| Excess loss over the Bayes-optimal predictor (exact, nats) | 1.1 × 10⁻⁴ | 1.0 × 10⁻⁴ |
| Linear probe on the final residual stream (before the last LayerNorm), held-out R² | **0.9988 ± 0.0001** | 0.586 ± 0.035 |
| Linear probe on all layers concatenated, held-out R² | — | **0.708 ± 0.023** |
| Baseline (next-token prediction × position), held-out R² | — | 0.253 ± 0.015 |
| Same probe on the untrained model (in-sample R²) | 0.946 | 0.261 |
| Shuffle control R² | 0.009 | 0.017 |

**What *held-out* means here.** The probe is fitted on a random subset of sequences. It is then evaluated only on contexts (prefixes) that never appear in that subset. The activation at a position depends only on its prefix, so evaluating on shared prefixes would leak information from the fitting set.

**How to read the numbers.**
* **Mess3: the most recent token already explains most of the belief.** It accounts for about 80% of the belief variance, so even the untrained network scores R² = 0.946, and the embedding layer of the trained one 0.828. Training matters for the fine structure of the fractal, which is what the extension below measures.
* **RRXOR: the gap between the final layer and all layers is a matter of degree.** The final layer still carries much more belief information than its next-token prediction (0.586 vs 0.253).
* **RRXOR: the held-out numbers rest on few contexts.** RRXOR has only 436 sequences with non-zero probability, which leaves about 130 unseen contexts per repeat. With the paper's 20/80 split, the 320-dimensional all-layers probe has too little data (held-out R² 0.377), so we fit on 80% of sequences instead.

**Deviations from the paper.**

| Deviation | Reason |
|---|---|
| Adam, lr 10⁻³ with cosine decay to 2%, 3·10⁴ steps (paper: SGD, lr 0.01) | CPU-only laptop. In a preliminary run (not included) with a constant learning rate the loss plateaued about 2·10⁻³ nats above optimal; decaying the rate removes this. |
| Probe weighted by the true sequence probability | Minimises the expected squared error under the data distribution. As a result, MSE values are not directly comparable to the paper's. |
| Cross-validation over unseen contexts, 10 repeats (paper: random input–activation pairs, 1000 repeats) | Avoids prefix leakage; limited compute. |
| 11 tokens sampled per training sequence, the first 10 fed to the model | Every position, including the last, gets a training signal. |
| Own transformer instead of TransformerLens | Lightweight on a CPU, with full access to the residual stream. |

![RRXOR](results/figures/rrxor_main.png)

## Extension: what does a small transformer lose?

**Scale equals time.** Sequences that share their last *j* tokens have beliefs inside a small region of the fractal, a level-*j* cylinder. Its size shrinks roughly like ρʲ; we define ρ as the fitted geometric rate at which the RMS cylinder radii shrink (`results/figures/03_cylinder_scaling.png`). Recent tokens set the coarse structure of the fractal; old tokens set the fine structure. So a model with limited precision should lose old tokens first, and how many it keeps should depend on ρ.

**An exact error budget per lag.** Let m_j(v) be the expected value of v given the last *j* tokens. Lag 0 is the most recent token. These conditional expectations form a martingale, so their increments are orthogonal. This gives an exact split over lags of both the belief b and the error e = b̂ − b, where b̂ is the linear probe's reading of the final residual stream at the last position:

* **signal:** signal_j = E‖m_{j+1}(b) − m_j(b)‖². The signals add up to Var(b).
* **error:** error_j = E‖m_{j+1}(e) − m_j(e)‖². The errors plus the squared mean error add up to E‖e‖².
* **fidelity:** fidelity_j = 1 − error_j / signal_j. Lag *j* is *resolved* if fidelity_j ≥ ½.

**Memory.** A model's memory k\* is the number of leading lags it resolves, interpolated at the point where fidelity crosses ½. If every measurable lag is resolved, k\* is right-censored: we only know it is at least that large. As a cross-check, we also compute a behavioural memory: the order *k* whose optimal order-*k* predictor matches the model's excess loss.

**Hypotheses.** We compare two kinds of explanation:
* **Fixed memory (H_memory):** each width keeps a fixed number of tokens, so k\* = c whatever the process.
* **ρ-dependent memory:** each width has a precision floor ε that, relative to the signal scale C, does not depend on the process. Since signals decay like C²ρ²ʲ, memory then grows with ρ, for example k\* = log(ε/C) / log ρ.

  We fit four one-parameter forms, k\* = a·u(ρ) with u ∈ {1/|log ρ|, 1/(1−ρ), ρ/(1−ρ), 1/(1−ρ)²}.

All fits are least squares; a censored run only constrains k\* from below.

**Design.** The sweep crosses:
* 7 Mess3 processes, with ρ ≈ 0.11, 0.19, 0.30, 0.41, 0.51, 0.60 and 0.73 (`scripts/scan_processes.py` shows how they were chosen);
* d_model ∈ {4, 8, 16, 64};
* 2 seeds.

Each model is trained for 1.5·10⁴ steps (the main runs used 3·10⁴), and the same networks before training are kept as a baseline (`scripts/sweep_capacity.py`).

### Results

![Per-lag fidelity](results/figures/10_fidelity_by_lag.png)

![Memory vs contraction rate](results/figures/12_memory_vs_rho.png)

The table gives the censored sum of squared errors of each fit for trained models, with 14 models per width (2 of them censored for d ≥ 8). The last column is the implied relative precision ε/C under the 1/|log ρ| law, for trained and then untrained models.

| d_model | fixed memory | 1/\|log ρ\| | 1/(1−ρ) | ρ/(1−ρ) | 1/(1−ρ)² | ε/C, trained → untrained |
|---|---|---|---|---|---|---|
| 4 | 82.1 | **14.67** | 16.54 | 26.83 | 31.62 | 0.058 → 0.252 |
| 8 | 116.2 | **0.94** | 11.74 | 7.05 | 1.92 | 0.016 → 0.116 |
| 16 | 107.9 | **1.08** | 9.12 | 11.74 | 3.58 | 0.013 → 0.107 |
| 64 | 107.7 | **1.69** | 9.88 | 16.68 | 8.54 | 0.009 → 0.054 |

1. **Memory depends on ρ; it is not fixed.** At each width, memory rises almost monotonically with ρ: from about 2 lags to all 10 (censored) for d ≥ 8, and from 1.7 to 8.4 for d = 4. For trained models, every ρ-dependent law beats fixed memory by a factor of at least 2.5 at every width.
2. **Which law?** For trained models, 1/|log ρ| (the form suggested by the theory below) fits best at all four widths. For untrained models, 1/(1−ρ) fits best. So we claim that memory depends on ρ, not a particular functional form.
3. **Where the error goes.** For the paper's process, the per-lag error is tiny at lag 0 (about 10⁻⁹ for d = 64). It peaks around lag 4 for d = 64 (lag 2 for narrower models), then decays much more slowly than the signal. So at old lags the error overtakes the signal, and wider models are overtaken later (`results/figures/11_error_budget.png`).
4. **Two readouts agree.** Memory read by the linear probe and memory implied by the model's own loss agree within each process (r = 0.87; `results/figures/13_repr_vs_loss_memory.png`). The pooled r = 0.966 is inflated by the shared dependence on ρ. Both readouts come from the same final residual vector, so they are not independent measurements.
5. **Untrained networks show the same pattern.** The theory says every representation must show it. Training improves the precision ε/C by 4–8×, but not uniformly:
   * the RMS error drops by a median 2.8× (range 0.45–7.7×);
   * for the fastest-forgetting process (ρ ≈ 0.11), where the belief is nearly a function of the last token, trained and untrained networks are comparably precise (at d = 64 the untrained one is even 1.4–2.2× more precise).

For untrained models the fits are, at d = 4 / 8 / 16 / 64:
* fixed memory: 16.3 / 22.4 / 20.3 / 40.9;
* 1/|log ρ|: 16.7 / 8.8 / 12.6 / 14.6;
* 1/(1−ρ): 11.7 / 1.5 / 2.5 / 1.6.

So for untrained models fixed memory is clearly rejected only from d = 8; at d = 4 it fits about as well as 1/|log ρ|.

**Caveats.**
* **One process family and two seeds.** The seven values of ρ all come from Mess3.
* **Censoring.** At ρ ≈ 0.73 the 10-token context limits the measurable memory.
* **Architecture and training settings.** All widths share one learning rate, d_mlp = 4·d_model and d_head = min(8, d_model).
* **In-sample probes.** The sweep's probes are fitted in-sample: 59,049 points and at most 65 features.
* **The fidelity metric has limits.** It attributes information by suffix, so it does not test whether one specific token is used. It also only measures linear fidelity.
* **Unmeasurable lags are excluded.** Lags with signal below 10⁻⁹ cannot be measured reliably. Changing this cutoff to 10⁻⁸ or 10⁻¹⁰ gives identical fits.

## Theory: precision forces memory

Full statements and proofs are in [`docs/theory.md`](docs/theory.md). Each one is checked numerically in `tests/test_theory_propositions.py` (Lemma 1 also in `tests/test_geometry.py`).

* **Lemma 1 (exact budget).** The belief variance, and any representation's squared error, split exactly and orthogonally over lags.
* **Proposition 2 (precision forces memory).** A representation with mean squared error ≤ ε² resolves every lag whose signal is at least 2ε². With geometrically decaying signals s_j = C²ρ²ʲ, this guarantees ⌊log(√2 ε/C)/log ρ⌋ + 1 resolved lags, which grows like 1/|log ρ|.
* **Proposition 3 (the process forgets geometrically).** For strictly positive transition matrices, s_j ≤ K τ^{2(j−1)}, where τ is Birkhoff's contraction coefficient. For Mess3, τ = |1 − 3x|/(1 − x).
* **Corollary 4 (short memory suffices).** Remembering log ε / log τ + O(1) tokens is enough to reach precision ε.

Proposition 2 holds for every representation, which is why untrained networks show the same ρ-dependence. In the sweep, models resolve on average 1.7–1.8 more lags than the guarantee (at most 5 more). The bound captures the trend but not the exact value.

![Guaranteed vs measured memory](results/figures/14_guaranteed_memory.png)

## Reproduce

```bash
uv sync && source .venv/bin/activate                  # Python 3.11, torch 2.2.2 (CPU), numpy<2
pytest -m "not slow"                                   # unit tests (~1 min)
pytest -m slow                                         # end-to-end runs of the scripts (~2 min)

python scripts/fig_theory.py                           # exact theory: figures 01–04
python scripts/train.py configs/mess3_paper.yaml && python scripts/analyze_run.py runs/mess3_paper --tag mess3
python scripts/train.py configs/rrxor.yaml && python scripts/analyze_run.py runs/rrxor --tag rrxor --all-layers --cv-train-frac 0.8
python scripts/scan_processes.py                       # how the seven sweep processes were chosen
python scripts/sweep_capacity.py && python scripts/fig_extension.py   # extension: figures 10–14 (~4 h on 2 CPU cores)
```

Trained models are written to `runs/`, which is not tracked. All figures, JSON summaries and logs are in `results/`.

## Repository layout

```
src/beliefgeo/   processes.py   HMMs (Mess3, RRXOR)
                 msp.py         exact beliefs and the Bayes-optimal loss
                 geometry.py    simplex plots, Birkhoff coefficient, cylinders, per-lag decomposition
                 model.py       the transformer
                 train.py       training and exact evaluation
                 probe.py       weighted linear probes, leak-free cross-validation, controls
                 plots.py       shared figure style
scripts/         one script per stage (see Reproduce)
configs/         one YAML file per training run
results/         figures, JSON summaries and logs
tests/           processes, geometry, model and probe, theory, end-to-end
docs/theory.md   statements and proofs
```

## Limitations

* **Scale.** Small synthetic processes, a 10-token context, one process family, one architecture family and few seeds.
* **Optimiser.** Adam rather than the paper's SGD.
* **Decodable is not the same as used.** Linear probes show what can be read from the residual stream, not what the model uses; there are no causal interventions.
* **Theory.** It gives a lower bound on memory and a worst-case forgetting rate, not the observed rate.
* **Functional form.** The exact form of the ρ-dependence is not identified.

## Related work

* **Brill and Chen (2024), an Apart Research hackathon project.** They vary weight decay and report increasingly coarse belief representations. Here we vary width, measure exactly what is lost at each lag, test fixed memory against ρ-dependent laws across seven processes, and give a supporting theory.
* **Other related work.**
  * Farrugia-Roberts (2026) studies how Mess3 representations improve over training steps.
  * Piotrowski et al. (2025) explain the attention mechanism behind belief updating.
  * Balcells et al. (2026) find belief geometry in large language models.

## References

* A. S. Shai, S. E. Marzen, L. Teixeira, A. Gietelink Oldenziel, P. M. Riechers. *Transformers represent belief state geometry in their residual stream.* arXiv:2405.15943 (2024).
* M. Piotrowski, P. M. Riechers, D. Filan, A. S. Shai. *Constrained belief updates explain geometric structures in transformer representations.* ICML 2025, arXiv:2502.01954.
* M. Farrugia-Roberts. *Structure and scale in simplicial sequence modelling.* HiLD workshop 2026, arXiv:2606.01302.
* D. Balcells et al. *Large language models develop belief state geometry in-context.* NeurIPS 2026, arXiv:2609.17376.
* A. Brill, C. Chen. *Investigating the effect of model capacity constraints on belief state representations.* Apart Research hackathon project (2024).
* S. E. Marzen, J. P. Crutchfield. *Nearly maximally predictive features and their dimensions.* Phys. Rev. E 95, 051301 (2017).
* G. Birkhoff. *Extensions of Jentzsch's theorem.* Trans. AMS (1957).
* J. E. Hutchinson. *Fractals and self-similarity.* Indiana Univ. Math. J. (1981).
