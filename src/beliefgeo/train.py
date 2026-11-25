"""Training loop: next-token prediction on sequences sampled from an HMM.

Deviation from the paper (documented in the README): Shai et al. train with SGD
(lr 0.01, batch 64) for "10^6 epochs". On a laptop CPU we use Adam (implemented as
AdamW with weight decay 0, which is identical) with cosine decay, which reaches the
Bayes-optimal loss in far fewer steps. Evaluation is *exact*: the expected loss is
computed over all V**L sequences weighted by their true probabilities, and
compared with the Bayes-optimal loss from :mod:`beliefgeo.msp`.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .model import Transformer, TransformerConfig
from .msp import exact_dataset, optimal_loss_per_position
from .processes import HMM, mess3, rrxor

__all__ = ["TrainConfig", "make_process", "train", "load_run", "exact_loss_per_position"]


@dataclass
class TrainConfig:
    process: dict = field(default_factory=lambda: {"name": "mess3", "x": 0.05, "alpha": 0.85})
    model: dict = field(default_factory=dict)  # overrides for TransformerConfig
    steps: int = 20_000
    batch_size: int = 64
    optimizer: str = "adam"  # "adam" or "sgd"
    lr: float = 1e-3
    lr_schedule: str = "cosine"  # "constant" or "cosine" (decay to lr_min_frac * lr)
    lr_min_frac: float = 0.02
    weight_decay: float = 0.0
    seed: int = 0
    n_checkpoints: int = 12  # log-spaced checkpoints (plus step 0 and final)
    log_every: int = 250
    out_dir: str = "runs/default"

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        return cls(**d)


def make_process(spec: dict) -> HMM:
    spec = dict(spec)
    name = spec.pop("name")
    if name == "mess3":
        return mess3(**spec)
    if name == "rrxor":
        return rrxor(**spec)
    raise ValueError(f"unknown process {name!r}")


@torch.no_grad()
def exact_loss_per_position(model: Transformer, tokens: torch.Tensor, weights: torch.Tensor,
                            next_probs: torch.Tensor, batch: int = 8192) -> np.ndarray:
    """Expected next-token cross-entropy at every position, computed exactly.

    For a context ``w`` of length t+1 the expected loss is
    ``sum_a P(a | w) * (-log q(a | w))``, where ``P(a | w)`` are the Bayesian
    next-token probabilities. Averaging over all contexts weighted by ``P(w)``
    gives the exact expected loss with no sampling noise, for all ``n_ctx``
    positions (including the last one).
    """
    model.eval()
    total = torch.zeros(tokens.shape[1], dtype=torch.float64)
    for i in range(0, len(tokens), batch):
        logq = model(tokens[i : i + batch]).log_softmax(-1).double()
        ce = -(next_probs[i : i + batch] * logq).sum(-1)  # (B, L)
        total += (ce * weights[i : i + batch, None]).sum(0)
    model.train()
    return (total / weights.sum()).numpy()


def cosine_lr_factor(step: int, steps: int, min_frac: float) -> float:
    """Learning-rate multiplier: cosine decay from 1 at step 0 to ``min_frac`` at ``steps``."""
    return min_frac + (1 - min_frac) * 0.5 * (1 + np.cos(np.pi * min(step, steps) / steps))


def _checkpoint_steps(steps: int, n: int) -> list[int]:
    pts = np.unique(np.round(np.logspace(1, np.log10(steps), n)).astype(int))
    return sorted({0, *pts.tolist(), steps})


def train(cfg: TrainConfig, verbose: bool = True) -> Path:
    out = Path(cfg.out_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    hmm = make_process(cfg.process)
    mcfg = TransformerConfig(vocab_size=hmm.vocab_size, **cfg.model)
    model = Transformer(mcfg)

    # Exact evaluation set: every context of length n_ctx with its probability and
    # the Bayesian next-token distribution at each position.
    data = exact_dataset(hmm, mcfg.n_ctx)
    eval_tokens = torch.from_numpy(data.tokens)
    eval_w = torch.from_numpy(data.seq_probs)
    eval_next = torch.from_numpy(data.next_probs)
    optimal = optimal_loss_per_position(hmm, mcfg.n_ctx)

    if cfg.optimizer == "adam":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(cfg.optimizer)
    if cfg.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr_factor(s, cfg.steps, cfg.lr_min_frac))
    elif cfg.lr_schedule == "constant":
        sched = None
    else:
        raise ValueError(cfg.lr_schedule)

    meta = {"train_config": asdict(cfg), "model_config": mcfg.to_dict(), "n_params": model.n_params(),
            "process": hmm.name, "optimal_loss_per_position": optimal.tolist(),
            "optimal_loss_mean": float(optimal.mean())}
    (out / "config.json").write_text(json.dumps(meta, indent=2))

    ckpts = set(_checkpoint_steps(cfg.steps, cfg.n_checkpoints))
    log_f = open(out / "metrics.jsonl", "w")
    chunk = 200  # sample this many batches at once (cheaper in NumPy)
    buffer: np.ndarray | None = None
    t0 = time.time()
    running = None
    for step in range(cfg.steps + 1):
        if step in ckpts:
            per_pos = exact_loss_per_position(model, eval_tokens, eval_w, eval_next)
            rec = {"step": step, "exact_loss": float(per_pos.mean()),
                   "excess_loss": float(per_pos.mean() - optimal.mean()),
                   "loss_per_position": per_pos.tolist(), "time_s": time.time() - t0}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            torch.save(model.state_dict(), out / "checkpoints" / f"step_{step:08d}.pt")
            if verbose:
                print(f"[ckpt] step {step:>7d}  exact loss {rec['exact_loss']:.5f}  "
                      f"excess {rec['excess_loss']:.2e}  ({rec['time_s']:.0f}s)", flush=True)
        if step == cfg.steps:
            break
        if buffer is None or step % chunk == 0:
            # n_ctx + 1 tokens: the model sees the first n_ctx and every position
            # (including the last) is trained to predict the following token.
            L1 = mcfg.n_ctx + 1
            buffer = hmm.sample(cfg.batch_size * chunk, L1, rng).reshape(chunk, cfg.batch_size, L1)
        seq = torch.from_numpy(buffer[step % chunk])
        logits = model(seq[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, hmm.vocab_size), seq[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if verbose and step % cfg.log_every == 0:
            print(f"step {step:>7d}  train loss (ema) {running:.4f}", flush=True)
    log_f.close()
    torch.save(model.state_dict(), out / "model.pt")
    return out


def load_run(run_dir: str | Path, step: int | None = None) -> tuple[Transformer, dict]:
    """Load a trained model (final weights, or a given checkpoint step) and its metadata."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "config.json").read_text())
    model = Transformer(TransformerConfig(**meta["model_config"]))
    path = run_dir / "model.pt" if step is None else run_dir / "checkpoints" / f"step_{step:08d}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model, meta
