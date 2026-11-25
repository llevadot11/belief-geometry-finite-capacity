"""Train a transformer from a YAML config.

Usage:  python scripts/train.py configs/mess3_paper.yaml [--steps N] [--out DIR] [--set key=value ...]
"""

from __future__ import annotations

import argparse

import yaml

from beliefgeo.train import TrainConfig, train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--steps", type=int)
    p.add_argument("--out")
    p.add_argument("--seed", type=int)
    p.add_argument("--set", nargs="*", default=[], help="model overrides, e.g. d_model=16")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.out is not None:
        cfg["out_dir"] = args.out
    if args.seed is not None:
        cfg["seed"] = args.seed
    for kv in args.set:
        k, v = kv.split("=")
        cfg.setdefault("model", {})[k] = int(v)
    train(TrainConfig.from_dict(cfg))


if __name__ == "__main__":
    main()
