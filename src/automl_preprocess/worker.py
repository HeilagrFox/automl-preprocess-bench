from __future__ import annotations

import argparse

from .config import load_config
from .experiment import run_single
from .utils import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal single-run worker")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--series", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    specs = {spec.name: spec for spec in config.datasets}
    if args.dataset not in specs:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    path = run_single(
        config,
        specs[args.dataset],
        args.model,
        args.strategy,
        args.seed,
        args.series,
    )
    print(path)
    if read_json(path).get("status") != "success":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
