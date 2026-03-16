#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.training.engine import train_one
from circfm.utils.io import load_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    cfg["exp_name"] = cfg.get("exp_name", "smoke_test")
    cfg["train"]["device"] = "cpu"
    cfg["train"]["run_dir"] = str(ROOT / "runs" / "smoke_test")
    cfg["train"]["batch_size"] = min(8, int(cfg["train"].get("batch_size", 8)))
    cfg["data"]["window_size"] = min(120, int(cfg["data"].get("window_size", 120)))

    metrics = train_one(cfg, override_steps=10)
    print(f"smoke metrics={metrics}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
