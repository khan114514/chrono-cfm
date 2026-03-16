#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.training.engine import train_one
from circfm.utils.io import config_hash, load_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    exp = cfg.get("exp_name", Path(args.config).stem)
    rid = config_hash(cfg)
    cfg["run_id"] = rid
    cfg["train"]["run_dir"] = str(ROOT / "runs" / f"{exp}-{rid}")
    metrics = train_one(cfg)
    print(f"done exp={exp} run_id={rid} metrics={metrics}")


if __name__ == "__main__":
    main()
