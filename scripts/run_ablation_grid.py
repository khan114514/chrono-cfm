#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.pamap2 import pamap2_available
from circfm.training.engine import train_one
from circfm.utils.io import config_hash, load_yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "ablations"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "summary.csv"))
    args = ap.parse_args()

    cfg_dir = Path(args.config_dir)
    paths = sorted(cfg_dir.glob("*.yaml"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "exp_name",
        "run_id",
        "rmse",
        "mae",
        "imputation_rmse",
        "phase_stability",
        "fragmentation_proxy",
        "reentrainment_proxy_min",
        "synthetic_data",
        "transfer_mode",
        "pamap2_status",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for p in paths:
            cfg = load_yaml(p)
            exp = cfg.get("exp_name", p.stem)
            cfg["exp_name"] = exp
            rid = config_hash(cfg)
            cfg["run_id"] = rid
            cfg["train"]["run_dir"] = str(ROOT / "runs" / f"{exp}-{rid}")
            row = {"exp_name": exp}
            row["run_id"] = rid
            failed = False
            try:
                metrics = train_one(cfg)
                row.update(metrics)
            except Exception as e:
                failed = True
                print(f"ablation_failed {exp}: {e}")
            row["transfer_mode"] = cfg.get("transfer", {}).get("mode", "none")
            if bool(cfg.get("transfer", {}).get("run_pamap2_eval", False)):
                if pamap2_available(cfg["data"].get("pamap2_root", "data/pamap2")):
                    row["pamap2_status"] = "eval_failed" if failed else "evaluated"
                else:
                    row["pamap2_status"] = "unavailable"
            else:
                row["pamap2_status"] = "failed" if failed else "skipped"
            writer.writerow(row)
            print(f"ablation_done {exp}")

    print(f"summary saved: {out_path}")


if __name__ == "__main__":
    main()
