#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.training.engine import train_one
from circfm.utils.io import config_hash, load_yaml


TIERS = {
    "tier0_pretrain_transfer": [
        "without_nhanes_pretrain",
        "with_nhanes_pretrain",
        "pamap2_zero_shot",
        "pamap2_readout_ft",
        "pamap2_full_ft",
    ],
    "tier1_core": [
        "base_pure_cfm",
        "plus_phase_head",
        "plus_prc_gating",
        "plus_entrainment_aug_global",
        "plus_entrainment_aug_local",
        "plus_mech_residual",
        "plus_disentangle",
        "full_model",
    ],
    "tier2_input": ["no_light", "no_activity", "no_time_embedding"],
    "tier3_missing": ["mask_rate_03", "mask_rate_05"],
    "tier4_transfer_extra": ["mmash_to_pamap2_eval"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "ablations"))
    ap.add_argument("--summary", default=str(ROOT / "runs" / "task_ladder_summary.csv"))
    ap.add_argument("--max-steps", type=int, default=0, help="override max_steps if >0")
    args = ap.parse_args()

    cfg_dir = Path(args.config_dir)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "tier",
        "exp_name",
        "run_id",
        "rmse",
        "mae",
        "imputation_rmse",
        "phase_stability",
        "fragmentation_proxy",
        "reentrainment_proxy_min",
        "synthetic_data",
        "pamap2_unavailable",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for tier, names in TIERS.items():
            print(f"\n=== {tier} ===")
            for name in names:
                cfg_path = cfg_dir / f"{name}.yaml"
                if not cfg_path.exists():
                    print(f"skip missing config: {cfg_path}")
                    continue
                cfg = load_yaml(cfg_path)
                cfg["exp_name"] = name
                if tier in {"tier1_core", "tier2_input", "tier3_missing"}:
                    cfg.setdefault("transfer", {})
                    cfg["transfer"]["run_pamap2_eval"] = False
                if args.max_steps > 0:
                    cfg["train"]["max_steps"] = int(args.max_steps)
                rid = config_hash(cfg)
                cfg["run_id"] = rid
                cfg["train"]["run_dir"] = str(ROOT / "runs" / f"{name}-{rid}")
                metrics = train_one(cfg)
                row = {"tier": tier, "exp_name": name, "run_id": rid, **metrics}
                w.writerow(row)
                print(f"done {name} ({rid}): rmse={metrics.get('rmse'):.4f}")

    print(f"saved summary: {summary_path}")


if __name__ == "__main__":
    main()
