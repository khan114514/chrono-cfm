#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.training.engine import train_one
from circfm.utils.io import config_hash, load_yaml


def _set(d: dict[str, Any], path: str, value: Any) -> None:
    cur: Any = d
    keys = path.split(".")
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _make_variants(base_cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    variants: list[tuple[str, dict[str, Any]]] = []

    def add(name: str, updates: dict[str, Any]) -> None:
        c = copy.deepcopy(base_cfg)
        c["exp_name"] = name
        for k, v in updates.items():
            _set(c, k, v)
        variants.append((name, c))

    add(
        "diag_control_full",
        {
            "transfer.run_pamap2_eval": False,
        },
    )
    add(
        "diag_full_minus_mech",
        {
            "transfer.run_pamap2_eval": False,
            "model.use_mech_residual": False,
            "model.mech_prior_only": False,
            "loss.use_mech_lowfreq_prior": False,
        },
    )
    add(
        "diag_full_mech_prior_lowfreq",
        {
            "transfer.run_pamap2_eval": False,
            "model.use_mech_residual": True,
            "model.mech_prior_only": True,
            "loss.use_mech_lowfreq_prior": True,
            "loss.w_mech_prior": 0.05,
            "loss.mech_prior_lowpass_window": 60,
        },
    )
    add(
        "diag_full_disentangle_lowpass60",
        {
            "transfer.run_pamap2_eval": False,
            "model.use_disentangle": True,
            "loss.disentangle_mode": "lowpass",
            "loss.disentangle_lowpass_window": 60,
            "loss.w_disentangle_circ": 1.0,
            "loss.w_disentangle_act": 1.0,
        },
    )
    for w in [1e-4, 5e-4, 1e-3]:
        add(
            f"diag_full_prc_anticollapse_{w:.0e}",
            {
                "transfer.run_pamap2_eval": False,
                "model.use_prc_gating": True,
                "loss.use_prc_anticollapse": True,
                "loss.w_prc_anticollapse": float(w),
            },
        )
    add(
        "diag_full_ent_schedule_constant",
        {
            "transfer.run_pamap2_eval": False,
            "loss.use_entrainment_schedule": False,
        },
    )
    add(
        "diag_full_ent_schedule_earlystrong_decay",
        {
            "transfer.run_pamap2_eval": False,
            "loss.use_entrainment_schedule": True,
            "loss.ent_warmup_frac": 0.2,
            "loss.ent_floor_scale": 0.2,
        },
    )
    add(
        "diag_full_imputation_weighted_2x",
        {
            "transfer.run_pamap2_eval": False,
            "loss.use_imputation_weighted_loss": True,
            "loss.imputation_weight": 2.0,
        },
    )
    return variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default=str(ROOT / "configs" / "ablations" / "full_model.yaml"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "full_model_diagnostics.csv"))
    ap.add_argument("--max-steps", type=int, default=0, help="override max_steps if >0")
    args = ap.parse_args()

    base_cfg = load_yaml(args.base_config)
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
        "phase_shift_effect",
        "synthetic_data",
        "eval_dataset",
        "use_mech_residual",
        "mech_prior_only",
        "use_mech_lowfreq_prior",
        "w_mech_prior",
        "disentangle_mode",
        "disentangle_lowpass_window",
        "use_prc_anticollapse",
        "w_prc_anticollapse",
        "use_entrainment_schedule",
        "use_imputation_weighted_loss",
        "imputation_weight",
        "run_dir",
    ]

    variants = _make_variants(base_cfg)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for exp_name, cfg in variants:
            if args.max_steps > 0:
                cfg["train"]["max_steps"] = int(args.max_steps)
            rid = config_hash(cfg)
            cfg["run_id"] = rid
            run_dir = ROOT / "runs" / f"{exp_name}-{rid}"
            cfg["train"]["run_dir"] = str(run_dir)
            metrics = train_one(cfg)
            row = {
                "exp_name": exp_name,
                "run_id": rid,
                "rmse": metrics.get("rmse"),
                "mae": metrics.get("mae"),
                "imputation_rmse": metrics.get("imputation_rmse"),
                "phase_stability": metrics.get("phase_stability"),
                "fragmentation_proxy": metrics.get("fragmentation_proxy"),
                "reentrainment_proxy_min": metrics.get("reentrainment_proxy_min"),
                "phase_shift_effect": metrics.get("phase_shift_effect"),
                "synthetic_data": metrics.get("synthetic_data"),
                "eval_dataset": metrics.get("eval_dataset"),
                "use_mech_residual": cfg["model"].get("use_mech_residual", False),
                "mech_prior_only": cfg["model"].get("mech_prior_only", False),
                "use_mech_lowfreq_prior": cfg["loss"].get("use_mech_lowfreq_prior", False),
                "w_mech_prior": cfg["loss"].get("w_mech_prior", ""),
                "disentangle_mode": cfg["loss"].get("disentangle_mode", "full"),
                "disentangle_lowpass_window": cfg["loss"].get("disentangle_lowpass_window", ""),
                "use_prc_anticollapse": cfg["loss"].get("use_prc_anticollapse", False),
                "w_prc_anticollapse": cfg["loss"].get("w_prc_anticollapse", ""),
                "use_entrainment_schedule": cfg["loss"].get("use_entrainment_schedule", False),
                "use_imputation_weighted_loss": cfg["loss"].get("use_imputation_weighted_loss", False),
                "imputation_weight": cfg["loss"].get("imputation_weight", ""),
                "run_dir": str(run_dir.relative_to(ROOT)),
            }
            writer.writerow(row)
            print(
                f"done {exp_name} ({rid}) "
                + f"rmse={metrics.get('rmse', float('nan')):.4f} "
                + f"imputation_rmse={metrics.get('imputation_rmse', float('nan')):.4f}"
            )

    print(f"saved summary: {out_path}")


if __name__ == "__main__":
    main()
