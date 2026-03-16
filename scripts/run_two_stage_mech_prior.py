#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import csv
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.models.model import CircadianCFM
from circfm.training.engine import (
    _maybe_load_pretrain,
    _train_steps,
    build_dataloaders,
    evaluate,
)
from circfm.utils.io import config_hash, dump_json, load_yaml
from circfm.utils.seed import set_seed


def _set(d: dict[str, Any], path: str, value: Any) -> None:
    cur: Any = d
    ks = path.split(".")
    for k in ks[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[ks[-1]] = value


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-config", default=str(ROOT / "configs" / "ablations" / "plus_prc_and_entrainment_local.yaml"))
    ap.add_argument("--out-csv", default=str(ROOT / "runs" / "two_stage_mech_prior.csv"))
    ap.add_argument("--stage1-steps", type=int, default=120)
    ap.add_argument("--stage2-steps", type=int, default=40)
    ap.add_argument("--stage2-lr", type=float, default=3e-4)
    ap.add_argument("--stage2-w-mech-prior", type=float, default=0.05)
    ap.add_argument("--stage2-lowpass-window", type=int, default=60)
    ap.add_argument("--stage2-prior-on-impute-only", action="store_true")
    ap.add_argument("--stage2-smooth-mask", action="store_true")
    ap.add_argument("--stage2-mask-smooth-window", type=int, default=15)
    ap.add_argument("--stage2-enable-mech-path", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.base_config)
    cfg["exp_name"] = "two_stage_mech_prior"
    rid = config_hash(
        {
            "cfg": cfg,
            "stage1_steps": args.stage1_steps,
            "stage2_steps": args.stage2_steps,
            "stage2_lr": args.stage2_lr,
            "stage2_w_mech_prior": args.stage2_w_mech_prior,
            "stage2_lowpass_window": args.stage2_lowpass_window,
            "stage2_prior_on_impute_only": args.stage2_prior_on_impute_only,
            "stage2_smooth_mask": args.stage2_smooth_mask,
            "stage2_mask_smooth_window": args.stage2_mask_smooth_window,
        }
    )
    cfg["run_id"] = rid

    run_dir = ROOT / "runs" / f"two_stage_mech_prior-{rid}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["train"]["run_dir"] = str(run_dir)

    set_seed(int(cfg["train"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["train"].get("device", "auto") != "cpu" else "cpu")
    loaders, _ = build_dataloaders(cfg, dataset="mmash")
    model = CircadianCFM(cfg).to(device)
    _maybe_load_pretrain(model, cfg, device)

    stage1_cfg = copy.deepcopy(cfg)
    _set(stage1_cfg, "model.use_mech_residual", False)
    _set(stage1_cfg, "model.mech_prior_only", False)
    _set(stage1_cfg, "loss.use_mech_lowfreq_prior", False)
    _set(stage1_cfg, "loss.w_mech_prior", 0.0)

    opt1 = torch.optim.Adam(model.parameters(), lr=float(stage1_cfg["train"].get("lr", 1e-3)))
    _train_steps(
        model,
        loaders["train"],
        stage1_cfg,
        device,
        opt1,
        int(args.stage1_steps),
        desc="stage1",
        log_every=max(10, int(stage1_cfg["train"].get("log_every", 20))),
    )
    m1 = evaluate(model, loaders["test"], device, stage1_cfg)
    m1["stage"] = "stage1_no_mech_prior"
    m1["run_id"] = rid
    torch.save({"state_dict": model.state_dict(), "config": copy.deepcopy(stage1_cfg)}, run_dir / "checkpoint_stage1.pt")

    stage2_cfg = copy.deepcopy(cfg)
    _set(stage2_cfg, "model.use_mech_residual", bool(args.stage2_enable_mech_path))
    _set(stage2_cfg, "model.mech_prior_only", bool(args.stage2_enable_mech_path))
    _set(stage2_cfg, "loss.use_mech_lowfreq_prior", True)
    _set(stage2_cfg, "loss.w_mech_prior", float(args.stage2_w_mech_prior))
    _set(stage2_cfg, "loss.mech_prior_lowpass_window", int(args.stage2_lowpass_window))
    _set(stage2_cfg, "loss.mech_prior_on_impute_only", bool(args.stage2_prior_on_impute_only))
    _set(stage2_cfg, "loss.mech_prior_smooth_mask", bool(args.stage2_smooth_mask))
    _set(stage2_cfg, "loss.mech_prior_mask_smooth_window", int(args.stage2_mask_smooth_window))

    opt2 = torch.optim.Adam(model.parameters(), lr=float(args.stage2_lr))
    _train_steps(
        model,
        loaders["train"],
        stage2_cfg,
        device,
        opt2,
        int(args.stage2_steps),
        desc="stage2",
        log_every=max(10, int(stage2_cfg["train"].get("log_every", 20))),
    )
    m2 = evaluate(model, loaders["test"], device, stage2_cfg)
    m2["stage"] = "stage2_mech_prior_finetune"
    m2["run_id"] = rid
    torch.save({"state_dict": model.state_dict(), "config": copy.deepcopy(stage2_cfg)}, run_dir / "checkpoint_stage2.pt")

    dump_json({"stage1": m1, "stage2": m2}, run_dir / "metrics_two_stage.json")
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        fieldnames = [
            "exp_name",
            "run_id",
            "stage",
            "rmse",
            "mae",
            "imputation_rmse",
            "phase_stability",
            "fragmentation_proxy",
            "reentrainment_proxy_min",
            "phase_shift_effect",
            "stage1_steps",
            "stage2_steps",
            "stage2_lr",
            "stage2_w_mech_prior",
            "stage2_lowpass_window",
            "stage2_prior_on_impute_only",
            "stage2_smooth_mask",
            "stage2_mask_smooth_window",
            "stage2_enable_mech_path",
            "run_dir",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        common = {
            "exp_name": "two_stage_mech_prior",
            "run_id": rid,
            "stage1_steps": int(args.stage1_steps),
            "stage2_steps": int(args.stage2_steps),
            "stage2_lr": float(args.stage2_lr),
            "stage2_w_mech_prior": float(args.stage2_w_mech_prior),
            "stage2_lowpass_window": int(args.stage2_lowpass_window),
            "stage2_prior_on_impute_only": bool(args.stage2_prior_on_impute_only),
            "stage2_smooth_mask": bool(args.stage2_smooth_mask),
            "stage2_mask_smooth_window": int(args.stage2_mask_smooth_window),
            "stage2_enable_mech_path": bool(args.stage2_enable_mech_path),
            "run_dir": str(run_dir),
        }
        for row in [m1, m2]:
            w.writerow(
                {
                    **common,
                    "stage": row["stage"],
                    "rmse": row.get("rmse"),
                    "mae": row.get("mae"),
                    "imputation_rmse": row.get("imputation_rmse"),
                    "phase_stability": row.get("phase_stability"),
                    "fragmentation_proxy": row.get("fragmentation_proxy"),
                    "reentrainment_proxy_min": row.get("reentrainment_proxy_min"),
                    "phase_shift_effect": row.get("phase_shift_effect"),
                }
            )

    print(f"stage1 rmse={m1.get('rmse'):.4f} imp={m1.get('imputation_rmse'):.4f}")
    print(f"stage2 rmse={m2.get('rmse'):.4f} imp={m2.get('imputation_rmse'):.4f}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
