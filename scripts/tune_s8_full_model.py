#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    infer_subject_level_proxy_table,
    prepare_subject_level_activity_inputs,
)
from circfm.models.model import CircadianCFM
from circfm.training.engine import _set_transfer_mode, _train_steps, build_dataloaders, evaluate, train_one
from circfm.utils.io import config_hash, load_yaml


def _deep_update(cfg: dict, patch: dict) -> dict:
    out = deepcopy(cfg)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _prepare_nhanes_tables(runs_dir: Path, max_subjects: int = 0) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    anchor_csv = runs_dir / "nhanes_circadian_subject_metrics.csv"
    hourly_csv = runs_dir / "nhanes_hourly_grid.csv"
    split_csv = runs_dir / f"nhanes_subject_split_seed{DEFAULT_NHANES_SPLIT_SEED}.csv"
    if not anchor_csv.exists() or not hourly_csv.exists() or not split_csv.exists():
        raise FileNotFoundError(
            "Need NHANES metrics/hourly/split CSVs first. Run extract_nhanes_circadian_metrics.py."
        )
    return prepare_subject_level_activity_inputs(
        anchor_csv,
        hourly_csv,
        split_csv=split_csv,
        split_name="heldout_eval",
        require_anchor_complete=True,
        max_subjects=int(max_subjects),
    )


def _load_model(cfg: dict, ckpt: Path, device: torch.device) -> CircadianCFM:
    model = CircadianCFM(cfg).to(device)
    s = torch.load(ckpt, map_location=device)
    st = s.get("state_dict", s)
    model.load_state_dict(st, strict=False)
    model.eval()
    return model


def _eval_pamap2_fullft(cfg: dict, ckpt: Path, device: torch.device) -> dict:
    model = _load_model(cfg, ckpt, device)
    loaders, _ = build_dataloaders(cfg, dataset="pamap2")
    trainable = _set_transfer_mode(model, "full_finetune")
    t_opt = torch.optim.Adam(trainable, lr=float(cfg["train"].get("lr", 1e-3)))
    ft_steps = int(cfg.get("transfer", {}).get("finetune_steps", max(20, int(cfg["train"].get("max_steps", 120)) // 2)))
    _train_steps(model, loaders["train"], cfg, device, t_opt, ft_steps, desc="pamap2_full_finetune", log_every=20)
    return evaluate(model, loaders["test"], device, cfg)


def _eval_nhanes_anchor(cfg: dict, ckpt: Path, device: torch.device, anchor_df: pd.DataFrame, arr: np.ndarray, subject_ids: list[int], batch_size: int) -> dict:
    model = _load_model(cfg, ckpt, device)
    pred = infer_subject_level_proxy_table(
        model,
        arr,
        subject_ids,
        device=device,
        batch_size=int(batch_size),
    )
    m = pred.merge(anchor_df, on="SEQN", how="inner")

    def rho(px: str, ay: str) -> float:
        d = m[[px, ay]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < 3:
            return float("nan")
        r, _ = spearmanr(d[px].to_numpy(dtype=float), d[ay].to_numpy(dtype=float))
        return float(r)

    vals = [
        rho("fragmentation_proxy", "iv_hourly"), rho("fragmentation_proxy", "is_hourly"), rho("fragmentation_proxy", "ra_hourly"),
        rho("phase_stability", "iv_hourly"), rho("phase_stability", "is_hourly"), rho("phase_stability", "ra_hourly"),
    ]
    return {
        "nhanes_n": int(m["SEQN"].nunique()),
        "rho_fragmentation_ra": rho("fragmentation_proxy", "ra_hourly"),
        "rho_phase_ra": rho("phase_stability", "ra_hourly"),
        "rho_mean_abs": float(np.nanmean([abs(v) for v in vals if not math.isnan(v)])) if any(not math.isnan(v) for v in vals) else float("nan"),
    }


def _candidates() -> list[dict]:
    return [
        {"name": "base", "patch": {}},
        {"name": "prc_5e4", "patch": {"loss": {"w_prc_anticollapse": 5e-4}}},
        {"name": "ent_w0.1", "patch": {"loss": {"w_entrainment": 0.1}}},
        {"name": "ent_w0.1_nosched", "patch": {"loss": {"w_entrainment": 0.1, "use_entrainment_schedule": False}}},
        {"name": "alpha_global", "patch": {"model": {"alpha_per_subject": False}}},
        {"name": "wdis_0.1", "patch": {"loss": {"w_disentangle": 0.1}}},
        {"name": "train180", "patch": {"train": {"max_steps": 180}}},
        {"name": "ent_sched_soft", "patch": {"loss": {"use_entrainment_schedule": True, "ent_warmup_frac": 0.1, "ent_floor_scale": 0.1}}},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ablations" / "full_model.yaml"))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--nhanes-subjects-tune", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tag = args.run_tag.strip() or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"tune_s8_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")
    cfg_base = load_yaml(args.config)
    cfg_base.setdefault("transfer", {})
    cfg_base["transfer"]["run_pamap2_eval"] = False
    cfg_base["train"]["max_steps"] = int(args.max_steps)

    anchor_t, arr_t, ids_t = _prepare_nhanes_tables(ROOT / "runs", max_subjects=int(args.nhanes_subjects_tune))
    anchor_f, arr_f, ids_f = _prepare_nhanes_tables(ROOT / "runs", max_subjects=0)

    cand = _candidates()
    rows = []

    search_csv = out_root / "s8_tuning_search.csv"
    final_csv = out_root / "s8_tuning_best_full_eval.csv"

    for i, c in enumerate(cand, 1):
        cfg = _deep_update(cfg_base, c["patch"])
        rid = f"{config_hash(cfg)}-s8t{i}-{tag}"
        run_dir = out_root / "train_runs" / f"full_model-{c['name']}-{rid}"
        cfg["run_id"] = rid
        cfg["exp_name"] = "full_model"
        cfg["train"]["run_dir"] = str(run_dir)

        print(f"train full_model / {c['name']} ({rid})")
        train_one(cfg)
        ckpt = run_dir / "checkpoint.pt"

        pm = _eval_pamap2_fullft(cfg, ckpt, device)
        nh = _eval_nhanes_anchor(cfg, ckpt, device, anchor_t, arr_t, ids_t, batch_size=int(args.batch_size))

        rows.append(
            {
                "variant": c["name"],
                "run_id": rid,
                "run_dir": str(run_dir),
                "pamap2_fullft_rmse": pm.get("rmse"),
                "pamap2_fullft_impute_rmse": pm.get("imputation_rmse"),
                "nhanes_rho_mean_abs_tune": nh.get("rho_mean_abs"),
                "nhanes_n_tune": nh.get("nhanes_n"),
                "patch_json": json.dumps(c["patch"], ensure_ascii=True, sort_keys=True),
            }
        )

    sdf = pd.DataFrame(rows)
    z_rmse = (sdf["pamap2_fullft_rmse"] - sdf["pamap2_fullft_rmse"].mean()) / (sdf["pamap2_fullft_rmse"].std(ddof=0) + 1e-9)
    z_rho = (sdf["nhanes_rho_mean_abs_tune"] - sdf["nhanes_rho_mean_abs_tune"].mean()) / (sdf["nhanes_rho_mean_abs_tune"].std(ddof=0) + 1e-9)
    sdf["score"] = (-z_rmse + z_rho).astype(float)
    sdf.to_csv(search_csv, index=False)

    best = sdf.sort_values("score", ascending=False).iloc[0]
    patch = json.loads(best["patch_json"]) if isinstance(best["patch_json"], str) and best["patch_json"].strip() else {}
    cfg_best = _deep_update(cfg_base, patch)
    ckpt_best = Path(best["run_dir"]) / "checkpoint.pt"

    pm_full = _eval_pamap2_fullft(cfg_best, ckpt_best, device)
    nh_full = _eval_nhanes_anchor(cfg_best, ckpt_best, device, anchor_f, arr_f, ids_f, batch_size=int(args.batch_size))

    out = {
        "variant": best["variant"],
        "run_id": best["run_id"],
        "run_dir": best["run_dir"],
        "pamap2_fullft_rmse": pm_full.get("rmse"),
        "pamap2_fullft_impute_rmse": pm_full.get("imputation_rmse"),
        "nhanes_rho_mean_abs_full": nh_full.get("rho_mean_abs"),
        "nhanes_n_full": nh_full.get("nhanes_n"),
        "rho_fragmentation_ra_full": nh_full.get("rho_fragmentation_ra"),
        "rho_phase_ra_full": nh_full.get("rho_phase_ra"),
        "patch_json": best["patch_json"],
    }
    pd.DataFrame([out]).to_csv(final_csv, index=False)

    print(f"best variant: {out['variant']} score={best['score']:.4f}")
    print(f"saved search: {search_csv}")
    print(f"saved final: {final_csv}")


if __name__ == "__main__":
    main()
