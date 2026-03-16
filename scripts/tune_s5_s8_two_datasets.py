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
            "Need NHANES metrics/hourly/split CSVs first. Run extract_nhanes_circadian_metrics.py"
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
    _train_steps(
        model,
        loaders["train"],
        cfg,
        device,
        t_opt,
        ft_steps,
        desc="pamap2_full_finetune",
        log_every=max(10, int(cfg["train"].get("log_every", 20))),
    )
    return evaluate(model, loaders["test"], device, cfg)


def _eval_nhanes_anchor(cfg: dict, ckpt: Path, device: torch.device, anchor_df: pd.DataFrame, arr: np.ndarray, subject_ids: list[int], batch_size: int = 512) -> dict:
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
        rho("fragmentation_proxy", "iv_hourly"),
        rho("fragmentation_proxy", "is_hourly"),
        rho("fragmentation_proxy", "ra_hourly"),
        rho("phase_stability", "iv_hourly"),
        rho("phase_stability", "is_hourly"),
        rho("phase_stability", "ra_hourly"),
    ]
    return {
        "nhanes_n": int(m["SEQN"].nunique()),
        "rho_fragmentation_ra": rho("fragmentation_proxy", "ra_hourly"),
        "rho_phase_ra": rho("phase_stability", "ra_hourly"),
        "rho_mean_abs": float(np.nanmean([abs(v) for v in vals if not math.isnan(v)])) if any(not math.isnan(v) for v in vals) else float("nan"),
    }


def _build_candidates() -> dict[str, list[dict]]:
    return {
        "plus_mech_residual": [
            {"name": "base", "patch": {}},
            {"name": "lr5e4", "patch": {"train": {"lr": 5e-4}}},
            {"name": "mech_prior_0.02", "patch": {"loss": {"use_mech_lowfreq_prior": True, "w_mech_prior": 0.02, "mech_prior_lowpass_window": 60}}},
            {"name": "mech_prior_0.05", "patch": {"loss": {"use_mech_lowfreq_prior": True, "w_mech_prior": 0.05, "mech_prior_lowpass_window": 60}}},
        ],
        "plus_disentangle": [
            {"name": "base", "patch": {}},
            {"name": "wdis_0.1", "patch": {"loss": {"w_disentangle": 0.1}}},
            {"name": "wdis_0.3", "patch": {"loss": {"w_disentangle": 0.3}}},
            {"name": "lowpass_mode", "patch": {"loss": {"disentangle_mode": "lowpass", "disentangle_lowpass_window": 60}}},
        ],
        "with_nhanes_pretrain": [
            {"name": "base", "patch": {}},
            {"name": "lr5e4", "patch": {"train": {"lr": 5e-4}}},
            {"name": "ent_sched", "patch": {"loss": {"use_entrainment_schedule": True, "ent_warmup_frac": 0.2, "ent_floor_scale": 0.2}}},
            {"name": "went_0.1", "patch": {"loss": {"w_entrainment": 0.1}}},
        ],
        "full_model": [
            {"name": "base", "patch": {}},
            {"name": "prc_5e4", "patch": {"loss": {"w_prc_anticollapse": 5e-4}}},
            {"name": "lr5e4", "patch": {"train": {"lr": 5e-4}}},
            {"name": "wdis_0.3", "patch": {"loss": {"w_disentangle": 0.3}}},
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "ablations"))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--nhanes-subjects-tune", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tag = args.run_tag.strip() or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"tune_s5s8_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    anchor_t, arr_t, ids_t = _prepare_nhanes_tables(ROOT / "runs", max_subjects=int(args.nhanes_subjects_tune))
    anchor_f, arr_f, ids_f = _prepare_nhanes_tables(ROOT / "runs", max_subjects=0)

    candidates = _build_candidates()

    search_csv = out_root / "s5s8_tuning_search.csv"
    best_csv = out_root / "s5s8_tuning_best_full_eval.csv"

    search_fields = [
        "stage", "variant", "exp_name", "run_id", "run_dir",
        "pamap2_fullft_rmse", "pamap2_fullft_impute_rmse", "nhanes_rho_mean_abs_tune", "nhanes_n_tune",
        "score", "patch_json",
    ]
    best_fields = [
        "stage", "variant", "exp_name", "run_id", "run_dir",
        "pamap2_fullft_rmse", "pamap2_fullft_impute_rmse", "nhanes_rho_mean_abs_full", "nhanes_n_full",
        "rho_fragmentation_ra_full", "rho_phase_ra_full", "patch_json",
    ]

    rows = []

    with search_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=search_fields)
        w.writeheader()

        for stage, vars_ in candidates.items():
            cfg_base = load_yaml(Path(args.config_dir) / f"{stage}.yaml")
            cfg_base.setdefault("transfer", {})
            cfg_base["transfer"]["run_pamap2_eval"] = False
            cfg_base["train"]["max_steps"] = int(args.max_steps)

            print(f"\n=== stage {stage} ===")
            for i, v in enumerate(vars_, 1):
                cfg = _deep_update(cfg_base, v["patch"])
                cfg["exp_name"] = stage
                rid = f"{config_hash(cfg)}-t{i}-{tag}"
                run_dir = out_root / "train_runs" / f"{stage}-{v['name']}-{rid}"
                cfg["run_id"] = rid
                cfg["train"]["run_dir"] = str(run_dir)

                print(f"train {stage} / {v['name']} ({rid})")
                train_one(cfg)
                ckpt = run_dir / "checkpoint.pt"

                pm = _eval_pamap2_fullft(cfg, ckpt, device)
                nh = _eval_nhanes_anchor(cfg, ckpt, device, anchor_t, arr_t, ids_t, batch_size=int(args.batch_size))

                row = {
                    "stage": stage,
                    "variant": v["name"],
                    "exp_name": stage,
                    "run_id": rid,
                    "run_dir": str(run_dir),
                    "pamap2_fullft_rmse": pm.get("rmse"),
                    "pamap2_fullft_impute_rmse": pm.get("imputation_rmse"),
                    "nhanes_rho_mean_abs_tune": nh.get("rho_mean_abs"),
                    "nhanes_n_tune": nh.get("nhanes_n"),
                    "score": float("nan"),
                    "patch_json": json.dumps(v["patch"], ensure_ascii=True, sort_keys=True),
                }
                rows.append(row)

            sdf = pd.DataFrame([r for r in rows if r["stage"] == stage])
            z_rmse = (sdf["pamap2_fullft_rmse"] - sdf["pamap2_fullft_rmse"].mean()) / (sdf["pamap2_fullft_rmse"].std(ddof=0) + 1e-9)
            z_rho = (sdf["nhanes_rho_mean_abs_tune"] - sdf["nhanes_rho_mean_abs_tune"].mean()) / (sdf["nhanes_rho_mean_abs_tune"].std(ddof=0) + 1e-9)
            sdf["score"] = (-z_rmse + z_rho).astype(float)

            for _, rr in sdf.iterrows():
                idx = next(i for i, x in enumerate(rows) if x["run_id"] == rr["run_id"])
                rows[idx]["score"] = float(rr["score"])

            top = sdf.sort_values("score", ascending=False).iloc[0]
            print(f"best {stage}: {top['variant']} score={top['score']:.4f} rmse={top['pamap2_fullft_rmse']:.4f} rho={top['nhanes_rho_mean_abs_tune']:.4f}")

        for r in rows:
            w.writerow(r)

    search_df = pd.DataFrame(rows)
    best_rows = []

    with best_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=best_fields)
        w.writeheader()

        for stage in sorted(search_df["stage"].unique().tolist()):
            sub = search_df[search_df["stage"] == stage].sort_values("score", ascending=False)
            best = sub.iloc[0]
            cfg = load_yaml(Path(args.config_dir) / f"{stage}.yaml")
            patch = json.loads(best["patch_json"]) if isinstance(best["patch_json"], str) and best["patch_json"].strip() else {}
            cfg = _deep_update(cfg, patch)
            cfg.setdefault("transfer", {})
            cfg["transfer"]["run_pamap2_eval"] = False
            cfg["train"]["max_steps"] = int(args.max_steps)
            run_dir = Path(str(best["run_dir"]))
            ckpt = run_dir / "checkpoint.pt"

            pm = _eval_pamap2_fullft(cfg, ckpt, device)
            nh = _eval_nhanes_anchor(cfg, ckpt, device, anchor_f, arr_f, ids_f, batch_size=int(args.batch_size))

            row = {
                "stage": stage,
                "variant": best["variant"],
                "exp_name": stage,
                "run_id": best["run_id"],
                "run_dir": str(run_dir),
                "pamap2_fullft_rmse": pm.get("rmse"),
                "pamap2_fullft_impute_rmse": pm.get("imputation_rmse"),
                "nhanes_rho_mean_abs_full": nh.get("rho_mean_abs"),
                "nhanes_n_full": nh.get("nhanes_n"),
                "rho_fragmentation_ra_full": nh.get("rho_fragmentation_ra"),
                "rho_phase_ra_full": nh.get("rho_phase_ra"),
                "patch_json": best["patch_json"],
            }
            w.writerow(row)
            best_rows.append(row)
            print(f"final best {stage}: variant={row['variant']} full_rho={row['nhanes_rho_mean_abs_full']:.4f} full_rmse={row['pamap2_fullft_rmse']:.4f}")

    print(f"saved search: {search_csv}")
    print(f"saved best full eval: {best_csv}")


if __name__ == "__main__":
    main()
