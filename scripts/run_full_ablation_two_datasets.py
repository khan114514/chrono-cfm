#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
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
    protocol_artifact_paths,
)
from circfm.models.model import CircadianCFM
from circfm.training.engine import _set_transfer_mode, _train_steps, build_dataloaders, evaluate, train_one
from circfm.utils.io import config_hash, load_yaml


DEFAULT_EXCLUDE = {
    "pamap2_zero_shot",
    "pamap2_readout_ft",
    "pamap2_full_ft",
    "mmash_to_pamap2_eval",
}


def _prepare_nhanes_tables(runs_dir: Path) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    paths = protocol_artifact_paths(runs_dir, split_seed=DEFAULT_NHANES_SPLIT_SEED)
    anchor_csv = paths["anchor_csv"]
    hourly_csv = paths["hourly_csv"]
    registry_csv = paths["registry_csv"]
    split_csv = paths["split_csv"]
    eval_subjects_csv = paths["eval_subjects_csv"]

    if not anchor_csv.exists() or not hourly_csv.exists() or not registry_csv.exists() or not split_csv.exists() or not eval_subjects_csv.exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "extract_nhanes_circadian_metrics.py"),
                "--nhanes-root",
                str(ROOT / "data" / "nhanes"),
                "--out",
                str(anchor_csv),
                "--out-hourly",
                str(hourly_csv),
                "--out-registry",
                str(registry_csv),
                "--out-split",
                str(split_csv),
                "--out-anchor-eval",
                str(eval_subjects_csv),
            ],
            check=True,
        )
    return prepare_subject_level_activity_inputs(
        anchor_csv,
        hourly_csv,
        subject_csv=eval_subjects_csv,
        require_anchor_complete=True,
    )


def _load_model(cfg: dict, ckpt: Path, device: torch.device) -> CircadianCFM:
    model = CircadianCFM(cfg).to(device)
    s = torch.load(ckpt, map_location=device)
    st = s.get("state_dict", s)
    model.load_state_dict(st, strict=False)
    model.eval()
    return model


def _eval_pamap2_modes(cfg: dict, ckpt: Path, device: torch.device) -> list[dict]:
    rows: list[dict] = []
    modes = ["zero_shot", "readout_only", "full_finetune"]
    loaders, _ = build_dataloaders(cfg, dataset="pamap2")

    for mode in modes:
        model = _load_model(cfg, ckpt, device)
        if mode != "zero_shot":
            trainable = _set_transfer_mode(model, mode)
            t_opt = torch.optim.Adam(trainable, lr=float(cfg["train"].get("lr", 1e-3)))
            ft_steps = int(cfg.get("transfer", {}).get("finetune_steps", max(20, int(cfg["train"].get("max_steps", 120)) // 2)))
            _train_steps(
                model,
                loaders["train"],
                cfg,
                device,
                t_opt,
                ft_steps,
                desc=f"pamap2_{mode}",
                log_every=max(10, int(cfg["train"].get("log_every", 20))),
            )
        m = evaluate(model, loaders["test"], device, cfg)
        rows.append({"transfer_mode": mode, **m})
    return rows


def _eval_nhanes_anchor(
    cfg: dict,
    ckpt: Path,
    device: torch.device,
    anchor_df: pd.DataFrame,
    arr: np.ndarray,
    subject_ids: list[int],
    batch_size: int = 512,
) -> dict:
    model = _load_model(cfg, ckpt, device)
    pred = infer_subject_level_proxy_table(
        model,
        arr,
        subject_ids,
        device=device,
        batch_size=int(batch_size),
    )
    m = pred.merge(anchor_df, on="SEQN", how="inner")

    def rho_col(px: str, ay: str) -> tuple[float, float, int]:
        d = m[[px, ay]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < 3:
            return float("nan"), float("nan"), int(len(d))
        r, p = spearmanr(d[px].to_numpy(dtype=float), d[ay].to_numpy(dtype=float))
        return float(r), float(p), int(len(d))

    out = {}
    anchors = ["iv_hourly", "is_hourly", "ra_hourly", "l5_hourly", "m10_hourly"]
    for px in ["fragmentation_proxy", "phase_stability"]:
        for ay in anchors:
            r, p, nn = rho_col(px, ay)
            out[f"rho_{px}_{ay}"] = r
            out[f"p_{px}_{ay}"] = p
            out[f"n_{px}_{ay}"] = nn

    out["n_subjects"] = int(m["SEQN"].nunique())
    out["rho_mean_abs"] = float(
        np.nanmean(
            [
                abs(out.get("rho_fragmentation_proxy_iv_hourly", np.nan)),
                abs(out.get("rho_fragmentation_proxy_is_hourly", np.nan)),
                abs(out.get("rho_fragmentation_proxy_ra_hourly", np.nan)),
                abs(out.get("rho_phase_stability_iv_hourly", np.nan)),
                abs(out.get("rho_phase_stability_is_hourly", np.nan)),
                abs(out.get("rho_phase_stability_ra_hourly", np.nan)),
            ]
        )
    )
    return out


def _exp_paths(config_dir: Path, include: list[str] | None) -> list[Path]:
    paths = sorted(config_dir.glob("*.yaml"))
    by_exp: dict[str, Path] = {}
    for p in paths:
        cfg = load_yaml(p)
        exp = str(cfg.get("exp_name", p.stem))
        if exp in DEFAULT_EXCLUDE:
            continue
        by_exp[exp] = p

    if include is None:
        return [by_exp[k] for k in sorted(by_exp.keys())]

    ordered: list[Path] = []
    for exp in include:
        if exp in by_exp:
            ordered.append(by_exp[exp])
        else:
            print(f"warn: include exp_name missing in config-dir: {exp}")
    return ordered


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default=str(ROOT / "configs" / "ablations"))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--include", default="", help="comma-separated exp_name whitelist")
    ap.add_argument("--resume", action="store_true", help="skip training if checkpoint already exists in out-root")
    ap.add_argument("--run-tag", default="", help="fixed tag used in run_id suffix and default out-root naming")
    args = ap.parse_args()

    tag = args.run_tag.strip() or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"fromscratch_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)
    train_root = out_root / "train_runs"
    train_root.mkdir(parents=True, exist_ok=True)

    include = [x.strip() for x in args.include.split(",") if x.strip()] or None
    cfg_paths = _exp_paths(Path(args.config_dir), include)
    if not cfg_paths:
        raise RuntimeError("No configs selected")

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    anchor_df, nh_arr, nh_ids = _prepare_nhanes_tables(ROOT / "runs")

    mmash_csv = out_root / "ablation_mmash_full.csv"
    pamap2_csv = out_root / "ablation_pamap2_full.csv"
    nhanes_csv = out_root / "ablation_nhanes_full.csv"
    three_csv = out_root / "ablation_three_datasets_core.csv"

    mmash_fields = [
        "exp_name",
        "run_id",
        "run_dir",
        "rmse",
        "mae",
        "imputation_rmse",
        "phase_stability",
        "fragmentation_proxy",
        "reentrainment_proxy_min",
        "phase_shift_effect",
        "synthetic_data",
        "eval_dataset",
    ]

    pamap2_fields = [
        "exp_name",
        "run_id",
        "run_dir",
        "transfer_mode",
        "rmse",
        "mae",
        "imputation_rmse",
        "phase_stability",
        "fragmentation_proxy",
        "reentrainment_proxy_min",
        "phase_shift_effect",
    ]

    nhanes_fields = ["exp_name", "run_id", "run_dir", "n_subjects", "rho_mean_abs"]
    for px in ["fragmentation_proxy", "phase_stability"]:
        for ay in ["iv_hourly", "is_hourly", "ra_hourly", "l5_hourly", "m10_hourly"]:
            nhanes_fields += [f"rho_{px}_{ay}", f"p_{px}_{ay}", f"n_{px}_{ay}"]

    core_rows: list[dict[str, float | str | bool]] = []
    mmash_core: dict[str, dict] = {}
    pamap2_fullft_core: dict[str, dict] = {}
    nhanes_core: dict[str, dict] = {}
    ordered_exps: list[str] = []

    with (
        mmash_csv.open("w", newline="", encoding="utf-8") as f0,
        pamap2_csv.open("w", newline="", encoding="utf-8") as f1,
        nhanes_csv.open("w", newline="", encoding="utf-8") as f2,
    ):
        w0 = csv.DictWriter(f0, fieldnames=mmash_fields, extrasaction="ignore")
        w1 = csv.DictWriter(f1, fieldnames=pamap2_fields, extrasaction="ignore")
        w2 = csv.DictWriter(f2, fieldnames=nhanes_fields, extrasaction="ignore")
        w0.writeheader()
        w1.writeheader()
        w2.writeheader()

        for p in cfg_paths:
            cfg = load_yaml(p)
            exp = str(cfg.get("exp_name", p.stem))
            ordered_exps.append(exp)
            cfg["exp_name"] = exp
            base_rid = config_hash(cfg)
            rid = f"{base_rid}-fs{tag}"

            cfg.setdefault("transfer", {})
            cfg["transfer"]["run_pamap2_eval"] = False
            if args.max_steps > 0:
                cfg["train"]["max_steps"] = int(args.max_steps)

            run_dir = train_root / f"{exp}-{rid}"
            cfg["run_id"] = rid
            cfg["train"]["run_dir"] = str(run_dir)

            ckpt = run_dir / "checkpoint.pt"
            train_metrics: dict | None = None
            if args.resume and ckpt.exists():
                print(f"\n=== resume {exp} ({rid}) using existing checkpoint ===")
                metrics_path = run_dir / "metrics.json"
                if metrics_path.exists():
                    train_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                else:
                    print(f"warn: metrics.json missing under {run_dir}, run eval-on-mmash fallback")
                    model = _load_model(cfg, ckpt, device)
                    mm_loaders, _ = build_dataloaders(cfg, dataset="mmash")
                    train_metrics = evaluate(model, mm_loaders["test"], device, cfg)
            else:
                print(f"\n=== train {exp} ({rid}) ===")
                train_metrics = train_one(cfg)
                print(f"train done rmse={train_metrics.get('rmse')} run_dir={run_dir}")
                if not ckpt.exists():
                    raise FileNotFoundError(f"checkpoint not found: {ckpt}")

            if train_metrics is None:
                train_metrics = {}
            mm_row = {"exp_name": exp, "run_id": rid, "run_dir": str(run_dir), **train_metrics}
            w0.writerow(mm_row)
            f0.flush()
            mmash_core[exp] = mm_row

            print(f"eval pamap2 modes for {exp}")
            for row in _eval_pamap2_modes(cfg, ckpt, device):
                out_row = {"exp_name": exp, "run_id": rid, "run_dir": str(run_dir), **row}
                w1.writerow(out_row)
                f1.flush()
                if str(row.get("transfer_mode", "")) == "full_finetune":
                    pamap2_fullft_core[exp] = out_row

            print(f"eval nhanes anchor for {exp}")
            nhr = _eval_nhanes_anchor(cfg, ckpt, device, anchor_df, nh_arr, nh_ids, batch_size=int(args.batch_size))
            out_row2 = {"exp_name": exp, "run_id": rid, "run_dir": str(run_dir), **nhr}
            w2.writerow(out_row2)
            f2.flush()
            nhanes_core[exp] = out_row2

    for exp in ordered_exps:
        mm = mmash_core.get(exp, {})
        pm = pamap2_fullft_core.get(exp, {})
        nh = nhanes_core.get(exp, {})
        row = {
            "exp_name": exp,
            "run_id": str(mm.get("run_id", pm.get("run_id", nh.get("run_id", "na")))),
            "run_dir": str(mm.get("run_dir", pm.get("run_dir", nh.get("run_dir", "")))),
            "mmash_rmse": mm.get("rmse", np.nan),
            "mmash_imputation_rmse": mm.get("imputation_rmse", np.nan),
            "pamap2_fullft_rmse": pm.get("rmse", np.nan),
            "pamap2_fullft_imputation_rmse": pm.get("imputation_rmse", np.nan),
            "nhanes_rho_mean_abs": nh.get("rho_mean_abs", np.nan),
        }
        core_rows.append(row)

    three_df = pd.DataFrame(core_rows)
    if not three_df.empty:
        prev_mm = three_df["mmash_rmse"].shift(1)
        prev_pm = three_df["pamap2_fullft_rmse"].shift(1)
        prev_nh = three_df["nhanes_rho_mean_abs"].shift(1)

        three_df["delta_mmash_rmse"] = three_df["mmash_rmse"] - prev_mm
        three_df["delta_pamap2_fullft_rmse"] = three_df["pamap2_fullft_rmse"] - prev_pm
        three_df["delta_nhanes_rho_mean_abs"] = three_df["nhanes_rho_mean_abs"] - prev_nh

        three_df["improved_mmash"] = three_df["mmash_rmse"] < prev_mm
        three_df["improved_pamap2_fullft"] = three_df["pamap2_fullft_rmse"] < prev_pm
        three_df["improved_nhanes"] = three_df["nhanes_rho_mean_abs"] > prev_nh
        three_df.loc[three_df.index[0], ["improved_mmash", "improved_pamap2_fullft", "improved_nhanes"]] = True
        three_df["improved_all_three"] = (
            three_df["improved_mmash"] & three_df["improved_pamap2_fullft"] & three_df["improved_nhanes"]
        )
    three_df.to_csv(three_csv, index=False)

    print(f"saved mmash table: {mmash_csv}")
    print(f"saved pamap2 table: {pamap2_csv}")
    print(f"saved nhanes table: {nhanes_csv}")
    print(f"saved three-dataset core table: {three_csv}")
    if not three_df.empty:
        n_ok = int(three_df["improved_all_three"].sum())
        print(f"three-dataset monotonic passes: {n_ok}/{len(three_df)} rows")


if __name__ == "__main__":
    main()
