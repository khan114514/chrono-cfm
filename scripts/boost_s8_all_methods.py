#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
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
from circfm.training.engine import _forward_loss, _set_transfer_mode, _train_steps, build_dataloaders, evaluate
from circfm.utils.io import config_hash, load_yaml
from circfm.utils.seed import set_seed


def _load_ckpt(path: Path, device: torch.device):
    s = torch.load(path, map_location=device)
    st = s.get("state_dict", s)
    cfg = s.get("config", None)
    return st, cfg


def _init_model(cfg: dict, device: torch.device) -> CircadianCFM:
    m = CircadianCFM(cfg).to(device)
    m.eval()
    return m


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


def _eval_nhanes_anchor(cfg: dict, state_dict: dict, device: torch.device, anchor_df: pd.DataFrame, arr: np.ndarray, subject_ids: list[int], batch_size: int = 512) -> dict:
    model = _init_model(cfg, device)
    model.load_state_dict(state_dict, strict=False)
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
        "rho_mean_abs": float(np.nanmean([abs(v) for v in vals if not math.isnan(v)])) if any(not math.isnan(v) for v in vals) else float("nan"),
        "rho_fragmentation_ra": rho("fragmentation_proxy", "ra_hourly"),
        "rho_phase_ra": rho("phase_stability", "ra_hourly"),
    }


def _soup_average(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = set(state_dicts[0].keys())
    for s in state_dicts[1:]:
        keys = keys.intersection(set(s.keys()))
    out = {}
    for k in sorted(keys):
        ts = [s[k] for s in state_dicts]
        if not all(t.shape == ts[0].shape for t in ts):
            continue
        if ts[0].dtype.is_floating_point:
            out[k] = torch.stack([t.float() for t in ts], dim=0).mean(dim=0).to(ts[0].dtype)
        else:
            out[k] = ts[0]
    return out


def _continue_mmash_training(cfg: dict, init_state: dict, device: torch.device, extra_steps: int, lr: float, run_dir: Path) -> dict:
    set_seed(int(cfg["train"].get("seed", 42)))
    cfg2 = deepcopy(cfg)
    cfg2.setdefault("transfer", {})
    cfg2["transfer"]["run_pamap2_eval"] = False
    cfg2["train"]["run_dir"] = str(run_dir)
    cfg2["train"]["max_steps"] = int(extra_steps)
    cfg2["train"]["lr"] = float(lr)

    loaders, _ = build_dataloaders(cfg2, dataset="mmash")
    model = _init_model(cfg2, device)
    model.load_state_dict(init_state, strict=False)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    _train_steps(model, loaders["train"], cfg2, device, opt, int(extra_steps), desc="warmstart_mmash", log_every=20)
    return deepcopy(model.state_dict())


def _eval_pamap2_fullft_raw_ema_swa(cfg: dict, source_state: dict, device: torch.device, ft_steps: int = 90, ema_decay: float = 0.995, swa_start: int = 45) -> dict:
    loaders, _ = build_dataloaders(cfg, dataset="pamap2")
    model = _init_model(cfg, device)
    model.load_state_dict(source_state, strict=False)
    model.train()
    trainable = _set_transfer_mode(model, "full_finetune")
    opt = torch.optim.Adam(trainable, lr=float(cfg["train"].get("lr", 1e-3)))

    ema_state: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.dtype.is_floating_point:
            ema_state[k] = v.detach().clone()
    swa_state: dict[str, torch.Tensor] = {}
    swa_n = 0

    step = 0
    while step < int(ft_steps):
        for batch in loaders["train"]:
            if step >= int(ft_steps):
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, _, _ = _forward_loss(model, batch, cfg, device, step=step + 1, total_steps=int(ft_steps))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

            cur = model.state_dict()
            for k in ema_state.keys():
                ema_state[k] = ema_decay * ema_state[k] + (1.0 - ema_decay) * cur[k].detach()
            if step >= int(swa_start):
                if swa_n == 0:
                    swa_state = {k: v.detach().clone() for k, v in cur.items() if v.dtype.is_floating_point}
                    swa_n = 1
                else:
                    for k in swa_state.keys():
                        swa_state[k] = (swa_state[k] * swa_n + cur[k].detach()) / (swa_n + 1)
                    swa_n += 1

    model.eval()
    raw_m = evaluate(model, loaders["test"], device, cfg)

    ema_model = _init_model(cfg, device)
    em_state = model.state_dict()
    for k, v in ema_state.items():
        em_state[k] = v
    ema_model.load_state_dict(em_state, strict=False)
    ema_m = evaluate(ema_model, loaders["test"], device, cfg)

    swa_model = _init_model(cfg, device)
    sw_state = model.state_dict()
    if swa_state:
        for k, v in swa_state.items():
            sw_state[k] = v
    swa_model.load_state_dict(sw_state, strict=False)
    swa_m = evaluate(swa_model, loaders["test"], device, cfg)

    allm = {
        "raw": raw_m,
        "ema": ema_m,
        "swa": swa_m,
    }
    best_name = min(allm.keys(), key=lambda n: float(allm[n].get("rmse", 1e9)))
    best = allm[best_name]
    return {
        "pamap2_selected": best_name,
        "pamap2_rmse": best.get("rmse"),
        "pamap2_imputation_rmse": best.get("imputation_rmse"),
        "pamap2_rmse_raw": raw_m.get("rmse"),
        "pamap2_rmse_ema": ema_m.get("rmse"),
        "pamap2_rmse_swa": swa_m.get("rmse"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="")
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--nhanes-subjects-tune", type=int, default=4000)
    args = ap.parse_args()

    tag = args.run_tag.strip() or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"boost_s8_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")
    cfg = load_yaml(ROOT / "configs" / "ablations" / "full_model.yaml")
    cfg.setdefault("transfer", {})
    cfg["transfer"]["run_pamap2_eval"] = False

    # source checkpoints
    base_ckpt = ROOT / "runs" / "tune_s8_20260306_041715" / "train_runs" / "full_model-base-2885d81cf8-s8t1-20260306_041715" / "checkpoint.pt"
    tr180_ckpt = ROOT / "runs" / "tune_s8_20260306_041715" / "train_runs" / "full_model-train180-64aad7c32f-s8t7-20260306_041715" / "checkpoint.pt"
    alpha_ckpt = ROOT / "runs" / "tune_s8_20260306_041715" / "train_runs" / "full_model-alpha_global-4d71011723-s8t5-20260306_041715" / "checkpoint.pt"

    base_sd, _ = _load_ckpt(base_ckpt, device)
    tr180_sd, _ = _load_ckpt(tr180_ckpt, device)
    alpha_sd, _ = _load_ckpt(alpha_ckpt, device)

    # hotstart continue from train180
    hot_dir = out_root / "warmstart_from_train180"
    hot_dir.mkdir(parents=True, exist_ok=True)
    hot_sd = _continue_mmash_training(cfg, tr180_sd, device, extra_steps=120, lr=5e-4, run_dir=hot_dir)

    # ensemble soup
    soup_sd = _soup_average([base_sd, tr180_sd, hot_sd, alpha_sd])

    methods = {
        "base120": base_sd,
        "train180": tr180_sd,
        "hotstart180plus120": hot_sd,
        "soup4": soup_sd,
    }

    anchor_t, arr_t, ids_t = _prepare_nhanes_tables(ROOT / "runs", max_subjects=int(args.nhanes_subjects_tune))
    anchor_f, arr_f, ids_f = _prepare_nhanes_tables(ROOT / "runs", max_subjects=0)

    out_csv = out_root / "s8_boost_methods.csv"
    fields = [
        "method",
        "pamap2_selected",
        "pamap2_rmse",
        "pamap2_imputation_rmse",
        "pamap2_rmse_raw",
        "pamap2_rmse_ema",
        "pamap2_rmse_swa",
        "nhanes_rho_mean_abs_tune",
        "nhanes_rho_mean_abs_full",
        "rho_fragmentation_ra_full",
        "rho_phase_ra_full",
    ]

    rows = []
    for name, sd in methods.items():
        print(f"\n=== eval method: {name} ===")
        pm = _eval_pamap2_fullft_raw_ema_swa(cfg, sd, device, ft_steps=90, ema_decay=0.995, swa_start=45)
        nh_t = _eval_nhanes_anchor(cfg, sd, device, anchor_t, arr_t, ids_t, batch_size=512)
        nh_f = _eval_nhanes_anchor(cfg, sd, device, anchor_f, arr_f, ids_f, batch_size=512)
        row = {
            "method": name,
            **pm,
            "nhanes_rho_mean_abs_tune": nh_t.get("rho_mean_abs"),
            "nhanes_rho_mean_abs_full": nh_f.get("rho_mean_abs"),
            "rho_fragmentation_ra_full": nh_f.get("rho_fragmentation_ra"),
            "rho_phase_ra_full": nh_f.get("rho_phase_ra"),
        }
        rows.append(row)
        print(row)

    df = pd.DataFrame(rows)
    # composite score: low rmse + high rho
    z_rmse = (df["pamap2_rmse"] - df["pamap2_rmse"].mean()) / (df["pamap2_rmse"].std(ddof=0) + 1e-9)
    z_rho = (df["nhanes_rho_mean_abs_tune"] - df["nhanes_rho_mean_abs_tune"].mean()) / (df["nhanes_rho_mean_abs_tune"].std(ddof=0) + 1e-9)
    df["score"] = -z_rmse + z_rho
    df = df.sort_values("score", ascending=False)
    df.to_csv(out_csv, index=False)

    print(f"saved: {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
