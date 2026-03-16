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
from circfm.training.engine import _forward_loss, _set_transfer_mode, build_dataloaders, evaluate, train_one
from circfm.utils.io import config_hash, load_yaml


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
    model = CircadianCFM(cfg).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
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
        keys &= set(s.keys())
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


def _param_groups_discriminative(model: CircadianCFM, lr_backbone: float, lr_head: float, lr_mid: float) -> list[dict]:
    pg = []
    pg.append({"params": list(model.vf.parameters()), "lr": lr_head})
    backbone = []
    for mod in [model.encoder, model.phase_head, model.circ_head, model.act_head]:
        backbone += list(mod.parameters())
    pg.append({"params": backbone, "lr": lr_backbone})
    misc = [model.prc_w, model.prc_b, model.alpha_light_global] + list(model.alpha_light_subject.parameters())
    pg.append({"params": misc, "lr": lr_mid})
    return pg


def _eval_val_rmse(model: CircadianCFM, loader, device: torch.device, cfg: dict) -> float:
    m = evaluate(model, loader, device, cfg)
    return float(m.get("rmse", 1e9))


def _two_stage_transfer(cfg: dict, source_state: dict, device: torch.device, readout_steps: int, full_steps: int, lr_backbone: float, lr_head: float, lr_mid: float, eval_every: int = 10) -> tuple[dict, dict]:
    model = CircadianCFM(cfg).to(device)
    model.load_state_dict(source_state, strict=False)
    loaders, _ = build_dataloaders(cfg, dataset="pamap2")

    # stage1 readout only
    _set_transfer_mode(model, "readout_only")
    opt1 = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr_head)
    step = 0
    model.train()
    while step < int(readout_steps):
        for batch in loaders["train"]:
            if step >= int(readout_steps):
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, _, _ = _forward_loss(model, batch, cfg, device, step=step + 1, total_steps=int(readout_steps))
            opt1.zero_grad(set_to_none=True)
            loss.backward()
            opt1.step()
            step += 1

    # stage2 full finetune + early stop on val
    _set_transfer_mode(model, "full_finetune")
    opt2 = torch.optim.Adam(_param_groups_discriminative(model, lr_backbone=lr_backbone, lr_head=lr_head, lr_mid=lr_mid))

    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    step2 = 0
    model.train()
    while step2 < int(full_steps):
        for batch in loaders["train"]:
            if step2 >= int(full_steps):
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, _, _ = _forward_loss(model, batch, cfg, device, step=step2 + 1, total_steps=int(full_steps))
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            opt2.step()
            step2 += 1

            if step2 % int(eval_every) == 0 or step2 == int(full_steps):
                model.eval()
                v = _eval_val_rmse(model, loaders["val"], device, cfg)
                if v < best_val:
                    best_val = v
                    best_state = deepcopy(model.state_dict())
                model.train()

    model.load_state_dict(best_state, strict=False)
    model.eval()
    test_metrics = evaluate(model, loaders["test"], device, cfg)
    return test_metrics, best_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ablations" / "full_model.yaml"))
    ap.add_argument("--seeds", default="41,42,43,44,45")
    ap.add_argument("--max-steps", type=int, default=180)
    ap.add_argument("--readout-steps", type=int, default=30)
    ap.add_argument("--full-steps", type=int, default=80)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--lr-mid", type=float, default=2e-4)
    ap.add_argument("--nhanes-subjects-tune", type=int, default=4000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()

    tag = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"boost_s8_multiseed_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")

    cfg_base = load_yaml(args.config)
    cfg_base.setdefault("transfer", {})
    cfg_base["transfer"]["run_pamap2_eval"] = False
    cfg_base["train"]["max_steps"] = int(args.max_steps)

    anchor_t, arr_t, ids_t = _prepare_nhanes_tables(ROOT / "runs", max_subjects=int(args.nhanes_subjects_tune))
    anchor_f, arr_f, ids_f = _prepare_nhanes_tables(ROOT / "runs", max_subjects=0)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    rows = []
    states = []

    for sd in seeds:
        cfg = deepcopy(cfg_base)
        cfg["train"]["seed"] = int(sd)
        cfg["exp_name"] = f"full_model_seed{sd}"
        rid = f"{config_hash(cfg)}-ms{sd}"
        run_dir = out_root / "train_runs" / f"full_model_seed{sd}-{rid}"
        cfg["run_id"] = rid
        cfg["train"]["run_dir"] = str(run_dir)

        print(f"\n=== train seed {sd} ===")
        train_one(cfg)
        ckpt = run_dir / "checkpoint.pt"
        st = torch.load(ckpt, map_location=device).get("state_dict", torch.load(ckpt, map_location=device))

        pm, best_state = _two_stage_transfer(
            cfg,
            st,
            device,
            readout_steps=int(args.readout_steps),
            full_steps=int(args.full_steps),
            lr_backbone=float(args.lr_backbone),
            lr_head=float(args.lr_head),
            lr_mid=float(args.lr_mid),
            eval_every=10,
        )
        nh_t = _eval_nhanes_anchor(cfg, st, device, anchor_t, arr_t, ids_t, batch_size=512)
        nh_f = _eval_nhanes_anchor(cfg, st, device, anchor_f, arr_f, ids_f, batch_size=512)

        rows.append(
            {
                "method": f"seed_{sd}",
                "seed": sd,
                "run_id": rid,
                "run_dir": str(run_dir),
                "pamap2_rmse": pm.get("rmse"),
                "pamap2_imputation_rmse": pm.get("imputation_rmse"),
                "nhanes_rho_mean_abs_tune": nh_t.get("rho_mean_abs"),
                "nhanes_rho_mean_abs_full": nh_f.get("rho_mean_abs"),
                "rho_fragmentation_ra_full": nh_f.get("rho_fragmentation_ra"),
                "rho_phase_ra_full": nh_f.get("rho_phase_ra"),
            }
        )
        states.append(st)

    # soup over seed checkpoints
    print("\n=== build and eval seed soup ===")
    soup_state = _soup_average(states)
    cfgs = deepcopy(cfg_base)
    cfgs["exp_name"] = "full_model_seed_soup"
    cfgs["run_id"] = f"soup-{tag}"

    pm_soup, _ = _two_stage_transfer(
        cfgs,
        soup_state,
        device,
        readout_steps=int(args.readout_steps),
        full_steps=int(args.full_steps),
        lr_backbone=float(args.lr_backbone),
        lr_head=float(args.lr_head),
        lr_mid=float(args.lr_mid),
        eval_every=10,
    )
    nh_t_soup = _eval_nhanes_anchor(cfgs, soup_state, device, anchor_t, arr_t, ids_t, batch_size=512)
    nh_f_soup = _eval_nhanes_anchor(cfgs, soup_state, device, anchor_f, arr_f, ids_f, batch_size=512)

    rows.append(
        {
            "method": "seed_soup",
            "seed": -1,
            "run_id": f"soup-{tag}",
            "run_dir": str(out_root / "seed_soup"),
            "pamap2_rmse": pm_soup.get("rmse"),
            "pamap2_imputation_rmse": pm_soup.get("imputation_rmse"),
            "nhanes_rho_mean_abs_tune": nh_t_soup.get("rho_mean_abs"),
            "nhanes_rho_mean_abs_full": nh_f_soup.get("rho_mean_abs"),
            "rho_fragmentation_ra_full": nh_f_soup.get("rho_fragmentation_ra"),
            "rho_phase_ra_full": nh_f_soup.get("rho_phase_ra"),
        }
    )

    df = pd.DataFrame(rows)
    z_rmse = (df["pamap2_rmse"] - df["pamap2_rmse"].mean()) / (df["pamap2_rmse"].std(ddof=0) + 1e-9)
    z_rho = (df["nhanes_rho_mean_abs_tune"] - df["nhanes_rho_mean_abs_tune"].mean()) / (df["nhanes_rho_mean_abs_tune"].std(ddof=0) + 1e-9)
    df["score"] = -z_rmse + z_rho
    df = df.sort_values("score", ascending=False)

    out_csv = out_root / "s8_multiseed_twostage.csv"
    df.to_csv(out_csv, index=False)

    print(f"saved: {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
