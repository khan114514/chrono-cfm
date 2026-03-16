#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.models.model import CircadianCFM
from circfm.training.engine import _set_transfer_mode, _train_steps, build_dataloaders, evaluate
from circfm.utils.io import load_yaml


CFG_FILE = {
    "plus_phase_head": "configs/ablations/plus_phase_head.yaml",
    "plus_prc_gating": "configs/ablations/plus_prc_gating.yaml",
    "plus_entrainment_aug": "configs/ablations/plus_entrainment_aug_global.yaml",
    "plus_entrainment_aug_local": "configs/ablations/plus_entrainment_aug_local.yaml",
    "plus_mech_residual": "configs/ablations/plus_mech_residual.yaml",
    "plus_disentangle": "configs/ablations/plus_disentangle.yaml",
    "with_nhanes_pretrain": "configs/ablations/with_nhanes_pretrain.yaml",
    "full_model": "configs/ablations/full_model.yaml",
}


def _load_model(cfg: dict, ckpt: Path, device: torch.device) -> CircadianCFM:
    model = CircadianCFM(cfg).to(device)
    state = torch.load(ckpt, map_location=device)
    state_dict = state.get("state_dict", state)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True, choices=sorted(CFG_FILE.keys()))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", default="10,20,40,90")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    cfg = load_yaml(ROOT / CFG_FILE[args.exp_name])
    cfg["exp_name"] = args.exp_name
    cfg.setdefault("transfer", {})
    cfg["transfer"]["run_pamap2_eval"] = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, _ = build_dataloaders(cfg, dataset="pamap2")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        df_out = pd.read_csv(out_csv)
    else:
        df_out = pd.DataFrame()

    steps = [int(x.strip()) for x in str(args.steps).split(",") if x.strip()]
    rows: list[dict] = []
    print(f"eval exp={args.exp_name} tag={args.tag} ckpt={ckpt}")
    for ft_steps in steps:
        model = _load_model(cfg, ckpt, device)
        trainable = _set_transfer_mode(model, "full_finetune")
        opt = torch.optim.Adam(trainable, lr=float(cfg["train"].get("lr", 1e-3)))
        _train_steps(
            model,
            loaders["train"],
            cfg,
            device,
            opt,
            int(ft_steps),
            desc=f"{args.tag}_ft{ft_steps}",
            log_every=max(10, int(cfg["train"].get("log_every", 20))),
        )
        m = evaluate(model, loaders["test"], device, cfg)
        row = {
            "exp_name": args.exp_name,
            "tag": args.tag,
            "checkpoint": str(ckpt),
            "ft_steps": int(ft_steps),
            "pamap2_rmse": float(m.get("rmse", np.nan)),
            "pamap2_impute": float(m.get("imputation_rmse", np.nan)),
        }
        print(row)
        rows.append(row)

    df_new = pd.DataFrame(rows)
    df_all = pd.concat([df_out, df_new], axis=0, ignore_index=True)
    df_all.to_csv(out_csv, index=False)
    print(f"saved {out_csv}")


if __name__ == "__main__":
    main()
