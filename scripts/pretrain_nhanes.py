#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes import ShiftContrastiveDataset
from circfm.data.nhanes_subjects import DEFAULT_NHANES_SPLIT_SEED, PRETRAIN_SPLIT_NAME, subject_ids_for_split
from circfm.models.model import CircadianCFM
from circfm.utils.io import load_yaml
from circfm.utils.seed import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=str(ROOT / "runs" / "nhanes_pretrain.pt"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument(
        "--split-csv",
        default=str(ROOT / "runs" / f"nhanes_subject_split_seed{DEFAULT_NHANES_SPLIT_SEED}.csv"),
    )
    ap.add_argument("--split-name", default=PRETRAIN_SPLIT_NAME)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg["train"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_csv = Path(args.split_csv)
    if not split_csv.exists():
        raise FileNotFoundError(
            f"NHANES split CSV not found: {split_csv}. Run scripts/extract_nhanes_circadian_metrics.py first."
        )
    split_subject_ids = subject_ids_for_split(
        split_csv,
        split_name=str(args.split_name),
        require_anchor_complete=False,
    )
    if not split_subject_ids:
        raise RuntimeError(f"No NHANES subjects found for split={args.split_name} in {split_csv}")

    ds = ShiftContrastiveDataset(
        root=cfg.get("data", {}).get("nhanes_root"),
        window_min=int(cfg.get("data", {}).get("window_size", 24 * 60)),
        stride_min=max(30, int(cfg.get("data", {}).get("stride", 120))),
        max_shift_min=int(cfg.get("augment", {}).get("max_shift_min", 120)),
        allow_synthetic=bool(args.allow_synthetic),
        split_csv=split_csv,
        split_name=str(args.split_name),
    )
    dl = DataLoader(ds, batch_size=16, shuffle=True)
    print(
        "nhanes_pretrain_dataset "
        + f"windows={len(ds)} synthetic={getattr(ds, 'synthetic', False)} "
        + f"subjects_in_split={len(split_subject_ids)} "
        + f"subjects_filtered={len(getattr(ds, 'allowed_subject_ids', []))} "
        + f"split_csv={split_csv} split_name={args.split_name}"
    )

    model = CircadianCFM(cfg).to(device)
    opt = torch.optim.Adam(list(model.encoder.parameters()) + list(model.phase_head.parameters()), lr=1e-3)

    step = 0
    while step < args.steps:
        for x, xs, shift in dl:
            x = x.to(device)
            xs = xs.to(device)
            b, t = x.shape
            zeros = torch.zeros_like(x)
            cond = {
                "activity": x,
                "light": zeros,
                "tod_sin": torch.sin(torch.linspace(0, 6.28, t, device=device))[None, :].expand(b, t),
                "tod_cos": torch.cos(torch.linspace(0, 6.28, t, device=device))[None, :].expand(b, t),
                "missing_mask_obs": zeros,
                "hr_obs": zeros,
                "subject_id": torch.zeros(b, dtype=torch.long, device=device),
            }
            cond_s = dict(cond)
            cond_s["activity"] = xs

            out = model(zeros, torch.zeros(b, device=device), cond)
            out_s = model(zeros, torch.zeros(b, device=device), cond_s)
            phi = torch.atan2(out.phi_sin, out.phi_cos).mean(dim=1)
            phi_s = torch.atan2(out_s.phi_sin, out_s.phi_cos).mean(dim=1)

            target = shift.to(device) * 2 * torch.pi / 1440.0
            loss = (1 - torch.cos((phi_s - phi) - target)).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            step += 1
            if step % 20 == 0 or step == 1:
                print(f"pretrain step={step} loss={loss.item():.6f}")
            if step >= args.steps:
                break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, args.out)
    print(f"saved pretrain: {args.out}")


if __name__ == "__main__":
    main()
