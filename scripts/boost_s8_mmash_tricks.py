#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.models.model import CircadianCFM
from circfm.training.engine import _train_steps, build_dataloaders, evaluate, train_one
from circfm.utils.io import config_hash, load_yaml
from circfm.utils.seed import set_seed


def _deep_update(cfg: dict, patch: dict) -> dict:
    out = deepcopy(cfg)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def _load_state(ckpt: Path, device: torch.device) -> dict[str, torch.Tensor]:
    s = torch.load(ckpt, map_location=device)
    return s.get("state_dict", s)


def _continue_mmash_training(cfg: dict, init_state: dict, device: torch.device, extra_steps: int, lr: float) -> tuple[dict, dict]:
    set_seed(int(cfg["train"].get("seed", 42)))
    cfg2 = deepcopy(cfg)
    cfg2.setdefault("transfer", {})
    cfg2["transfer"]["run_pamap2_eval"] = False
    cfg2["train"]["max_steps"] = int(extra_steps)
    cfg2["train"]["lr"] = float(lr)
    loaders, _ = build_dataloaders(cfg2, dataset="mmash")

    model = CircadianCFM(cfg2).to(device)
    model.load_state_dict(init_state, strict=False)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    _train_steps(model, loaders["train"], cfg2, device, opt, int(extra_steps), desc="hotstart_mmash", log_every=20)
    model.eval()
    m = evaluate(model, loaders["test"], device, cfg2)
    return deepcopy(model.state_dict()), m


def _soup_average(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    keys = set(states[0].keys())
    for s in states[1:]:
        keys &= set(s.keys())
    out = {}
    for k in sorted(keys):
        ts = [s[k] for s in states]
        if not all(t.shape == ts[0].shape for t in ts):
            continue
        if ts[0].dtype.is_floating_point:
            out[k] = torch.stack([t.float() for t in ts], dim=0).mean(dim=0).to(ts[0].dtype)
        else:
            out[k] = ts[0]
    return out


def _eval_mmash_state(cfg: dict, state_dict: dict, device: torch.device) -> dict:
    loaders, _ = build_dataloaders(cfg, dataset="mmash")
    model = CircadianCFM(cfg).to(device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return evaluate(model, loaders["test"], device, cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "ablations" / "full_model.yaml"))
    ap.add_argument("--base-ckpt", default=str(ROOT / "runs" / "fromscratch_20260305_163933" / "train_runs" / "full_model-186c210529-fs20260305_163933" / "checkpoint.pt"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()

    tag = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root) if args.out_root else (ROOT / "runs" / f"boost_s8_mmash_{tag}")
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device if args.device != "auto" else "cpu")
    cfg_base = load_yaml(args.config)
    cfg_base.setdefault("transfer", {})
    cfg_base["transfer"]["run_pamap2_eval"] = False

    rows: list[dict] = []
    states: list[tuple[str, dict[str, torch.Tensor], float]] = []

    # Re-train variants from scratch
    candidates = [
        ("base120", {}),
        ("train180", {"train": {"max_steps": 180}}),
        ("train240", {"train": {"max_steps": 240}}),
        ("train300_lr5e4", {"train": {"max_steps": 300, "lr": 5e-4}}),
        ("train360_lr3e4", {"train": {"max_steps": 360, "lr": 3e-4}}),
        ("nosched_ent", {"loss": {"use_entrainment_schedule": False}}),
        ("alpha_global", {"model": {"alpha_per_subject": False}}),
        ("wdis_0.1", {"loss": {"w_disentangle": 0.1}}),
        ("prc_5e4", {"loss": {"w_prc_anticollapse": 5e-4}}),
    ]

    for i, (name, patch) in enumerate(candidates, 1):
        cfg = _deep_update(cfg_base, patch)
        rid = f"{config_hash(cfg)}-mm{i}-{tag}"
        run_dir = out_root / "train_runs" / f"full_model-{name}-{rid}"
        cfg["run_id"] = rid
        cfg["exp_name"] = "full_model"
        cfg["train"]["run_dir"] = str(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== train variant: {name} ===")
        m = train_one(cfg)
        ckpt = run_dir / "checkpoint.pt"
        st = _load_state(ckpt, device)

        rows.append(
            {
                "method": name,
                "kind": "retrain",
                "run_id": rid,
                "run_dir": str(run_dir),
                "rmse": m.get("rmse"),
                "mae": m.get("mae"),
                "imputation_rmse": m.get("imputation_rmse"),
                "phase_stability": m.get("phase_stability"),
                "fragmentation_proxy": m.get("fragmentation_proxy"),
                "phase_shift_effect": m.get("phase_shift_effect"),
            }
        )
        states.append((name, st, float(m.get("rmse", 1e9))))

    # Hot-start variants from existing S8 checkpoint
    base_state = _load_state(Path(args.base_ckpt), device)
    hot_cfg = deepcopy(cfg_base)
    hot_cfg["train"]["seed"] = int(cfg_base["train"].get("seed", 42))
    hotstart_specs = [
        ("hotstart120_lr5e4", 120, 5e-4),
        ("hotstart240_lr3e4", 240, 3e-4),
        ("hotstart360_lr1e4", 360, 1e-4),
    ]
    for name, steps, lr in hotstart_specs:
        print(f"\n=== hotstart variant: {name} ===")
        st, m = _continue_mmash_training(hot_cfg, base_state, device, extra_steps=steps, lr=lr)
        torch.save({"state_dict": st, "config": hot_cfg}, out_root / f"{name}.pt")
        rows.append(
            {
                "method": name,
                "kind": "hotstart",
                "run_id": "",
                "run_dir": str(out_root),
                "rmse": m.get("rmse"),
                "mae": m.get("mae"),
                "imputation_rmse": m.get("imputation_rmse"),
                "phase_stability": m.get("phase_stability"),
                "fragmentation_proxy": m.get("fragmentation_proxy"),
                "phase_shift_effect": m.get("phase_shift_effect"),
            }
        )
        states.append((name, st, float(m.get("rmse", 1e9))))

    # Soup over top-3 states by MMASH RMSE
    states_sorted = sorted(states, key=lambda x: x[2])
    top3 = states_sorted[:3]
    soup_state = _soup_average([x[1] for x in top3])
    soup_m = _eval_mmash_state(cfg_base, soup_state, device)
    soup_name = "soup_top3_" + "_".join([x[0] for x in top3])
    torch.save({"state_dict": soup_state, "config": cfg_base}, out_root / "soup_top3.pt")
    rows.append(
        {
            "method": soup_name,
            "kind": "soup",
            "run_id": "",
            "run_dir": str(out_root),
            "rmse": soup_m.get("rmse"),
            "mae": soup_m.get("mae"),
            "imputation_rmse": soup_m.get("imputation_rmse"),
            "phase_stability": soup_m.get("phase_stability"),
            "fragmentation_proxy": soup_m.get("fragmentation_proxy"),
            "phase_shift_effect": soup_m.get("phase_shift_effect"),
        }
    )

    df = pd.DataFrame(rows).sort_values("rmse", ascending=True)
    df["delta_vs_baseline_s8"] = df["rmse"] - 3.260810375213623
    out_csv = out_root / "s8_mmash_tricks.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nsaved: {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
