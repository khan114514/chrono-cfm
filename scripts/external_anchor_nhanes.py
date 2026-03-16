#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes import ShiftContrastiveDataset
from circfm.metrics.external_anchor import bootstrap_spearman, circadian_is_iv, l5_m10_ra
from circfm.metrics.metrics import circular_phase_stability, fragmentation_proxy
from circfm.models.model import CircadianCFM
from circfm.utils.io import load_yaml


def _decode_seqn_from_window(x: np.ndarray) -> str:
    # NHANES loader currently returns activity-only windows.
    # Use deterministic hash key for row identity.
    v = np.asarray(x[: min(64, x.size)], dtype=np.float64)
    return f"win_{abs(hash(v.tobytes())) % (10**10):010d}"


@torch.no_grad()
def _model_metrics(model: CircadianCFM, activity: np.ndarray, device: torch.device) -> tuple[float, float]:
    x = torch.tensor(activity, dtype=torch.float32, device=device)[None, :]
    b, t = x.shape
    zeros = torch.zeros_like(x)
    minute = torch.arange(t, device=device, dtype=torch.float32) % 1440.0
    ang = 2.0 * np.pi * minute / 1440.0
    cond: dict[str, Any] = {
        "activity": x,
        "light": zeros,
        "tod_sin": torch.sin(ang)[None, :].expand(b, t),
        "tod_cos": torch.cos(ang)[None, :].expand(b, t),
        "missing_mask_obs": zeros,
        "hr_obs": zeros,
        "subject_id": torch.zeros(b, dtype=torch.long, device=device),
    }
    out = model(zeros, torch.zeros(b, device=device), cond)
    frag = fragmentation_proxy(out.phi_sin, out.phi_cos)
    stab = circular_phase_stability(out.phi_sin, out.phi_cos)
    return float(frag), float(stab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--checkpoint", required=True, help="checkpoint.pt from a trained run")
    ap.add_argument("--nhanes-root", default=str(ROOT / "data" / "nhanes"))
    ap.add_argument("--window-min", type=int, default=7 * 1440)
    ap.add_argument("--stride-min", type=int, default=1440)
    ap.add_argument("--max-windows", type=int, default=300)
    ap.add_argument("--out-windows", default=str(ROOT / "runs" / "external_anchor_nhanes_windows.csv"))
    ap.add_argument("--out-summary", default=str(ROOT / "runs" / "external_anchor_nhanes_summary.csv"))
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CircadianCFM(cfg).to(device)
    s = torch.load(args.checkpoint, map_location=device)
    st = s.get("state_dict", s)
    model.load_state_dict(st, strict=False)
    model.eval()

    ds = ShiftContrastiveDataset(
        root=args.nhanes_root,
        window_min=int(args.window_min),
        stride_min=int(args.stride_min),
        max_shift_min=int(cfg.get("augment", {}).get("max_shift_min", 120)),
        allow_synthetic=False,
    )
    n = min(len(ds.windows), int(args.max_windows))
    rows: list[dict[str, float | str]] = []
    for i in range(n):
        x = np.asarray(ds.windows[i], dtype=np.float64)
        is_val, iv_val = circadian_is_iv(x, period=1440)
        l5, m10, ra = l5_m10_ra(x, period=1440)
        frag, stab = _model_metrics(model, x.astype(np.float32), device)
        rows.append(
            {
                "window_id": _decode_seqn_from_window(x),
                "n_min": float(x.size),
                "IS": is_val,
                "IV": iv_val,
                "L5": l5,
                "M10": m10,
                "RA": ra,
                "model_fragmentation_proxy": frag,
                "model_phase_stability": stab,
            }
        )
        if (i + 1) % 50 == 0 or i == 0:
            print(f"processed {i + 1}/{n}")

    out_w = Path(args.out_windows)
    out_w.parent.mkdir(parents=True, exist_ok=True)
    with out_w.open("w", newline="", encoding="utf-8") as f:
        fn = [
            "window_id",
            "n_min",
            "IS",
            "IV",
            "L5",
            "M10",
            "RA",
            "model_fragmentation_proxy",
            "model_phase_stability",
        ]
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(rows)

    pairs = [
        ("model_fragmentation_proxy", "IV"),
        ("model_fragmentation_proxy", "RA"),
        ("model_phase_stability", "IS"),
        ("model_phase_stability", "RA"),
    ]
    srows = []
    for a, b in pairs:
        rho, p, lo, hi = bootstrap_spearman(
            [r[a] for r in rows],
            [r[b] for r in rows],
            n_boot=500,
            seed=42,
        )
        srows.append(
            {
                "x": a,
                "y": b,
                "n": int(sum(np.isfinite([r[a] for r in rows]) & np.isfinite([r[b] for r in rows]))),
                "spearman_rho": rho,
                "p_value": p,
                "ci95_low": lo,
                "ci95_high": hi,
            }
        )

    out_s = Path(args.out_summary)
    with out_s.open("w", newline="", encoding="utf-8") as f:
        fn = ["x", "y", "n", "spearman_rho", "p_value", "ci95_low", "ci95_high"]
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(srows)

    print(f"saved {out_w}")
    print(f"saved {out_s}")


if __name__ == "__main__":
    main()
