#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pyedflib
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.metrics.external_anchor import bootstrap_spearman, hypnogram_sleep_metrics
from circfm.metrics.metrics import circular_phase_stability, fragmentation_proxy
from circfm.models.model import CircadianCFM
from circfm.utils.io import load_yaml


def _record_id(path: Path) -> str:
    name = path.name
    return name.replace("-Hypnogram.edf", "").replace(".edf", "")


@torch.no_grad()
def _model_metrics_from_activity(
    model: CircadianCFM,
    activity: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    x = torch.tensor(activity, dtype=torch.float32, device=device)[None, :]
    b, t = x.shape
    zeros = torch.zeros_like(x)
    minute = torch.arange(t, device=device, dtype=torch.float32) % 1440.0
    ang = 2.0 * np.pi * minute / 1440.0
    cond = {
        "activity": x,
        "light": zeros,
        "tod_sin": torch.sin(ang)[None, :].expand(b, t),
        "tod_cos": torch.cos(ang)[None, :].expand(b, t),
        "missing_mask_obs": zeros,
        "hr_obs": zeros,
        "subject_id": torch.zeros(b, dtype=torch.long, device=device),
    }
    out = model(zeros, torch.zeros(b, device=device), cond)
    return fragmentation_proxy(out.phi_sin, out.phi_cos), circular_phase_stability(out.phi_sin, out.phi_cos)


def _activity_from_hypnogram(
    onsets_sec: np.ndarray,
    durations_sec: np.ndarray,
    labels: list[str],
    target_minutes: int = 1440,
) -> np.ndarray:
    wake_tokens = {"Sleep stage W", "W", "Wake"}
    act = np.zeros(int(target_minutes), dtype=np.float32)
    for on, dur, lab in zip(onsets_sec, durations_sec, labels):
        s = str(lab).strip()
        val = 1.0 if s in wake_tokens else 0.0
        i0 = int(max(0, np.floor(float(on) / 60.0)))
        i1 = int(min(target_minutes, np.ceil(float(on + dur) / 60.0)))
        if i1 > i0:
            act[i0:i1] = val
    # Light smoothing to avoid pure binary artifacts.
    k = 15
    pad = np.pad(act, (k // 2, k - 1 - k // 2), mode="edge")
    cs = np.cumsum(np.concatenate([[0.0], pad]))
    return ((cs[k:] - cs[:-k]) / float(k)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep-root", default=str(ROOT / "data" / "physionet" / "sleep-cassette"))
    ap.add_argument("--out-nights", default=str(ROOT / "runs" / "external_anchor_sleepedf_nights.csv"))
    ap.add_argument("--out-summary", default=str(ROOT / "runs" / "external_anchor_sleepedf_summary.csv"))
    ap.add_argument("--config", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument(
        "--model-metrics-csv",
        default="",
        help="optional csv with columns: record_id,model_fragmentation_proxy,model_phase_stability",
    )
    args = ap.parse_args()

    root = Path(args.sleep_root)
    hyp_files = sorted(root.glob("*Hypnogram.edf"))
    if not hyp_files:
        raise RuntimeError(f"no hypnogram files under {root}")

    rows = []
    for hp in hyp_files:
        with pyedflib.EdfReader(str(hp)) as f:
            on, dur, ann = f.readAnnotations()
        labels = [a.decode("utf-8", errors="ignore") if isinstance(a, bytes) else str(a) for a in ann]
        m = hypnogram_sleep_metrics(np.asarray(on, dtype=np.float64), np.asarray(dur, dtype=np.float64), labels)
        if not m:
            continue
        rows.append({"record_id": _record_id(hp), **m})

    model_map: dict[str, dict[str, float]] = {}
    if args.model_metrics_csv:
        import pandas as pd

        dfm = pd.read_csv(args.model_metrics_csv)
        for _, r in dfm.iterrows():
            rid = str(r.get("record_id", ""))
            if not rid:
                continue
            model_map[rid] = {
                "model_fragmentation_proxy": float(r.get("model_fragmentation_proxy", np.nan)),
                "model_phase_stability": float(r.get("model_phase_stability", np.nan)),
            }
    elif args.config and args.checkpoint:
        cfg = load_yaml(args.config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = CircadianCFM(cfg).to(device)
        s = torch.load(args.checkpoint, map_location=device)
        st = s.get("state_dict", s)
        model.load_state_dict(st, strict=False)
        model.eval()
        for hp in hyp_files:
            rid = _record_id(hp)
            with pyedflib.EdfReader(str(hp)) as f:
                on, dur, ann = f.readAnnotations()
            labels = [a.decode("utf-8", errors="ignore") if isinstance(a, bytes) else str(a) for a in ann]
            act = _activity_from_hypnogram(np.asarray(on, dtype=np.float64), np.asarray(dur, dtype=np.float64), labels)
            frag, stab = _model_metrics_from_activity(model, act, device)
            model_map[rid] = {
                "model_fragmentation_proxy": float(frag),
                "model_phase_stability": float(stab),
            }

    out_rows = []
    for r in rows:
        rid = r["record_id"]
        add = model_map.get(rid, {})
        out_rows.append({**r, **add})

    out_n = Path(args.out_nights)
    out_n.parent.mkdir(parents=True, exist_ok=True)
    with out_n.open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for row in out_rows for k in row.keys()})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)

    summary = []
    if model_map:
        pairs = [
            ("model_fragmentation_proxy", "waso_min"),
            ("model_fragmentation_proxy", "awakenings_per_hour"),
            ("model_phase_stability", "sleep_efficiency"),
        ]
        for a, b in pairs:
            x = [float(r.get(a, np.nan)) for r in out_rows]
            y = [float(r.get(b, np.nan)) for r in out_rows]
            rho, p, lo, hi = bootstrap_spearman(x, y, n_boot=500, seed=42)
            n = int(np.sum(np.isfinite(x) & np.isfinite(y)))
            summary.append({"x": a, "y": b, "n": n, "spearman_rho": rho, "p_value": p, "ci95_low": lo, "ci95_high": hi})

    out_s = Path(args.out_summary)
    with out_s.open("w", newline="", encoding="utf-8") as f:
        fn = ["x", "y", "n", "spearman_rho", "p_value", "ci95_low", "ci95_high"]
        w = csv.DictWriter(f, fieldnames=fn)
        w.writeheader()
        w.writerows(summary)

    print(f"records={len(out_rows)}")
    print(f"saved {out_n}")
    print(f"saved {out_s}")


if __name__ == "__main__":
    main()
