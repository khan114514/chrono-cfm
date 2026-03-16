#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    HELDOUT_EVAL_SPLIT_NAME,
    infer_subject_level_proxy_table,
    prepare_subject_level_activity_inputs,
    protocol_artifact_paths,
)
from circfm.models.model import CircadianCFM
from circfm.utils.io import load_yaml


def _load_model(config_path: Path, checkpoint_path: Path, device: torch.device) -> CircadianCFM:
    cfg = load_yaml(config_path)
    model = CircadianCFM(cfg).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    sd = state.get("state_dict", state)
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def main() -> None:
    default_paths = protocol_artifact_paths(ROOT / "runs", split_seed=DEFAULT_NHANES_SPLIT_SEED)
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly-csv", default=str(default_paths["hourly_csv"]))
    ap.add_argument("--anchor-csv", default=str(default_paths["anchor_csv"]))
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--checkpoint", default=str(ROOT / "runs" / "full_model-a7b42e52a4" / "checkpoint.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "nhanes_model_proxies.csv"))
    ap.add_argument(
        "--subject-csv",
        default=str(default_paths["eval_subjects_csv"]),
        help="Frozen held-out eval subject table; takes precedence over split filtering when present.",
    )
    ap.add_argument(
        "--split-csv",
        default=str(default_paths["split_csv"]),
    )
    ap.add_argument("--split-name", default=HELDOUT_EVAL_SPLIT_NAME)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-subjects", type=int, default=0, help="0 means all")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    device = torch.device(args.device)
    split_csv = Path(args.split_csv)
    subject_csv = Path(args.subject_csv) if str(args.subject_csv).strip() else None
    if subject_csv is not None and not subject_csv.exists():
        raise FileNotFoundError(
            f"NHANES held-out subject CSV not found: {subject_csv}. Run scripts/extract_nhanes_circadian_metrics.py first."
        )
    if subject_csv is None and not split_csv.exists():
        raise FileNotFoundError(
            f"NHANES split CSV not found: {split_csv}. Run scripts/extract_nhanes_circadian_metrics.py first."
        )
    model = _load_model(Path(args.config), Path(args.checkpoint), device)
    anchor, arr, kept_ids = prepare_subject_level_activity_inputs(
        args.anchor_csv,
        args.hourly_csv,
        subject_csv=subject_csv,
        split_csv=split_csv if subject_csv is None else None,
        split_name=str(args.split_name),
        require_anchor_complete=True,
        max_subjects=int(args.max_subjects),
    )
    res = infer_subject_level_proxy_table(
        model,
        arr,
        kept_ids,
        device=device,
        batch_size=int(args.batch_size),
    )
    total = int(len(res))
    print(
        f"proxy inference subjects={total} "
        + (f"subject_csv={subject_csv} " if subject_csv is not None else f"split_csv={split_csv} split_name={args.split_name} ")
        + f"anchor_rows={len(anchor)}"
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    print(f"saved: {out} rows={len(res)}")
    if len(res):
        print(res.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
