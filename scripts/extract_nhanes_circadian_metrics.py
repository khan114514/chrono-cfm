#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    build_hourly_grid,
    build_subject_registry,
    compute_subject_metrics,
    load_nhanes_demographics,
    load_nhanes_hourly_hr_tables,
    make_subject_split,
    protocol_artifact_paths,
)


def main() -> None:
    default_paths = protocol_artifact_paths(ROOT / "runs", split_seed=DEFAULT_NHANES_SPLIT_SEED)
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhanes-root", default=str(ROOT / "data" / "nhanes"))
    ap.add_argument("--out", default=str(default_paths["anchor_csv"]))
    ap.add_argument("--out-hourly", default=str(default_paths["hourly_csv"]))
    ap.add_argument("--out-registry", default=str(default_paths["registry_csv"]))
    ap.add_argument(
        "--out-split",
        default=str(default_paths["split_csv"]),
    )
    ap.add_argument(
        "--out-anchor-eval",
        default=str(default_paths["eval_subjects_csv"]),
    )
    ap.add_argument("--split-seed", type=int, default=DEFAULT_NHANES_SPLIT_SEED)
    ap.add_argument("--max-subjects", type=int, default=0, help="0 means all")
    args = ap.parse_args()

    nhanes_root = Path(args.nhanes_root)
    raw_hr = load_nhanes_hourly_hr_tables(nhanes_root)
    hourly = build_hourly_grid(raw_hr)
    if int(args.max_subjects) > 0:
        keep = sorted(hourly["SEQN"].dropna().astype(int).unique().tolist())[: int(args.max_subjects)]
        hourly = hourly[hourly["SEQN"].isin(keep)].copy()

    subject_metrics = compute_subject_metrics(hourly)
    demographics = load_nhanes_demographics(nhanes_root)
    if int(args.max_subjects) > 0 and not demographics.empty:
        demographics = demographics[demographics["SEQN"].isin(set(hourly["SEQN"].dropna().astype(int).tolist()))].copy()

    registry = build_subject_registry(hourly, subject_metrics, demographics)
    split_df, eval_subjects, split_meta = make_subject_split(registry, split_seed=int(args.split_seed))

    enrich_cols = [
        "SEQN",
        "sex",
        "age_years",
        "age_bin",
        "has_activity_grid",
        "pretrain_eligible",
        "has_IS",
        "has_IV",
        "has_L5",
        "has_M10",
        "has_RA",
        "anchor_complete",
        "eval_eligible",
    ]
    subject_metrics = subject_metrics.merge(registry[enrich_cols], on="SEQN", how="left")

    out_metrics = Path(args.out)
    out_hourly = Path(args.out_hourly)
    out_registry = Path(args.out_registry)
    out_split = Path(args.out_split)
    out_eval = Path(args.out_anchor_eval)
    out_metrics.parent.mkdir(parents=True, exist_ok=True)

    subject_metrics.to_csv(out_metrics, index=False)
    hourly.to_csv(out_hourly, index=False)
    registry.to_csv(out_registry, index=False)
    split_df.to_csv(out_split, index=False)
    eval_subjects.to_csv(out_eval, index=False)

    print(f"saved subject metrics: {out_metrics} rows={len(subject_metrics)}")
    print(f"saved hourly grid: {out_hourly} rows={len(hourly)}")
    print(f"saved subject registry: {out_registry} rows={len(registry)}")
    print(f"saved subject split: {out_split} rows={len(split_df)}")
    print(f"saved held-out eval subjects: {out_eval} rows={len(eval_subjects)}")
    print(f"split meta: {json.dumps(split_meta.as_dict(), sort_keys=True)}")
    if len(registry):
        show = registry[
            [
                "SEQN",
                "survey_cycle",
                "sex",
                "age_bin",
                "pretrain_eligible",
                "anchor_complete",
                "eval_eligible",
            ]
        ].head(10)
        print(show.to_string(index=False))


if __name__ == "__main__":
    main()
