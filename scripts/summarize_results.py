#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _to_bool(s: pd.Series) -> pd.Series:
    return s.fillna(False).astype(bool) if s is not None else pd.Series(False, index=[])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--metric", default="rmse")
    ap.add_argument("--outdir", default="runs")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if "pamap2_unavailable" not in df.columns:
        df["pamap2_unavailable"] = False
    if "eval_dataset" not in df.columns:
        df["eval_dataset"] = "mmash"
    if "skipped_reason" not in df.columns:
        df["skipped_reason"] = ""

    unavailable = _to_bool(df["pamap2_unavailable"])
    transfer_like = df["exp_name"].astype(str).str.contains("pamap2|transfer", case=False, regex=True)

    # Transfer rows marked unavailable should not pollute metric ranking.
    bad_transfer = transfer_like & unavailable
    for c in ["rmse", "mae", "imputation_rmse", "phase_stability", "fragmentation_proxy", "reentrainment_proxy_min"]:
        if c in df.columns:
            df.loc[bad_transfer, c] = float("nan")
    df.loc[bad_transfer, "skipped_reason"] = df.loc[bad_transfer, "skipped_reason"].replace("", "pamap2_unavailable")

    # MMASH main table: comparable rows only.
    mmash_main = df[(df["eval_dataset"].astype(str).str.lower() == "mmash") & (~transfer_like)].copy()
    for c in [args.metric, "rmse", "mae", "imputation_rmse"]:
        if c in mmash_main.columns:
            mmash_main[c] = pd.to_numeric(mmash_main[c], errors="coerce")

    if len(mmash_main) > 0 and mmash_main[args.metric].dropna().shape[0] > 0:
        base_row = mmash_main[mmash_main["exp_name"] == "base_pure_cfm"]
        if len(base_row) > 0 and pd.notna(base_row.iloc[0].get(args.metric)):
            base = float(base_row.iloc[0][args.metric])
        else:
            base = float(mmash_main[args.metric].dropna().iloc[0])
        mmash_main[f"delta_{args.metric}"] = mmash_main[args.metric] - base
        mmash_main = mmash_main.sort_values(args.metric, ascending=True, na_position="last")
    else:
        mmash_main[f"delta_{args.metric}"] = pd.Series(dtype=float)

    # PAMAP2 transfer table.
    transfer = df[df["eval_dataset"].astype(str).str.lower() == "pamap2"].copy()
    for c in ["rmse", "mae", "imputation_rmse"]:
        if c in transfer.columns:
            transfer[c] = pd.to_numeric(transfer[c], errors="coerce")
    transfer = transfer.sort_values("rmse", ascending=True, na_position="last")

    mmash_path = outdir / "summary_mmash_main.csv"
    transfer_path = outdir / "summary_pamap2_transfer.csv"
    mmash_main.to_csv(mmash_path, index=False)
    transfer.to_csv(transfer_path, index=False)

    print(f"saved {mmash_path}")
    print(f"saved {transfer_path}")
    print("\nMMASH main (top):")
    if len(mmash_main):
        print(mmash_main[["exp_name", args.metric, f"delta_{args.metric}"]].head(20).to_string(index=False))
    else:
        print("(no comparable MMASH rows in this summary)")
    print("\nPAMAP2 transfer:")
    cols = [c for c in ["exp_name", "run_id", "rmse", "mae", "imputation_rmse", "pamap2_unavailable", "skipped_reason"] if c in transfer.columns]
    print(transfer[cols].to_string(index=False))


if __name__ == "__main__":
    main()
