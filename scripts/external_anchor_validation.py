#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    HELDOUT_EVAL_SPLIT_NAME,
    ensure_seqn_column,
    filter_frame_by_split,
    filter_frame_by_subject_table,
    protocol_artifact_paths,
)


def _bh_fdr(pvals: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvals, errors="coerce")
    n = int(p.notna().sum())
    out = pd.Series(np.nan, index=p.index, dtype=float)
    if n == 0:
        return out
    s = p.dropna().sort_values()
    ranked = s * n / np.arange(1, n + 1)
    q = ranked.iloc[::-1].cummin().iloc[::-1].clip(upper=1.0)
    out.loc[q.index] = q.values
    return out


def _ols_with_covariates(df: pd.DataFrame, y: str, x: str, covars: list[str]) -> dict[str, float]:
    cols = [y, x] + covars
    work = df[cols].copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna()
    n = int(len(work))
    p = 2 + len(covars)
    if n <= p + 1:
        return {"n": float(n), "beta": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}

    yv = work[y].to_numpy(dtype=float)
    xv = work[x].to_numpy(dtype=float)
    X_parts = [np.ones((n, 1), dtype=float), xv.reshape(-1, 1)]
    for c in covars:
        X_parts.append(work[c].to_numpy(dtype=float).reshape(-1, 1))
    X = np.concatenate(X_parts, axis=1)

    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    yhat = X @ beta
    resid = yv - yhat
    dof = n - X.shape[1]
    if dof <= 0:
        return {"n": float(n), "beta": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}

    s2 = float((resid @ resid) / dof)
    xtx_inv = np.linalg.pinv(X.T @ X)
    var_b = s2 * xtx_inv
    se = float(np.sqrt(max(0.0, var_b[1, 1])))
    b = float(beta[1])
    tval = b / se if se > 1e-12 else float("nan")
    pval = float(2.0 * (1.0 - t_dist.cdf(abs(tval), dof))) if np.isfinite(tval) else float("nan")
    return {"n": float(n), "beta": b, "se": se, "t": float(tval), "p": pval}


def main() -> None:
    default_paths = protocol_artifact_paths(ROOT / "runs", split_seed=DEFAULT_NHANES_SPLIT_SEED)
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy-csv", required=True, help="Model proxy CSV with SEQN + proxy columns")
    ap.add_argument("--anchor-csv", required=True, help="Anchor CSV with SEQN + anchor columns")
    ap.add_argument("--join-key", default="SEQN")
    ap.add_argument("--proxies", default="signed_fragmentation,phase_stability")
    ap.add_argument("--anchors", default="iv_hourly,is_hourly,ra_hourly,l5_hourly,m10_hourly")
    ap.add_argument("--covars", default="total_activity_mean,wear_hours_mean_per_day")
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
    ap.add_argument("--out-prefix", default=str(ROOT / "runs" / "external_anchor"))
    args = ap.parse_args()

    join_key = args.join_key
    proxies = [x.strip() for x in args.proxies.split(",") if x.strip()]
    anchors = [x.strip() for x in args.anchors.split(",") if x.strip()]
    covars = [x.strip() for x in args.covars.split(",") if x.strip()]

    proxy_df = pd.read_csv(args.proxy_csv)
    anchor_df = pd.read_csv(args.anchor_csv)
    proxy_df = ensure_seqn_column(proxy_df)
    anchor_df = ensure_seqn_column(anchor_df)
    if "signed_fragmentation" not in proxy_df.columns and "fragmentation_proxy" in proxy_df.columns:
        proxy_df["signed_fragmentation"] = -pd.to_numeric(proxy_df["fragmentation_proxy"], errors="coerce")

    subject_csv = Path(args.subject_csv) if str(args.subject_csv).strip() else None
    split_csv = Path(args.split_csv)
    if subject_csv is not None:
        if not subject_csv.exists():
            raise FileNotFoundError(
                f"NHANES held-out subject CSV not found: {subject_csv}. Run scripts/extract_nhanes_circadian_metrics.py first."
            )
        proxy_df = filter_frame_by_subject_table(proxy_df, subject_csv)
        anchor_df = filter_frame_by_subject_table(anchor_df, subject_csv)
    else:
        if not split_csv.exists():
            raise FileNotFoundError(
                f"NHANES split CSV not found: {split_csv}. Run scripts/extract_nhanes_circadian_metrics.py first."
            )
        proxy_df = filter_frame_by_split(proxy_df, split_csv, split_name=str(args.split_name), require_anchor_complete=True)
        anchor_df = filter_frame_by_split(anchor_df, split_csv, split_name=str(args.split_name), require_anchor_complete=True)

    if join_key not in proxy_df.columns:
        raise KeyError(f"join key '{join_key}' not found in proxy csv")
    if join_key not in anchor_df.columns:
        raise KeyError(f"join key '{join_key}' not found in anchor csv")

    merged = proxy_df.merge(anchor_df, on=join_key, how="inner", suffixes=("", "_anchor"))
    if merged.empty:
        raise RuntimeError("Join produced 0 rows. Check join-key and IDs.")

    corr_rows = []
    reg_rows = []

    for p in proxies:
        if p not in merged.columns:
            continue
        for a in anchors:
            if a not in merged.columns:
                continue

            pair = merged[[p, a]].copy()
            pair[p] = pd.to_numeric(pair[p], errors="coerce")
            pair[a] = pd.to_numeric(pair[a], errors="coerce")
            pair = pair.dropna()
            n = int(len(pair))
            if n >= 3:
                rho, pval = spearmanr(pair[p].to_numpy(dtype=float), pair[a].to_numpy(dtype=float), nan_policy="omit")
            else:
                rho, pval = float("nan"), float("nan")

            corr_rows.append(
                {
                    "proxy": p,
                    "anchor": a,
                    "n": n,
                    "spearman_rho": float(rho) if np.isfinite(rho) else float("nan"),
                    "spearman_p": float(pval) if np.isfinite(pval) else float("nan"),
                }
            )

            covars_use = [c for c in covars if c in merged.columns]
            reg = _ols_with_covariates(merged, y=a, x=p, covars=covars_use)
            reg_rows.append(
                {
                    "proxy": p,
                    "anchor": a,
                    "covars": ",".join(covars_use),
                    "n": int(reg["n"]),
                    "beta": reg["beta"],
                    "se": reg["se"],
                    "t": reg["t"],
                    "p": reg["p"],
                }
            )

    corr_df = pd.DataFrame(corr_rows)
    reg_df = pd.DataFrame(reg_rows)
    if not corr_df.empty:
        corr_df["spearman_q"] = _bh_fdr(corr_df["spearman_p"])
    if not reg_df.empty:
        reg_df["q"] = _bh_fdr(reg_df["p"])

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    merged_path = Path(str(out_prefix) + "_merged.csv")
    corr_path = Path(str(out_prefix) + "_spearman.csv")
    reg_path = Path(str(out_prefix) + "_ols.csv")

    merged.to_csv(merged_path, index=False)
    corr_df.to_csv(corr_path, index=False)
    reg_df.to_csv(reg_path, index=False)

    print(f"saved merged: {merged_path} rows={len(merged)}")
    print(f"saved spearman: {corr_path} rows={len(corr_df)}")
    print(f"saved ols: {reg_path} rows={len(reg_df)}")
    if subject_csv is not None:
        print(f"subject_filter={subject_csv} join_key={join_key}")
    else:
        print(f"split_filter={split_csv} split_name={args.split_name} join_key={join_key}")

    if not corr_df.empty:
        print("\nTop |rho| correlations:")
        show = corr_df.assign(abs_rho=lambda x: x["spearman_rho"].abs()).sort_values("abs_rho", ascending=False)
        print(show[["proxy", "anchor", "n", "spearman_rho", "spearman_p", "spearman_q"]].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
