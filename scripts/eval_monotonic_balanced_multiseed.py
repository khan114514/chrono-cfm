from __future__ import annotations

import argparse
import copy
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    infer_subject_level_proxy_table,
    prepare_subject_level_activity_inputs,
    protocol_artifact_paths,
)
from circfm.models.model import CircadianCFM
from circfm.training.engine import _set_transfer_mode, _train_steps, build_dataloaders, evaluate
from circfm.utils.seed import set_seed


def _resolve_checkpoint(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = ROOT / p
    if p.suffix == ".pt":
        return p
    return p / "checkpoint.pt"


def _parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    if not out:
        raise ValueError("no seeds provided")
    return out


def _parse_ft_steps(tag: str, cfg: dict[str, Any]) -> int:
    m = re.search(r"ft(\d+)", str(tag))
    if m:
        return int(m.group(1))
    transfer = cfg.get("transfer", {})
    if isinstance(transfer, dict) and transfer.get("finetune_steps", None) is not None:
        return int(transfer["finetune_steps"])
    return max(20, int(cfg.get("train", {}).get("max_steps", 120)) // 2)


def _numeric_metric_rows(
    *,
    dataset: str,
    stage: str,
    exp_name: str,
    direction: str,
    seed: int,
    tag: str,
    run_id: str,
    checkpoint: str,
    metric_dict: dict[str, Any],
    ft_steps: int | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base = {
        "dataset": dataset,
        "stage": stage,
        "exp_name": exp_name,
        "direction": direction,
        "seed": int(seed),
        "tag": tag,
        "run_id": run_id,
        "checkpoint": checkpoint,
        "ft_steps": (np.nan if ft_steps is None else int(ft_steps)),
    }
    for k, v in metric_dict.items():
        if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
            row = dict(base)
            row["metric_name"] = str(k)
            row["metric_value"] = float(v)
            rows.append(row)
    return rows


def _prepare_nhanes_tables(runs_dir: Path) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    paths = protocol_artifact_paths(runs_dir, split_seed=DEFAULT_NHANES_SPLIT_SEED)
    anchor_csv = paths["anchor_csv"]
    hourly_csv = paths["hourly_csv"]
    split_csv = paths["split_csv"]
    eval_subjects_csv = paths["eval_subjects_csv"]
    if not anchor_csv.exists() or not hourly_csv.exists() or not split_csv.exists() or not eval_subjects_csv.exists():
        raise FileNotFoundError(
            "Need NHANES metrics/hourly/split CSVs first. Run extract_nhanes_circadian_metrics.py."
        )
    return prepare_subject_level_activity_inputs(
        anchor_csv,
        hourly_csv,
        subject_csv=eval_subjects_csv,
        require_anchor_complete=True,
    )


def _eval_nhanes_anchor(
    model: CircadianCFM,
    device: torch.device,
    anchor_df: pd.DataFrame,
    arr: np.ndarray,
    subject_ids: list[int],
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    pred = infer_subject_level_proxy_table(
        model,
        arr,
        subject_ids,
        device=device,
        batch_size=int(batch_size),
    )
    m = pred.merge(anchor_df, on="SEQN", how="inner")

    def _rho(px: str, ay: str) -> float:
        d = m[[px, ay]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(d) < 3:
            return float("nan")
        r, _ = spearmanr(d[px].to_numpy(dtype=float), d[ay].to_numpy(dtype=float))
        return float(r)

    out: dict[str, float] = {"nhanes_n": float(m["SEQN"].nunique())}
    vals: list[float] = []
    for px in ("fragmentation_proxy", "phase_stability"):
        for ay in ("iv_hourly", "is_hourly", "ra_hourly"):
            r = _rho(px, ay)
            out[f"rho_{px}_{ay}"] = r
            vals.append(abs(r) if not math.isnan(r) else float("nan"))
    finite = [x for x in vals if not math.isnan(x)]
    out["rho_mean_abs"] = float(np.mean(finite)) if finite else float("nan")
    return out


def _rebuild_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    d = raw_df[raw_df["metric_name"] != "__run_complete__"].copy()
    if d.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "stage",
                "exp_name",
                "direction",
                "metric_name",
                "n",
                "mean",
                "std",
                "min",
                "max",
            ]
        )
    g = (
        d.groupby(["dataset", "stage", "exp_name", "direction", "metric_name"], dropna=False)["metric_value"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(columns={"count": "n"})
    )
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input-csv",
        default=str(ROOT / "runs" / "recheck_20260307_monotonic" / "monotonic_all_datasets_balanced.csv"),
    )
    ap.add_argument(
        "--out-raw",
        default=str(
            ROOT / "runs" / "recheck_20260307_monotonic" / "monotonic_balanced_multiseed_raw_metrics.csv"
        ),
    )
    ap.add_argument(
        "--out-summary",
        default=str(
            ROOT / "runs" / "recheck_20260307_monotonic" / "monotonic_balanced_multiseed_mean_std.csv"
        ),
    )
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--nhanes-batch-size", type=int, default=512)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    in_csv = Path(args.input_csv)
    out_raw = Path(args.out_raw)
    out_summary = Path(args.out_summary)
    seeds = _parse_seeds(args.seeds)

    df = pd.read_csv(in_csv).copy()
    required_cols = {"dataset", "stage", "exp_name", "direction", "artifact_path", "tag", "run_id"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"input csv missing columns: {sorted(missing)}")

    anchor_df, nh_arr, nh_ids = _prepare_nhanes_tables(ROOT / "runs")

    if args.resume and out_raw.exists():
        raw_df = pd.read_csv(out_raw)
    else:
        raw_df = pd.DataFrame(
            columns=[
                "dataset",
                "stage",
                "exp_name",
                "direction",
                "seed",
                "tag",
                "run_id",
                "checkpoint",
                "ft_steps",
                "metric_name",
                "metric_value",
            ]
        )

    done_keys: set[tuple[str, str, str, int]] = set()
    if not raw_df.empty:
        marker = raw_df[raw_df["metric_name"] == "__run_complete__"]
        for _, r in marker.iterrows():
            done_keys.add((str(r["dataset"]), str(r["stage"]), str(r["exp_name"]), int(r["seed"])))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_cache: dict[tuple[Any, ...], tuple[dict[str, Any], dict[str, Any]]] = {}

    def _loader_key(cfg: dict[str, Any], dataset: str) -> tuple[Any, ...]:
        data = cfg.get("data", {})
        train = cfg.get("train", {})
        if dataset == "mmash":
            return (
                "mmash",
                data.get("mmash_root", ""),
                int(data.get("window_size", 240)),
                int(data.get("stride", 30)),
                int(train.get("batch_size", 32)),
            )
        if dataset == "pamap2":
            transfer = cfg.get("transfer", {})
            return (
                "pamap2",
                data.get("pamap2_root", ""),
                int(transfer.get("pamap2_window_size", 45)),
                int(transfer.get("pamap2_stride", 5)),
                int(train.get("batch_size", 32)),
            )
        return (dataset,)

    def _get_cached_loaders(cfg: dict[str, Any], dataset: str) -> tuple[dict[str, Any], dict[str, Any]]:
        key = _loader_key(cfg, dataset)
        if key not in loader_cache:
            print(f"build loaders dataset={dataset} key={key}")
            loader_cache[key] = build_dataloaders(cfg, dataset=dataset)
        return loader_cache[key]
    print(f"device={device}")
    print(f"rows={len(df)} seeds={seeds} total_jobs={len(df) * len(seeds)}")

    for _, row in df.iterrows():
        dataset = str(row["dataset"])
        stage = str(row["stage"])
        exp_name = str(row["exp_name"])
        direction = str(row["direction"])
        tag = "" if pd.isna(row["tag"]) else str(row["tag"])
        run_id = "" if pd.isna(row["run_id"]) else str(row["run_id"])
        ckpt = _resolve_checkpoint(str(row["artifact_path"]))
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint missing: {ckpt}")

        state = torch.load(ckpt, map_location=device)
        st = state.get("state_dict", state)
        base_cfg = state.get("config", None)
        if base_cfg is None:
            raise RuntimeError(f"checkpoint has no config: {ckpt}")

        for seed in seeds:
            key = (dataset, stage, exp_name, int(seed))
            if key in done_keys:
                print(f"skip done dataset={dataset} stage={stage} exp={exp_name} seed={seed}")
                continue

            cfg = copy.deepcopy(base_cfg)
            cfg.setdefault("train", {})
            cfg.setdefault("eval", {})
            cfg["train"]["seed"] = int(seed)
            cfg["eval"]["deterministic"] = True
            cfg["eval"]["seed"] = int(seed)
            cfg.setdefault("transfer", {})
            cfg["transfer"]["run_pamap2_eval"] = False

            set_seed(int(seed))
            model = CircadianCFM(cfg).to(device)
            model.load_state_dict(st, strict=False)

            metric_dict: dict[str, float]
            ft_steps: int | None = None

            if dataset == "mmash":
                loaders, _ = _get_cached_loaders(cfg, dataset="mmash")
                metric_dict = evaluate(model, loaders["test"], device, cfg)
            elif dataset == "pamap2":
                loaders, _ = _get_cached_loaders(cfg, dataset="pamap2")
                ft_steps = _parse_ft_steps(tag, cfg)
                trainable = _set_transfer_mode(model, "full_finetune")
                opt = torch.optim.Adam(trainable, lr=float(cfg.get("train", {}).get("lr", 1e-3)))
                _train_steps(
                    model,
                    loaders["train"],
                    cfg,
                    device,
                    opt,
                    int(ft_steps),
                    desc=f"pamap2_ft_{stage}_seed{seed}",
                    log_every=max(10, int(cfg.get("train", {}).get("log_every", 50))),
                )
                metric_dict = evaluate(model, loaders["test"], device, cfg)
            elif dataset == "nhanes":
                metric_dict = _eval_nhanes_anchor(
                    model,
                    device,
                    anchor_df=anchor_df,
                    arr=nh_arr,
                    subject_ids=nh_ids,
                    batch_size=int(args.nhanes_batch_size),
                )
            else:
                raise ValueError(f"unsupported dataset: {dataset}")

            metric_rows = _numeric_metric_rows(
                dataset=dataset,
                stage=stage,
                exp_name=exp_name,
                direction=direction,
                seed=int(seed),
                tag=tag,
                run_id=run_id,
                checkpoint=str(ckpt),
                metric_dict=metric_dict,
                ft_steps=ft_steps,
            )
            marker_row = {
                "dataset": dataset,
                "stage": stage,
                "exp_name": exp_name,
                "direction": direction,
                "seed": int(seed),
                "tag": tag,
                "run_id": run_id,
                "checkpoint": str(ckpt),
                "ft_steps": (np.nan if ft_steps is None else int(ft_steps)),
                "metric_name": "__run_complete__",
                "metric_value": 1.0,
            }
            metric_rows.append(marker_row)
            raw_df = pd.concat([raw_df, pd.DataFrame(metric_rows)], ignore_index=True)
            raw_df.to_csv(out_raw, index=False)

            summary_df = _rebuild_summary(raw_df)
            summary_df.to_csv(out_summary, index=False)

            done_keys.add(key)
            print(
                f"done dataset={dataset} stage={stage} exp={exp_name} seed={seed} "
                f"metrics={len(metric_rows)-1} ft_steps={ft_steps}"
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_df = _rebuild_summary(raw_df)
    summary_df.to_csv(out_summary, index=False)
    print(f"saved raw: {out_raw}")
    print(f"saved summary: {out_summary}")


if __name__ == "__main__":
    main()
