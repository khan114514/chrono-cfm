#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.nhanes_subjects import (
    DEFAULT_NHANES_SPLIT_SEED,
    HELDOUT_EVAL_SPLIT_NAME,
    PRETRAIN_SPLIT_NAME,
    protocol_artifact_paths,
)
from circfm.training.engine import train_one
from circfm.utils.io import config_hash, load_yaml


TIER1 = "tier1_experiments"
TIER2 = "tier2_nhanes_anchor"
TIER3 = "tier3_figures"
ALL_TIERS = [TIER1, TIER2, TIER3]
LOCKDOWN_SPLIT_SEED = DEFAULT_NHANES_SPLIT_SEED
LOCKDOWN_TRAINING_SEEDS = (41, 42, 43)


def _run_cmd(cmd: list[str]) -> None:
    print(f"[cmd] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"completed_tiers": [], "artifacts": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _mark_done(state: dict[str, Any], tier: str, artifacts: dict[str, Any]) -> None:
    done = set(state.get("completed_tiers", []))
    done.add(tier)
    state["completed_tiers"] = sorted(done)
    state.setdefault("artifacts", {}).update(artifacts)
    state["updated_at_utc"] = datetime.utcnow().isoformat()


def _tier_selected(tier: str, from_tier: str, to_tier: str) -> bool:
    i = ALL_TIERS.index(tier)
    return ALL_TIERS.index(from_tier) <= i <= ALL_TIERS.index(to_tier)


def _prepare_cfg(
    cfg_path: Path,
    seed: int,
    run_root: Path,
    max_steps: int,
    *,
    nhanes_pretrain_ckpt: Path | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(cfg_path)
    cfg["exp_name"] = str(cfg.get("exp_name", cfg_path.stem))
    cfg.setdefault("train", {})
    cfg["train"]["seed"] = int(seed)
    if int(max_steps) > 0:
        cfg["train"]["max_steps"] = int(max_steps)
    if nhanes_pretrain_ckpt is not None and bool(cfg.get("model", {}).get("use_nhanes_pretrain", False)):
        cfg.setdefault("model", {})
        cfg["model"]["nhanes_pretrain_ckpt"] = str(nhanes_pretrain_ckpt)
    rid = config_hash(cfg)
    cfg["run_id"] = rid
    cfg["train"]["run_dir"] = str(run_root / f"{cfg['exp_name']}-{rid}")
    return cfg


def _run_train(
    cfg_path: Path,
    seed: int,
    run_root: Path,
    max_steps: int,
    *,
    nhanes_pretrain_ckpt: Path | None = None,
) -> dict[str, Any]:
    cfg = _prepare_cfg(
        cfg_path,
        seed=seed,
        run_root=run_root,
        max_steps=max_steps,
        nhanes_pretrain_ckpt=nhanes_pretrain_ckpt,
    )
    metrics = train_one(cfg)
    return {
        "exp_name": cfg["exp_name"],
        "seed": int(seed),
        "run_id": cfg["run_id"],
        "run_dir": cfg["train"]["run_dir"],
        **metrics,
    }


def _ensure_nhanes_protocol_artifacts(
    nhanes_root: Path,
    out_root: Path,
    split_seed: int,
) -> dict[str, Path]:
    paths = protocol_artifact_paths(out_root, split_seed=int(split_seed))
    anchor_csv = paths["anchor_csv"]
    hourly_csv = paths["hourly_csv"]
    registry_csv = paths["registry_csv"]
    split_csv = paths["split_csv"]
    eval_subjects_csv = paths["eval_subjects_csv"]
    if all(p.exists() for p in [anchor_csv, hourly_csv, registry_csv, split_csv, eval_subjects_csv]):
        return {
            "anchor_csv": anchor_csv,
            "hourly_csv": hourly_csv,
            "registry_csv": registry_csv,
            "split_csv": split_csv,
            "eval_subjects_csv": eval_subjects_csv,
        }

    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "extract_nhanes_circadian_metrics.py"),
            "--nhanes-root",
            str(nhanes_root),
            "--out",
            str(anchor_csv),
            "--out-hourly",
            str(hourly_csv),
            "--out-registry",
            str(registry_csv),
            "--out-split",
            str(split_csv),
            "--out-anchor-eval",
            str(eval_subjects_csv),
            "--split-seed",
            str(int(split_seed)),
        ]
    )
    return {
        "anchor_csv": anchor_csv,
        "hourly_csv": hourly_csv,
        "registry_csv": registry_csv,
        "split_csv": split_csv,
        "eval_subjects_csv": eval_subjects_csv,
    }


def _ensure_nhanes_pretrain(
    config_path: Path,
    split_csv: Path,
    out_ckpt: Path,
) -> Path:
    if out_ckpt.exists():
        return out_ckpt
    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "pretrain_nhanes.py"),
            "--config",
            str(config_path),
            "--out",
            str(out_ckpt),
            "--split-csv",
            str(split_csv),
            "--split-name",
            PRETRAIN_SPLIT_NAME,
        ]
    )
    return out_ckpt


def _run_mmash_benchmark(base_cfg: Path, checkpoint: Path, out_csv: Path) -> pd.DataFrame:
    methods = "mean_observed,linear_interp,cosinor_24h,cosinor_behavior"
    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_classical_circadian.py"),
            "--config",
            str(base_cfg),
            "--dataset",
            "mmash",
            "--checkpoint",
            str(checkpoint),
            "--methods",
            methods,
            "--learned-eval-mode",
            "strict_euler",
            "--learned-euler-steps",
            "20",
            "--out",
            str(out_csv),
        ]
    )
    df = pd.read_csv(out_csv)
    if "mae_all" in df.columns:
        df = df.rename(columns={"mae_all": "mae"})
    return df

def run_tier1(
    seeds: list[int],
    max_steps: int,
    full_model_config: Path,
    base_config: Path,
    out_root: Path,
    nhanes_root: Path,
    split_seed: int,
) -> dict[str, Any]:
    run_root = out_root / "train_runs"
    run_root.mkdir(parents=True, exist_ok=True)
    protocol = _ensure_nhanes_protocol_artifacts(nhanes_root=nhanes_root, out_root=out_root, split_seed=int(split_seed))
    nhanes_pretrain_ckpt = _ensure_nhanes_pretrain(
        config_path=full_model_config,
        split_csv=protocol["split_csv"],
        out_ckpt=out_root / f"nhanes_pretrain_seed{int(split_seed)}.pt",
    )

    mmash_rows: list[dict[str, Any]] = []
    transfer_rows: list[dict[str, Any]] = []
    first_ckpt = None

    for seed in seeds:
        print(f"\n[{TIER1}] seed={seed}")
        fm = _run_train(
            full_model_config,
            seed=seed,
            run_root=run_root,
            max_steps=max_steps,
            nhanes_pretrain_ckpt=nhanes_pretrain_ckpt,
        )
        fm_ckpt = Path(fm["run_dir"]) / "checkpoint.pt"
        if first_ckpt is None:
            first_ckpt = fm_ckpt

        bcsv = out_root / f"mmash_benchmark_seed{seed}.csv"
        bdf = _run_mmash_benchmark(base_cfg=base_config, checkpoint=fm_ckpt, out_csv=bcsv)
        bdf["seed"] = int(seed)
        mmash_rows.extend(bdf.to_dict(orient="records"))

        for exp in ["pamap2_zero_shot", "pamap2_readout_ft", "pamap2_full_ft"]:
            tr = _run_train(
                ROOT / "configs" / "ablations" / f"{exp}.yaml",
                seed=seed,
                run_root=run_root,
                max_steps=max_steps,
                nhanes_pretrain_ckpt=nhanes_pretrain_ckpt,
            )
            transfer_rows.append(
                {
                    "seed": int(seed),
                    "exp_name": exp,
                    "run_id": tr["run_id"],
                    "run_dir": tr["run_dir"],
                    "rmse": tr.get("rmse"),
                    "mae": tr.get("mae"),
                    "imputation_rmse": tr.get("imputation_rmse"),
                }
            )

    mmash = pd.DataFrame(mmash_rows).rename(columns={"model": "exp_name"})
    mmash = mmash[["seed", "exp_name", "rmse", "mae", "imputation_rmse"]].copy()
    mmash_csv = out_root / "paper_mmash_main_table.csv"
    mmash.to_csv(mmash_csv, index=False)

    if len(seeds) > 1:
        agg = mmash.groupby("exp_name", as_index=False).agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            imputation_rmse_mean=("imputation_rmse", "mean"),
            imputation_rmse_std=("imputation_rmse", "std"),
        )
        agg.to_csv(out_root / "paper_mmash_main_table_agg.csv", index=False)

    transfer = pd.DataFrame(transfer_rows)
    transfer_csv = out_root / "paper_pamap2_transfer_table.csv"
    transfer.to_csv(transfer_csv, index=False)

    if first_ckpt is None:
        raise RuntimeError("No checkpoint created in tier1")
    return {
        "mmash_table_csv": str(mmash_csv),
        "transfer_table_csv": str(transfer_csv),
        "primary_checkpoint": str(first_ckpt),
        "nhanes_anchor_csv": str(protocol["anchor_csv"]),
        "nhanes_hourly_csv": str(protocol["hourly_csv"]),
        "nhanes_registry_csv": str(protocol["registry_csv"]),
        "nhanes_split_csv": str(protocol["split_csv"]),
        "nhanes_eval_subjects_csv": str(protocol["eval_subjects_csv"]),
        "nhanes_pretrain_ckpt": str(nhanes_pretrain_ckpt),
    }


def run_tier2(
    out_root: Path,
    nhanes_root: Path,
    full_model_config: Path,
    checkpoint_path: Path,
    split_seed: int,
) -> dict[str, Any]:
    print(f"\n[{TIER2}] start")
    protocol = _ensure_nhanes_protocol_artifacts(nhanes_root=nhanes_root, out_root=out_root, split_seed=int(split_seed))
    anchor_csv = protocol["anchor_csv"]
    hourly_csv = protocol["hourly_csv"]
    split_csv = protocol["split_csv"]
    eval_subjects_csv = protocol["eval_subjects_csv"]
    proxy_csv = out_root / "nhanes_model_proxies.csv"
    merged_csv = out_root / "nhanes_anchor_merged.csv"
    summary_csv = out_root / "nhanes_anchor_summary.csv"
    out_prefix = out_root / "external_anchor_nhanes"

    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "infer_nhanes_model_proxies.py"),
            "--hourly-csv",
            str(hourly_csv),
            "--anchor-csv",
            str(anchor_csv),
            "--config",
            str(full_model_config),
            "--checkpoint",
            str(checkpoint_path),
            "--out",
            str(proxy_csv),
            "--subject-csv",
            str(eval_subjects_csv),
            "--split-csv",
            str(split_csv),
            "--split-name",
            HELDOUT_EVAL_SPLIT_NAME,
            "--device",
            "cpu",
        ]
    )

    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "external_anchor_validation.py"),
            "--proxy-csv",
            str(proxy_csv),
            "--anchor-csv",
            str(anchor_csv),
            "--join-key",
            "SEQN",
            "--proxies",
            "signed_fragmentation,phase_stability",
            "--anchors",
            "iv_hourly,is_hourly,ra_hourly,l5_hourly,m10_hourly",
            "--covars",
            "total_activity_mean,wear_hours_mean_per_day",
            "--subject-csv",
            str(eval_subjects_csv),
            "--split-csv",
            str(split_csv),
            "--split-name",
            HELDOUT_EVAL_SPLIT_NAME,
            "--out-prefix",
            str(out_prefix),
        ]
    )
    merged = pd.read_csv(Path(str(out_prefix) + "_merged.csv"))
    corr_df = pd.read_csv(Path(str(out_prefix) + "_spearman.csv"))
    merged.to_csv(merged_csv, index=False)
    corr_df.to_csv(summary_csv, index=False)
    return {
        "nhanes_proxy_csv": str(proxy_csv),
        "nhanes_merged_csv": str(merged_csv),
        "nhanes_summary_csv": str(summary_csv),
        "nhanes_split_csv": str(split_csv),
        "nhanes_registry_csv": str(protocol["registry_csv"]),
        "nhanes_eval_subjects_csv": str(protocol["eval_subjects_csv"]),
    }


def run_tier3(
    out_root: Path,
    full_model_config: Path,
    checkpoint_path: Path,
    nhanes_merged_csv: Path,
    pareto_csv: Path,
) -> dict[str, Any]:
    print(f"\n[{TIER3}] start")
    fig_dir = out_root / "figures"
    _run_cmd(
        [
            sys.executable,
            str(ROOT / "scripts" / "plot_paper_figures.py"),
            "--config",
            str(full_model_config),
            "--checkpoint",
            str(checkpoint_path),
            "--out-dir",
            str(fig_dir),
            "--pareto-csv",
            str(pareto_csv),
            "--nhanes-merged-csv",
            str(nhanes_merged_csv),
            "--n-samples",
            "3",
        ]
    )
    return {
        "figure1": str(fig_dir / "figure1_mmash_qualitative.png"),
        "figure2": str(fig_dir / "figure2_mech_prior_pareto.png"),
        "figure3": str(fig_dir / "figure3_nhanes_anchor_scatter.png"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="41,42,43")
    ap.add_argument("--max-steps", type=int, default=120)
    ap.add_argument("--base-config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--full-model-config", default=str(ROOT / "configs" / "ablations" / "full_model.yaml"))
    ap.add_argument("--nhanes-root", default=str(ROOT / "data" / "nhanes"))
    ap.add_argument("--pareto-csv", default=str(ROOT / "runs" / "mech_prior_weight_grid_on_prc_ent_local_det.csv"))
    ap.add_argument("--out-root", default=str(ROOT / "runs" / "paper_lockdown_seedpack"))
    ap.add_argument("--split-seed", type=int, default=LOCKDOWN_SPLIT_SEED)
    ap.add_argument("--from-tier", choices=ALL_TIERS, default=TIER1)
    ap.add_argument("--to-tier", choices=ALL_TIERS, default=TIER3)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    if not seeds:
        raise ValueError("No seeds provided")
    if tuple(seeds) != LOCKDOWN_TRAINING_SEEDS:
        raise ValueError(
            f"run_paper_lockdown.py is pinned to training seeds {LOCKDOWN_TRAINING_SEEDS}; got {tuple(seeds)}"
        )
    if int(args.split_seed) != LOCKDOWN_SPLIT_SEED:
        raise ValueError(
            f"run_paper_lockdown.py is pinned to split_seed={LOCKDOWN_SPLIT_SEED}; got {int(args.split_seed)}"
        )

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "pipeline_state.json"
    state = _load_state(state_path)

    if _tier_selected(TIER1, args.from_tier, args.to_tier):
        if not (args.resume and TIER1 in set(state.get("completed_tiers", []))):
            art = run_tier1(
                seeds=seeds,
                max_steps=int(args.max_steps),
                full_model_config=Path(args.full_model_config),
                base_config=Path(args.base_config),
                out_root=out_root,
                nhanes_root=Path(args.nhanes_root),
                split_seed=int(args.split_seed),
            )
            _mark_done(state, TIER1, art)
            _save_state(state_path, state)
        else:
            print(f"[skip] {TIER1} already completed")

    if _tier_selected(TIER2, args.from_tier, args.to_tier):
        if not (args.resume and TIER2 in set(state.get("completed_tiers", []))):
            ckpt = state.get("artifacts", {}).get("primary_checkpoint", "")
            if not ckpt:
                raise RuntimeError("tier2 needs primary_checkpoint from tier1; run tier1 first")
            art = run_tier2(
                out_root=out_root,
                nhanes_root=Path(args.nhanes_root),
                full_model_config=Path(args.full_model_config),
                checkpoint_path=Path(ckpt),
                split_seed=int(args.split_seed),
            )
            _mark_done(state, TIER2, art)
            _save_state(state_path, state)
        else:
            print(f"[skip] {TIER2} already completed")

    if _tier_selected(TIER3, args.from_tier, args.to_tier):
        if not (args.resume and TIER3 in set(state.get("completed_tiers", []))):
            artf = state.get("artifacts", {})
            ckpt = artf.get("primary_checkpoint", "")
            merged_csv = artf.get("nhanes_merged_csv", "")
            if not ckpt or not merged_csv:
                raise RuntimeError("tier3 needs tier1+tier2 artifacts; run earlier tiers first")
            art = run_tier3(
                out_root=out_root,
                full_model_config=Path(args.full_model_config),
                checkpoint_path=Path(ckpt),
                nhanes_merged_csv=Path(merged_csv),
                pareto_csv=Path(args.pareto_csv),
            )
            _mark_done(state, TIER3, art)
            _save_state(state_path, state)
        else:
            print(f"[skip] {TIER3} already completed")

    print("\nPipeline completed for selected tiers.")
    print(f"State: {state_path}")
    print(
        f"Fixed NHANES protocol: split_seed={LOCKDOWN_SPLIT_SEED} "
        + f"training_seeds={','.join(str(x) for x in LOCKDOWN_TRAINING_SEEDS)}"
    )


if __name__ == "__main__":
    main()
