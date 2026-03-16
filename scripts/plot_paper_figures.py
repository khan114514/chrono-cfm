#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.models.model import CircadianCFM
from circfm.training.engine import build_dataloaders
from circfm.utils.io import load_yaml


def _fit_predict_cosinor_behavior(
    y_obs: np.ndarray,
    obs_mask: np.ndarray,
    tod_sin: np.ndarray,
    tod_cos: np.ndarray,
    act: np.ndarray,
    light: np.ndarray,
) -> np.ndarray:
    w = np.arctan2(tod_sin, tod_cos)
    feats = np.stack(
        [
            np.ones_like(w),
            np.sin(w),
            np.cos(w),
            np.sin(2.0 * w),
            np.cos(2.0 * w),
            act,
            np.log1p(np.clip(act, 0.0, None)),
            light,
        ],
        axis=1,
    ).astype(np.float64)
    m = obs_mask.astype(bool)
    if m.sum() < feats.shape[1]:
        fill = float(np.nanmean(y_obs[m])) if m.any() else float(np.nanmean(y_obs))
        return np.full_like(y_obs, fill, dtype=np.float64)
    x = feats[m]
    y = y_obs[m]
    beta = np.linalg.solve(x.T @ x + 1e-3 * np.eye(x.shape[1]), x.T @ y)
    pred = feats @ beta
    pred[m] = y_obs[m]
    return pred


@torch.no_grad()
def _predict_learned_strict(model: CircadianCFM, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    b = {k: v.to(device) for k, v in batch.items()}
    x_obs = b["hr_obs"]
    t = torch.full((x_obs.shape[0],), 0.5, dtype=torch.float32, device=device)
    out = model(x_obs, t, b)
    x_hat = x_obs + 0.5 * out.v_pred
    obs = (b["impute_mask"] < 0.5).float()
    return obs * x_obs + (1.0 - obs) * x_hat


def _shade_missing(ax: plt.Axes, mask: np.ndarray) -> None:
    n = mask.size
    start = None
    for i in range(n):
        if mask[i] and start is None:
            start = i
        if (not mask[i]) and start is not None:
            ax.axvspan(start, i, alpha=0.12, color="gray")
            start = None
    if start is not None:
        ax.axvspan(start, n - 1, alpha=0.12, color="gray")


def plot_mmash_qualitative(config_path: Path, checkpoint_path: Path, out_png: Path, n_samples: int) -> None:
    cfg = load_yaml(config_path)
    cfg.setdefault("transfer", {})
    cfg["transfer"]["run_pamap2_eval"] = False
    loaders, _ = build_dataloaders(cfg, dataset="mmash")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CircadianCFM(cfg).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()

    batch = next(iter(loaders["test"]))
    pred_learned = _predict_learned_strict(model, batch, device).cpu().numpy()
    hr = batch["hr"].cpu().numpy()
    hr_obs = batch["hr_obs"].cpu().numpy()
    im = batch["impute_mask"].cpu().numpy() > 0.5
    tod_sin = batch["tod_sin"].cpu().numpy()
    tod_cos = batch["tod_cos"].cpu().numpy()
    act = batch["activity"].cpu().numpy()
    light = batch["light"].cpu().numpy()

    n = int(min(n_samples, hr.shape[0]))
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for i in range(n):
        pred_cos = _fit_predict_cosinor_behavior(
            y_obs=hr_obs[i].astype(np.float64),
            obs_mask=(~im[i]).astype(np.float64),
            tod_sin=tod_sin[i].astype(np.float64),
            tod_cos=tod_cos[i].astype(np.float64),
            act=act[i].astype(np.float64),
            light=light[i].astype(np.float64),
        )
        ax = axes[i]
        x = np.arange(hr.shape[1])
        _shade_missing(ax, im[i])
        ax.plot(x, hr[i], color="black", linewidth=1.3, label="true_hr")
        ax.plot(x, hr_obs[i], color="#888888", linewidth=1.0, alpha=0.9, label="observed_hr")
        ax.plot(x, pred_cos, color="#E07A5F", linewidth=1.2, label="cosinor_behavior")
        ax.plot(x, pred_learned[i], color="#2A9D8F", linewidth=1.2, label="your_model")
        ax.set_ylabel(f"sample {i}")
        if i == 0:
            ax.legend(loc="upper right", ncol=4, fontsize=8)
    axes[-1].set_xlabel("time index (minute)")
    fig.suptitle("Figure 1: MMASH Qualitative Imputation")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_pareto(pareto_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(pareto_csv)
    need = {"rmse", "imputation_rmse"}
    if not need.issubset(df.columns):
        raise KeyError(f"pareto csv missing required columns: {need}")
    label_col = "w_mech_prior" if "w_mech_prior" in df.columns else ("exp_name" if "exp_name" in df.columns else None)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(df["rmse"], df["imputation_rmse"], s=55, color="#3D5A80")
    if label_col is not None:
        for _, r in df.iterrows():
            ax.annotate(str(r[label_col]), (r["rmse"], r["imputation_rmse"]), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.set_xlabel("RMSE")
    ax.set_ylabel("Imputation RMSE")
    ax.set_title("Figure 2: Mech-Prior Pareto")
    ax.grid(alpha=0.25, linestyle="--")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_nhanes_scatter(merged_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(merged_csv)
    frag_col = "signed_fragmentation" if "signed_fragmentation" in df.columns else "fragmentation_proxy"
    pairs = [(frag_col, "iv_hourly"), ("phase_stability", "is_hourly")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (x, y) in zip(axes, pairs):
        d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        ax.scatter(d[x], d[y], s=12, alpha=0.6, color="#264653")
        if len(d) > 2:
            z = np.polyfit(d[x].to_numpy(dtype=float), d[y].to_numpy(dtype=float), 1)
            xx = np.linspace(float(d[x].min()), float(d[x].max()), 120)
            yy = z[0] * xx + z[1]
            ax.plot(xx, yy, color="#E76F51", linewidth=1.4)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.grid(alpha=0.2, linestyle="--")
    fig.suptitle("Figure 3: NHANES External Anchor")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pareto-csv", required=True)
    ap.add_argument("--nhanes-merged-csv", required=True)
    ap.add_argument("--n-samples", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_mmash_qualitative(
        config_path=Path(args.config),
        checkpoint_path=Path(args.checkpoint),
        out_png=out_dir / "figure1_mmash_qualitative.png",
        n_samples=int(args.n_samples),
    )
    plot_pareto(Path(args.pareto_csv), out_png=out_dir / "figure2_mech_prior_pareto.png")
    plot_nhanes_scatter(Path(args.nhanes_merged_csv), out_png=out_dir / "figure3_nhanes_anchor_scatter.png")
    print(f"saved figures to {out_dir}")


if __name__ == "__main__":
    main()
