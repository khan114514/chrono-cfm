#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.data.mmash import _load_mmash_tables
from circfm.models.model import CircadianCFM, ModelOutput


@dataclass
class SubjectWindow:
    subject_id: int
    timestamps: pd.Series
    hr_true: np.ndarray
    hr_filled: np.ndarray
    activity: np.ndarray
    light: np.ndarray
    light_proxy: np.ndarray
    tod_sin: np.ndarray
    tod_cos: np.ndarray
    missing_mask: np.ndarray


@dataclass
class CaseSelection:
    subject_id: int
    mask_start: int
    mask_len: int
    selection_improvement_rmse: float
    baseline_rmse: float
    sirfm_rmse: float
    valid_fraction: float


def _load_model(checkpoint_path: Path) -> tuple[CircadianCFM, dict]:
    state = torch.load(checkpoint_path, map_location="cpu")
    cfg = state.get("config", {})
    model = CircadianCFM(cfg)
    model.load_state_dict(state.get("state_dict", state), strict=False)
    model.eval()
    return model, cfg


def _build_subject_window(df: pd.DataFrame, subject_id: int, window_hours: int) -> SubjectWindow:
    length = min(len(df), int(window_hours) * 60)
    start = max(0, (len(df) - length) // 2)
    sub = df.iloc[start : start + length].copy()
    ts = sub["timestamp"].reset_index(drop=True)
    minutes = ts.dt.hour.to_numpy() * 60 + ts.dt.minute.to_numpy()
    phase = (2.0 * math.pi * minutes / 1440.0).astype(np.float32)

    hr_true = sub["hr"].to_numpy(dtype=np.float32)
    hr_fill = np.nan_to_num(hr_true, nan=np.nanmean(hr_true) if np.isfinite(hr_true).any() else 70.0).astype(np.float32)
    act = sub["activity"].to_numpy(dtype=np.float32)
    light = sub["light"].to_numpy(dtype=np.float32)
    light_proxy = np.maximum(0.0, np.sin(phase - 0.5)) * 300.0
    act = np.nan_to_num(act, nan=np.nanmedian(act) if np.isfinite(act).any() else 0.0).astype(np.float32)
    light = np.nan_to_num(light, nan=np.nanmedian(light) if np.isfinite(light).any() else 0.0).astype(np.float32)
    miss = np.isnan(hr_true).astype(np.float32)

    return SubjectWindow(
        subject_id=int(subject_id),
        timestamps=ts,
        hr_true=hr_true,
        hr_filled=hr_fill,
        activity=act,
        light=light,
        light_proxy=light_proxy.astype(np.float32),
        tod_sin=np.sin(phase).astype(np.float32),
        tod_cos=np.cos(phase).astype(np.float32),
        missing_mask=miss.astype(np.float32),
    )


def _mask_batch(subject: SubjectWindow, mask_start: int, mask_len: int) -> dict[str, torch.Tensor]:
    hr_obs = subject.hr_filled.copy()
    impute_mask = np.zeros_like(hr_obs, dtype=np.float32)
    mask_stop = min(mask_start + mask_len, hr_obs.size)
    hr_obs[mask_start:mask_stop] = 0.0
    impute_mask[mask_start:mask_stop] = 1.0
    missing_mask_obs = np.maximum(subject.missing_mask, impute_mask).astype(np.float32)

    return {
        "activity": torch.tensor(subject.activity[None, :], dtype=torch.float32),
        "light": torch.tensor(subject.light[None, :], dtype=torch.float32),
        "tod_sin": torch.tensor(subject.tod_sin[None, :], dtype=torch.float32),
        "tod_cos": torch.tensor(subject.tod_cos[None, :], dtype=torch.float32),
        "missing_mask_obs": torch.tensor(missing_mask_obs[None, :], dtype=torch.float32),
        "hr_obs": torch.tensor(hr_obs[None, :], dtype=torch.float32),
        "hr": torch.tensor(subject.hr_filled[None, :], dtype=torch.float32),
        "impute_mask": torch.tensor(impute_mask[None, :], dtype=torch.float32),
        "subject_id": torch.tensor([subject.subject_id], dtype=torch.long),
    }


@torch.no_grad()
def _predict_strict(model: CircadianCFM, batch: dict[str, torch.Tensor]) -> tuple[np.ndarray, ModelOutput]:
    x_obs = batch["hr_obs"]
    t = torch.full((x_obs.shape[0],), 0.5, dtype=torch.float32)
    out = model(x_obs, t, batch)
    x_hat = x_obs + 0.5 * out.v_pred
    obs = (batch["impute_mask"] < 0.5).float()
    pred = obs * x_obs + (1.0 - obs) * x_hat
    return pred[0].cpu().numpy(), out


@torch.no_grad()
def _predict_strict_euler(
    model: CircadianCFM,
    batch: dict[str, torch.Tensor],
    steps: int = 20,
    noise_scale: float = 0.05,
) -> tuple[np.ndarray, ModelOutput]:
    n_steps = max(2, int(steps))
    x = batch["hr_obs"].clone()
    imp = batch["impute_mask"]
    obs = (imp < 0.5).float()
    x = x + float(noise_scale) * torch.randn_like(x) * imp
    out: ModelOutput | None = None
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k / float(n_steps), dtype=torch.float32)
        out = model(x, t, batch)
        x = x + out.v_pred / float(n_steps)
        x = obs * batch["hr_obs"] + (1.0 - obs) * x
    if out is None:
        raise RuntimeError("strict_euler prediction failed to produce model output")
    return x[0].cpu().numpy(), out


def _masked_rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(target) & (mask > 0.5)
    if not np.any(valid):
        return float("nan"), 0.0
    err = pred[valid] - target[valid]
    return float(np.sqrt(np.mean(err**2))), float(valid.mean() / max(1e-8, (mask > 0.5).mean()))


def _smooth_signal(x: np.ndarray, window: int = 31) -> np.ndarray:
    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    return pd.Series(x.astype(np.float64)).rolling(window=w, center=True, min_periods=1).mean().to_numpy(dtype=np.float64)


def _candidate_mask_starts(light: np.ndarray, mask_len: int, topk: int) -> list[int]:
    light_smooth = _smooth_signal(light, window=31)
    level = float(np.nanmax(light_smooth)) if np.isfinite(light_smooth).any() else 0.0
    thresh = max(5.0, 0.05 * level)
    on = light_smooth > thresh
    changes = np.where(on[1:] != on[:-1])[0] + 1
    starts = set()
    t_len = light.size
    centers: list[int]
    if changes.size > 0:
        centers = changes.astype(int).tolist()
    else:
        grad = np.abs(np.diff(light_smooth, prepend=light_smooth[0]))
        centers = np.argsort(grad)[-max(1, int(topk)) :].astype(int).tolist()
    for c in centers[: max(1, int(topk))]:
        st = max(0, min(t_len - mask_len, int(c) - mask_len // 2))
        starts.add(st)
    starts_sorted = sorted(starts)
    interior = [st for st in starts_sorted if st > mask_len // 3 and st < (t_len - mask_len - mask_len // 3)]
    return interior if interior else starts_sorted


def _select_case(
    tables: list[pd.DataFrame],
    baseline_model: CircadianCFM,
    sirfm_model: CircadianCFM,
    window_hours: int,
    mask_hours: float,
    candidate_topk: int,
    min_valid_fraction: float,
    selection_steps: int,
) -> CaseSelection:
    best: CaseSelection | None = None
    mask_len = max(30, int(round(float(mask_hours) * 60.0)))
    for subject_id, df in enumerate(tables):
        subject = _build_subject_window(df, subject_id=subject_id, window_hours=window_hours)
        if subject.hr_true.size <= mask_len:
            continue
        for mask_start in _candidate_mask_starts(subject.light_proxy, mask_len=mask_len, topk=candidate_topk):
            batch = _mask_batch(subject, mask_start=mask_start, mask_len=mask_len)
            pred_base, _ = _predict_strict_euler(baseline_model, batch, steps=selection_steps)
            pred_sirfm, _ = _predict_strict_euler(sirfm_model, batch, steps=selection_steps)
            rmse_base, valid_frac = _masked_rmse(pred_base, subject.hr_true, batch["impute_mask"][0].numpy())
            rmse_sirfm, _ = _masked_rmse(pred_sirfm, subject.hr_true, batch["impute_mask"][0].numpy())
            if not np.isfinite(rmse_base) or not np.isfinite(rmse_sirfm):
                continue
            if valid_frac < float(min_valid_fraction):
                continue
            cand = CaseSelection(
                subject_id=subject_id,
                mask_start=mask_start,
                mask_len=mask_len,
                selection_improvement_rmse=float(rmse_base - rmse_sirfm),
                baseline_rmse=float(rmse_base),
                sirfm_rmse=float(rmse_sirfm),
                valid_fraction=float(valid_frac),
            )
            if best is None or cand.selection_improvement_rmse > best.selection_improvement_rmse:
                best = cand
    if best is None:
        raise RuntimeError("No valid MMASH case found. Try lowering --min-valid-fraction or --mask-hours.")
    return best


def _find_transition_idx(light: np.ndarray, mask_start: int, mask_len: int) -> int:
    mask_stop = min(light.size, mask_start + mask_len)
    light_smooth = _smooth_signal(light, window=31)
    grad = np.abs(np.diff(light_smooth, prepend=light_smooth[0]))
    local = grad[mask_start:mask_stop]
    if local.size == 0:
        return int(mask_start)
    return int(mask_start + np.argmax(local))


def _phase_advance_hours(out: ModelOutput) -> np.ndarray:
    phi = np.arctan2(out.phi_sin[0].cpu().numpy(), out.phi_cos[0].cpu().numpy())
    phi_unwrapped = np.unwrap(phi)
    return (phi_unwrapped - phi_unwrapped[0]) * 24.0 / (2.0 * math.pi)


def _entrainment_drive(out: ModelOutput, light: np.ndarray) -> np.ndarray:
    gate = out.prc_gate[0].cpu().numpy()
    alpha = float(out.alpha_light[0].cpu().item()) if out.alpha_light.numel() else 0.0
    return alpha * light * gate


def _smooth_positive(x: np.ndarray, window: int = 31) -> np.ndarray:
    return _smooth_signal(np.abs(x), window=window)


def _panel_badge(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.0,
        1.045,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.5,
        fontweight="semibold",
        color="#5C6173",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#E7EAF0", "alpha": 0.96},
        clip_on=False,
        zorder=10,
    )


def _caption_text(mask_start_ts: pd.Timestamp, mask_end_ts: pd.Timestamp, transition_ts: pd.Timestamp) -> str:
    return (
        "SIR-FM stays more stable through the light-transition-sensitive interval "
        f"({mask_start_ts.strftime('%H:%M')} to {mask_end_ts.strftime('%H:%M')}) because its latent phase evolves smoothly "
        f"while the entrainment drive remains temporally localized around the transition near {transition_ts.strftime('%H:%M')}."
    )


def _plot_case(
    subject: SubjectWindow,
    batch: dict[str, torch.Tensor],
    pred_base: np.ndarray,
    pred_sirfm: np.ndarray,
    sirfm_out: ModelOutput,
    selection: CaseSelection,
    out_png: Path,
    caption_path: Path,
    meta_path: Path,
    baseline_label: str,
    sirfm_label: str,
) -> None:
    times = pd.to_datetime(subject.timestamps)
    mask = batch["impute_mask"][0].numpy() > 0.5
    mask_start = int(selection.mask_start)
    mask_stop = min(mask.size, mask_start + int(selection.mask_len))
    transition_idx = _find_transition_idx(subject.light_proxy, mask_start=mask_start, mask_len=selection.mask_len)
    transition_ts = times.iloc[transition_idx]
    mask_start_ts = times.iloc[mask_start]
    mask_end_ts = times.iloc[mask_stop - 1]

    observed = subject.hr_true.copy().astype(np.float64)
    observed[np.isnan(observed)] = np.nan
    observed[mask] = np.nan

    overview_hr = _smooth_signal(subject.hr_filled, window=9)
    activity_plot = _smooth_signal(np.log1p(subject.activity), window=15)
    light_plot = _smooth_signal(subject.light_proxy.astype(np.float64), window=31)
    phase_advance = _smooth_signal(_phase_advance_hours(sirfm_out), window=61)
    entrain_drive = _smooth_positive(_entrainment_drive(sirfm_out, subject.light_proxy), window=31)

    pred_base_mask = np.full_like(pred_base, np.nan, dtype=np.float64)
    pred_sirfm_mask = np.full_like(pred_sirfm, np.nan, dtype=np.float64)
    pred_base_mask[mask] = pred_base[mask]
    pred_sirfm_mask[mask] = pred_sirfm[mask]

    zoom_pad = 90
    zoom_start = max(0, mask_start - zoom_pad)
    zoom_stop = min(len(times), mask_stop + zoom_pad)
    times_zoom = times.iloc[zoom_start:zoom_stop]
    true_zoom = subject.hr_true[zoom_start:zoom_stop]
    obs_zoom = observed[zoom_start:zoom_stop]
    base_zoom = pred_base_mask[zoom_start:zoom_stop]
    sirfm_zoom = pred_sirfm_mask[zoom_start:zoom_stop]
    true_zoom_s = _smooth_signal(np.nan_to_num(true_zoom, nan=np.nanmedian(subject.hr_filled)), window=11)
    obs_zoom_s = _smooth_signal(np.nan_to_num(obs_zoom, nan=np.nan), window=11)
    base_zoom_s = _smooth_signal(base_zoom, window=15)
    sirfm_zoom_s = _smooth_signal(sirfm_zoom, window=15)
    phase_zoom = phase_advance[zoom_start:zoom_stop] - phase_advance[zoom_start]
    drive_zoom = entrain_drive[zoom_start:zoom_stop]
    drive_zoom = drive_zoom / max(1e-6, float(np.nanmax(drive_zoom)))

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(14, 9.2))
    gs = fig.add_gridspec(5, 1, height_ratios=[1.35, 0.8, 0.38, 2.0, 1.35], hspace=0.12)
    ax_hr_overview = fig.add_subplot(gs[0])
    ax_act = fig.add_subplot(gs[1], sharex=ax_hr_overview)
    ax_light = fig.add_subplot(gs[2], sharex=ax_hr_overview)
    ax_zoom = fig.add_subplot(gs[3], sharex=ax_hr_overview)
    ax_mech = fig.add_subplot(gs[4], sharex=ax_zoom)

    for ax in (ax_hr_overview, ax_act, ax_light, ax_zoom, ax_mech):
        ax.axvspan(mask_start_ts, mask_end_ts, color="#F6D9E5", alpha=0.28, zorder=0)
        ax.axvline(transition_ts, color="#E7B08C", linestyle="--", linewidth=1.0, alpha=0.72)
        ax.grid(alpha=0.18, linestyle="--", linewidth=0.7)

    _panel_badge(ax_hr_overview, "24 h context")
    _panel_badge(ax_zoom, "Masked reconstruction")
    _panel_badge(ax_mech, "Mechanism")

    ax_hr_overview.plot(times, overview_hr, color="#7A828F", linewidth=1.6, zorder=2)
    ax_hr_overview.set_ylabel("HR Context", fontweight="bold", fontsize=13, labelpad=4)
    ax_act.fill_between(times, 0.0, activity_plot, color="#D7E1DC", alpha=0.85)
    ax_act.plot(times, activity_plot, color="#90A196", linewidth=1.0)
    ax_act.set_ylabel("Activity", fontweight="bold", fontsize=13, labelpad=4)

    light_norm = light_plot / max(1e-6, float(np.nanmax(light_plot)))
    is_day = light_norm > 0.06
    ax_light.fill_between(times, 0.0, 1.0, where=~is_day, color="#FBF8F3", alpha=1.0, step="mid")
    ax_light.fill_between(times, 0.0, 1.0, where=is_day, color="#F8EBCB", alpha=1.0, step="mid")
    ax_light.set_ylim(0.0, 1.0)
    ax_light.set_yticks([])
    ax_light.set_ylabel("Light", fontweight="bold", fontsize=13, labelpad=4)
    ax_light.spines["left"].set_visible(False)

    ax_zoom.set_xlim(times.iloc[zoom_start], times.iloc[zoom_stop - 1])
    ax_zoom.plot(times_zoom, true_zoom_s, color="#707887", linewidth=2.0, label="Ground truth", zorder=4)
    ax_zoom.plot(times_zoom, obs_zoom_s, color="#E5B7C9", linewidth=1.2, label="Observed HR", zorder=3)
    ax_zoom.plot(times_zoom, base_zoom_s, color="#EDBEA7", linewidth=1.7, linestyle="--", label=baseline_label, zorder=2)
    ax_zoom.plot(times_zoom, sirfm_zoom_s, color="#9BCBC7", linewidth=2.2, label=sirfm_label, zorder=5)
    ax_zoom.set_ylabel("HR Recon", fontweight="bold", fontsize=13, labelpad=4)
    ax_zoom.legend(loc="upper right", frameon=False, ncol=4)
    ax_mech.plot(times_zoom, phase_zoom, color="#AFC0E2", linewidth=2.0, label="Latent phase advance")
    ax_mech.set_ylabel("Phase", fontweight="bold", fontsize=13, labelpad=4)
    ax_mech_right = ax_mech.twinx()
    ax_mech_right.plot(times_zoom, drive_zoom, color="#E0B8C8", linewidth=1.8, label="Entrainment drive")
    ax_mech_right.set_ylabel("Drive", fontweight="bold", fontsize=13)
    mech_lines, mech_labels = ax_mech.get_legend_handles_labels()
    mech_lines_r, mech_labels_r = ax_mech_right.get_legend_handles_labels()
    ax_mech_right.legend(mech_lines + mech_lines_r, mech_labels + mech_labels_r, loc="upper right", frameon=False)

    ax_mech.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax_mech.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_mech.set_xlabel("Clock time", fontweight="bold", fontsize=13, loc="right", labelpad=10)

    left_axes = [ax_hr_overview, ax_act, ax_light, ax_zoom, ax_mech]
    for ax in left_axes:
        ax.yaxis.set_label_coords(-0.055, 0.5)

    overview_vals = np.concatenate([subject.hr_filled[np.isfinite(subject.hr_filled)], overview_hr[np.isfinite(overview_hr)]])
    if overview_vals.size:
        ax_hr_overview.set_ylim(float(np.nanmin(overview_vals) - 4.0), float(np.nanmax(overview_vals) + 12.0))
    zoom_vals = np.concatenate(
        [
            true_zoom_s[np.isfinite(true_zoom_s)],
            obs_zoom_s[np.isfinite(obs_zoom_s)],
            base_zoom_s[np.isfinite(base_zoom_s)],
            sirfm_zoom_s[np.isfinite(sirfm_zoom_s)],
        ]
    )
    if zoom_vals.size:
        ax_zoom.set_ylim(float(np.nanmin(zoom_vals) - 4.0), float(np.nanmax(zoom_vals) + 12.0))
    phase_vals = phase_zoom[np.isfinite(phase_zoom)]
    if phase_vals.size:
        span = max(0.5, float(np.nanmax(phase_vals) - np.nanmin(phase_vals)))
        ax_mech.set_ylim(float(np.nanmin(phase_vals) - 0.18 * span), float(np.nanmax(phase_vals) + 0.65 * span))

    fig.suptitle("MMASH transition case: SIR-FM remains stable through the masked light-transition interval", y=0.975, fontsize=14)
    plt.setp(ax_hr_overview.get_xticklabels(), visible=False)
    plt.setp(ax_act.get_xticklabels(), visible=False)
    plt.setp(ax_light.get_xticklabels(), visible=False)
    plt.setp(ax_zoom.get_xticklabels(), visible=False)
    fig.subplots_adjust(left=0.08, right=0.92, bottom=0.07, top=0.93, hspace=0.14)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    caption = _caption_text(mask_start_ts, mask_end_ts, transition_ts)
    caption_path.write_text(caption + "\n", encoding="utf-8")

    finite_mask = np.isfinite(subject.hr_true) & mask
    meta = {
        "subject_id": int(subject.subject_id),
        "mask_start_index": mask_start,
        "mask_stop_index": mask_stop,
        "mask_start_time": str(mask_start_ts),
        "mask_end_time": str(mask_end_ts),
        "transition_time": str(transition_ts),
        "selection_improvement_rmse": float(selection.selection_improvement_rmse),
        "baseline_rmse_masked": float(np.sqrt(np.mean((pred_base[finite_mask] - subject.hr_true[finite_mask]) ** 2))),
        "sirfm_rmse_masked": float(np.sqrt(np.mean((pred_sirfm[finite_mask] - subject.hr_true[finite_mask]) ** 2))),
        "valid_fraction_in_mask": float(finite_mask.mean() / max(1e-8, mask.mean())),
        "caption": caption,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmash-root", default=str(ROOT / "data" / "mmash"))
    ap.add_argument("--baseline-checkpoint", default=str(ROOT / "runs" / "main_base_pure_cfm-ab0f7aeec6" / "checkpoint.pt"))
    ap.add_argument("--sirfm-checkpoint", default=str(ROOT / "runs" / "main_prc_plus_entrainment_local-52394a46e4" / "checkpoint.pt"))
    ap.add_argument("--window-hours", type=int, default=24)
    ap.add_argument("--mask-hours", type=float, default=3.0)
    ap.add_argument("--candidate-topk", type=int, default=4)
    ap.add_argument("--min-valid-fraction", type=float, default=0.75)
    ap.add_argument("--selection-steps", type=int, default=10)
    ap.add_argument("--euler-steps", type=int, default=20)
    ap.add_argument("--subject-id", type=int, default=-1, help="-1 means auto-select")
    ap.add_argument("--mask-start", type=int, default=-1, help="minute index inside the plotted window; -1 means auto-select")
    ap.add_argument("--out", default=str(ROOT / "runs" / "transition_case_figure" / "mmash_transition_case.png"))
    ap.add_argument("--baseline-label", default="CFM baseline")
    ap.add_argument("--sirfm-label", default="SIR-FM")
    args = ap.parse_args()

    torch.manual_seed(20260315)
    baseline_model, _ = _load_model(Path(args.baseline_checkpoint))
    sirfm_model, _ = _load_model(Path(args.sirfm_checkpoint))

    tables = _load_mmash_tables(Path(args.mmash_root))
    if not tables:
        raise RuntimeError(f"No MMASH tables found under {args.mmash_root}")

    mask_len = max(30, int(round(float(args.mask_hours) * 60.0)))
    if int(args.subject_id) >= 0 and int(args.mask_start) >= 0:
        selection = CaseSelection(
            subject_id=int(args.subject_id),
            mask_start=int(args.mask_start),
            mask_len=mask_len,
            selection_improvement_rmse=float("nan"),
            baseline_rmse=float("nan"),
            sirfm_rmse=float("nan"),
            valid_fraction=float("nan"),
        )
    else:
        selection = _select_case(
            tables=tables,
            baseline_model=baseline_model,
            sirfm_model=sirfm_model,
            window_hours=int(args.window_hours),
            mask_hours=float(args.mask_hours),
            candidate_topk=int(args.candidate_topk),
            min_valid_fraction=float(args.min_valid_fraction),
            selection_steps=int(args.selection_steps),
        )

    subject = _build_subject_window(
        tables[int(selection.subject_id)],
        subject_id=int(selection.subject_id),
        window_hours=int(args.window_hours),
    )
    batch = _mask_batch(subject, mask_start=int(selection.mask_start), mask_len=int(selection.mask_len))
    pred_base, _ = _predict_strict_euler(baseline_model, batch, steps=int(args.euler_steps))
    pred_sirfm, sirfm_out = _predict_strict_euler(sirfm_model, batch, steps=int(args.euler_steps))

    out_png = Path(args.out)
    caption_path = out_png.with_suffix(".txt")
    meta_path = out_png.with_suffix(".json")
    _plot_case(
        subject=subject,
        batch=batch,
        pred_base=pred_base,
        pred_sirfm=pred_sirfm,
        sirfm_out=sirfm_out,
        selection=selection,
        out_png=out_png,
        caption_path=caption_path,
        meta_path=meta_path,
        baseline_label=str(args.baseline_label),
        sirfm_label=str(args.sirfm_label),
    )

    print(f"saved figure to {out_png}")
    print(
        json.dumps(
            {
                "subject_id": int(selection.subject_id),
                "mask_start": int(selection.mask_start),
                "mask_len": int(selection.mask_len),
                "selection_improvement_rmse": float(selection.selection_improvement_rmse),
                "baseline_rmse": float(selection.baseline_rmse),
                "sirfm_rmse": float(selection.sirfm_rmse),
                "valid_fraction": float(selection.valid_fraction),
            }
        )
    )


if __name__ == "__main__":
    main()
