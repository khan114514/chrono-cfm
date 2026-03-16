#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.metrics.metrics import imputation_rmse, mae, rmse
from circfm.training.engine import build_dataloaders, evaluate
from circfm.models.model import CircadianCFM
from circfm.utils.io import load_yaml


def _interp_from_observed(y_obs: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    n = y_obs.size
    idx = np.arange(n)
    m = obs_mask.astype(bool)
    if m.sum() == 0:
        return np.full_like(y_obs, float(np.mean(y_obs)))
    if m.sum() == 1:
        return np.full_like(y_obs, float(y_obs[m][0]))
    return np.interp(idx, idx[m], y_obs[m]).astype(np.float64)


def _ffill_from_observed(y_obs: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    n = y_obs.size
    m = obs_mask.astype(bool)
    if m.sum() == 0:
        return np.full_like(y_obs, float(np.mean(y_obs)))
    out = y_obs.copy().astype(np.float64)
    first = int(np.where(m)[0][0])
    out[:first] = out[first]
    for t in range(first + 1, n):
        if not m[t]:
            out[t] = out[t - 1]
    return out


def _fit_predict_linear(
    x: np.ndarray,
    y_obs: np.ndarray,
    obs_mask: np.ndarray,
    feat_fn: Callable[[np.ndarray], np.ndarray],
    ridge: float = 1e-3,
) -> np.ndarray:
    x_feat = feat_fn(x)
    m = obs_mask.astype(bool)
    if m.sum() < max(3, x_feat.shape[1]):
        if m.sum() == 0:
            return np.full_like(y_obs, float(np.mean(y_obs)))
        return np.full_like(y_obs, float(np.mean(y_obs[m])))
    xo = x_feat[m]
    yo = y_obs[m]
    a = xo.T @ xo + ridge * np.eye(xo.shape[1], dtype=np.float64)
    b = xo.T @ yo
    beta = np.linalg.solve(a, b)
    return x_feat @ beta


def _feat_cosinor(tod_min: np.ndarray) -> np.ndarray:
    w = 2.0 * np.pi * tod_min / 1440.0
    return np.stack([np.ones_like(w), np.sin(w), np.cos(w)], axis=1)


def _feat_cosinor_2harm(tod_min: np.ndarray) -> np.ndarray:
    w = 2.0 * np.pi * tod_min / 1440.0
    return np.stack([np.ones_like(w), np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)], axis=1)


def _feat_cosinor_behavior(tod_min: np.ndarray, act: np.ndarray, light: np.ndarray) -> np.ndarray:
    w = 2.0 * np.pi * tod_min / 1440.0
    return np.stack(
        [
            np.ones_like(w),
            np.sin(w),
            np.cos(w),
            np.sin(2 * w),
            np.cos(2 * w),
            act,
            np.log1p(np.clip(act, 0.0, None)),
            light,
        ],
        axis=1,
    )


def _predict_batch(method: str, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    hr_true = batch["hr"].cpu().numpy()
    hr_obs = batch["hr_obs"].cpu().numpy()
    # Use injected imputation mask as the strict target region for fair comparison.
    imp_mask = batch["impute_mask"].cpu().numpy()
    tod_sin = batch["tod_sin"].cpu().numpy()
    tod_cos = batch["tod_cos"].cpu().numpy()
    act = batch["activity"].cpu().numpy()
    light = batch["light"].cpu().numpy()

    out = np.zeros_like(hr_true, dtype=np.float32)
    for i in range(hr_true.shape[0]):
        y_true = hr_true[i].astype(np.float64)
        y_obs = hr_obs[i].astype(np.float64)
        obs_mask = (imp_mask[i] < 0.5).astype(np.float64)
        tod = (np.arctan2(tod_sin[i], tod_cos[i]) % (2.0 * np.pi)) * (1440.0 / (2.0 * np.pi))

        if method == "mean_observed":
            if obs_mask.sum() > 0:
                pred = np.full_like(y_true, float(np.mean(y_obs[obs_mask > 0.5])))
            else:
                pred = np.full_like(y_true, float(np.mean(y_true)))
        elif method == "median_observed":
            if obs_mask.sum() > 0:
                pred = np.full_like(y_true, float(np.median(y_obs[obs_mask > 0.5])))
            else:
                pred = np.full_like(y_true, float(np.median(y_true)))
        elif method == "last_value":
            pred = _ffill_from_observed(y_obs, obs_mask)
        elif method == "linear_interp":
            pred = _interp_from_observed(y_obs, obs_mask)
        elif method == "cosinor_24h":
            pred = _fit_predict_linear(tod, y_obs, obs_mask, _feat_cosinor)
        elif method == "cosinor_24h_2harm":
            pred = _fit_predict_linear(tod, y_obs, obs_mask, _feat_cosinor_2harm)
        elif method == "cosinor_behavior":
            f = _feat_cosinor_behavior(tod, act[i].astype(np.float64), light[i].astype(np.float64))
            pred = _fit_predict_linear(tod, y_obs, obs_mask, lambda _: f)
        elif method == "stl_ar":
            try:
                from statsmodels.tsa.ar_model import AutoReg
                from statsmodels.tsa.seasonal import STL

                z = _interp_from_observed(y_obs, obs_mask)
                stl = STL(z, period=max(2, min(144, len(z) // 2)), robust=True).fit()
                resid = z - stl.trend - stl.seasonal
                ar = AutoReg(resid, lags=min(6, max(1, len(resid) // 10)), old_names=False).fit()
                resid_hat = ar.predict(start=0, end=len(resid) - 1, dynamic=False)
                pred = stl.trend + stl.seasonal + np.asarray(resid_hat, dtype=np.float64)
                if not np.isfinite(pred).all():
                    pred = _interp_from_observed(y_obs, obs_mask)
            except Exception:
                pred = _interp_from_observed(y_obs, obs_mask)
        elif method == "prophet":
            try:
                import pandas as pd
                from prophet import Prophet

                n = y_obs.size
                ds = pd.date_range("2020-01-01", periods=n, freq="min")
                df = pd.DataFrame({"ds": ds, "y": y_obs})
                df = df[obs_mask > 0.5]
                if len(df) < 10:
                    pred = _interp_from_observed(y_obs, obs_mask)
                else:
                    m = Prophet(daily_seasonality=True, weekly_seasonality=False, yearly_seasonality=False)
                    m.fit(df)
                    future = pd.DataFrame({"ds": ds})
                    fc = m.predict(future)
                    pred = fc["yhat"].to_numpy(dtype=np.float64)
            except Exception:
                pred = _interp_from_observed(y_obs, obs_mask)
        else:
            raise ValueError(f"unknown method: {method}")
        # Strict imputation protocol: keep observed points unchanged, only fill masked points.
        pred = np.where(obs_mask > 0.5, y_obs, pred)
        out[i] = pred.astype(np.float32)
    return torch.tensor(out, dtype=torch.float32)


def _masked_mae(pred: torch.Tensor, target: torch.Tensor, impute_mask: torch.Tensor) -> float:
    m = impute_mask > 0.5
    if m.sum() == 0:
        return float("nan")
    return float(torch.mean(torch.abs(pred[m] - target[m])).item())


@torch.no_grad()
def _eval_classical(method: str, loader, max_batches: int = 0) -> dict[str, float]:
    preds, targets, masks = [], [], []
    for bi, batch in enumerate(loader):
        pred = _predict_batch(method, batch)
        preds.append(pred)
        targets.append(batch["hr"].cpu())
        masks.append(batch["impute_mask"].cpu())
        if max_batches > 0 and (bi + 1) >= max_batches:
            break
    pred = torch.cat(preds, dim=0)
    target = torch.cat(targets, dim=0)
    im = torch.cat(masks, dim=0)
    return {
        "rmse": rmse(pred, target),
        "mae_all": mae(pred, target),
        "mae_impute": _masked_mae(pred, target, im),
        "imputation_rmse": imputation_rmse(pred, target, im),
    }


@torch.no_grad()
def _eval_learned_strict_imputation(model: CircadianCFM, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets, masks = [], [], []
    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        x_obs = batch_dev["hr_obs"]
        t = torch.full((x_obs.shape[0],), 0.5, device=device)
        out = model(x_obs, t, batch_dev)
        x_hat = x_obs + 0.5 * out.v_pred
        m_obs = (batch_dev["impute_mask"] < 0.5).float()
        pred = m_obs * x_obs + (1.0 - m_obs) * x_hat
        preds.append(pred.cpu())
        targets.append(batch_dev["hr"].cpu())
        masks.append(batch_dev["impute_mask"].cpu())
    pred = torch.cat(preds, dim=0)
    target = torch.cat(targets, dim=0)
    im = torch.cat(masks, dim=0)
    return {
        "rmse": rmse(pred, target),
        "mae_all": mae(pred, target),
        "mae_impute": _masked_mae(pred, target, im),
        "imputation_rmse": imputation_rmse(pred, target, im),
    }


@torch.no_grad()
def _eval_learned_strict_euler(
    model: CircadianCFM,
    loader,
    device: torch.device,
    n_steps: int = 20,
) -> dict[str, float]:
    model.eval()
    preds, targets, masks = [], [], []
    n = max(2, int(n_steps))
    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        x = batch_dev["hr_obs"].clone()
        miss = (batch_dev["impute_mask"] > 0.5).float()
        x = x + 0.1 * torch.randn_like(x) * miss
        obs = (batch_dev["impute_mask"] < 0.5).float()
        for k in range(n):
            t = torch.full((x.shape[0],), k / float(n), device=device)
            out = model(x, t, batch_dev)
            x = x + out.v_pred / float(n)
            # Enforce strict fairness: observed points are copied exactly.
            x = obs * batch_dev["hr_obs"] + (1.0 - obs) * x
        preds.append(x.cpu())
        targets.append(batch_dev["hr"].cpu())
        masks.append(batch_dev["impute_mask"].cpu())
    pred = torch.cat(preds, dim=0)
    target = torch.cat(targets, dim=0)
    im = torch.cat(masks, dim=0)
    return {
        "rmse": rmse(pred, target),
        "mae_all": mae(pred, target),
        "mae_impute": _masked_mae(pred, target, im),
        "imputation_rmse": imputation_rmse(pred, target, im),
    }


@torch.no_grad()
def _eval_learned_official_like(model: CircadianCFM, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets, masks = [], [], []
    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        x1 = batch_dev["hr"]
        x0 = torch.randn_like(x1)
        t = torch.ones(x1.shape[0], device=device) * 0.5
        x_t = 0.5 * x0 + 0.5 * x1
        out = model(x_t, t, batch_dev)
        x_hat = x_t + 0.5 * out.v_pred
        preds.append(x_hat.cpu())
        targets.append(x1.cpu())
        masks.append(batch_dev["impute_mask"].cpu())
    pred = torch.cat(preds, dim=0)
    target = torch.cat(targets, dim=0)
    im = torch.cat(masks, dim=0)
    return {
        "rmse": rmse(pred, target),
        "mae_all": mae(pred, target),
        "mae_impute": _masked_mae(pred, target, im),
        "imputation_rmse": imputation_rmse(pred, target, im),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    ap.add_argument("--dataset", default="mmash", choices=["mmash", "pamap2"])
    ap.add_argument("--checkpoint", default="", help="optional learned model checkpoint for side-by-side comparison")
    ap.add_argument("--out", default=str(ROOT / "runs" / "classical_circadian_benchmark.csv"))
    ap.add_argument(
        "--methods",
        default="mean_observed,median_observed,last_value,linear_interp,cosinor_24h,cosinor_24h_2harm,cosinor_behavior,stl_ar,prophet",
        help="comma-separated method list",
    )
    ap.add_argument("--max-test-batches", type=int, default=0, help="if >0, evaluate only first N test batches")
    ap.add_argument(
        "--learned-eval-mode",
        default="strict_euler",
        choices=["evaluate", "strict", "strict_euler"],
        help="evaluate: official-like protocol; strict: one-step strict imputation; strict_euler: multi-step strict imputation",
    )
    ap.add_argument("--learned-euler-steps", type=int, default=20)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    cfg.setdefault("eval", {})
    cfg["eval"]["deterministic"] = True
    cfg["eval"]["seed"] = 20260305
    loaders, _ = build_dataloaders(cfg, dataset=str(args.dataset))

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    rows = []
    for m in methods:
        met = _eval_classical(m, loaders["test"], max_batches=int(args.max_test_batches))
        rows.append({"model": m, **met})
        print(f"{m}: rmse={met['rmse']:.4f} imp={met['imputation_rmse']:.4f}")

    if args.checkpoint:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        s = torch.load(args.checkpoint, map_location=device)
        ckpt_cfg = s.get("config", None)
        eval_cfg = cfg
        if isinstance(ckpt_cfg, dict):
            eval_cfg = ckpt_cfg
            eval_cfg.setdefault("eval", {})
            eval_cfg["eval"]["deterministic"] = True
            eval_cfg["eval"]["seed"] = 20260305
            eval_cfg.setdefault("transfer", {})
            eval_cfg["transfer"]["run_pamap2_eval"] = False
            loaders, _ = build_dataloaders(eval_cfg, dataset=str(args.dataset))
        model = CircadianCFM(eval_cfg).to(device)
        model.load_state_dict(s.get("state_dict", s), strict=False)
        if args.learned_eval_mode == "strict":
            if int(args.max_test_batches) > 0:
                from itertools import islice

                test_loader = list(islice(iter(loaders["test"]), int(args.max_test_batches)))
            else:
                test_loader = loaders["test"]
            learned = _eval_learned_strict_imputation(model, test_loader, device)
        elif args.learned_eval_mode == "strict_euler":
            if int(args.max_test_batches) > 0:
                from itertools import islice

                test_loader = list(islice(iter(loaders["test"]), int(args.max_test_batches)))
            else:
                test_loader = loaders["test"]
            learned = _eval_learned_strict_euler(model, test_loader, device, n_steps=int(args.learned_euler_steps))
        else:
            learned = _eval_learned_official_like(model, loaders["test"], device)
        rows.append(
            {
                "model": "your_learned_model",
                "rmse": float(learned["rmse"]),
                "mae_all": float(learned["mae_all"]),
                "mae_impute": float(learned["mae_impute"]),
                "imputation_rmse": float(learned["imputation_rmse"]),
            }
        )
        print(f"your_learned_model: rmse={learned['rmse']:.4f} imp={learned['imputation_rmse']:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "rmse", "mae_all", "mae_impute", "imputation_rmse"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
