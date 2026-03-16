from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zipfile
import io
import torch
from torch.utils.data import Dataset


@dataclass
class DataBundle:
    train: Dataset
    val: Dataset
    test: Dataset
    meta: dict[str, Any]


class WindowDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, torch.Tensor]],
        mask_rate: float = 0.0,
        *,
        deterministic_mask: bool = False,
        mask_seed: int = 0,
    ):
        self.records = records
        self.mask_rate = mask_rate
        self.deterministic_mask = deterministic_mask
        self.mask_seed = int(mask_seed)

    def __len__(self) -> int:
        return len(self.records)

    def _mask_contiguous(self, x: torch.Tensor, m: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mask_rate <= 0:
            return x, m, torch.zeros_like(m)
        t = x.shape[0]
        seg = max(1, int(t * self.mask_rate))
        max_start = max(1, t - seg + 1)
        if self.deterministic_mask:
            rng = np.random.default_rng(self.mask_seed + int(idx))
            start = int(rng.integers(0, max_start))
        else:
            start = int(np.random.randint(0, max_start))
        impute_mask = torch.zeros_like(m)
        impute_mask[start : start + seg] = 1.0
        m2 = m.clone()
        m2[start : start + seg] = 0.0
        x2 = x.clone()
        x2[start : start + seg] = 0.0
        return x2, m2, impute_mask

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        r = self.records[idx]
        hr_obs, miss2, impute_mask = self._mask_contiguous(r["hr"], r["missing_mask"], idx)
        out = dict(r)
        out["hr_obs"] = hr_obs
        out["missing_mask_obs"] = miss2
        out["impute_mask"] = impute_mask
        return out


def _minute_grid(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col]).sort_values(time_col)
    start = df[time_col].min().floor("min")
    end = df[time_col].max().ceil("min")
    grid = pd.DataFrame({time_col: pd.date_range(start, end, freq="1min", tz="UTC")})
    return grid.merge(df, on=time_col, how="left")


def _build_windows(df: pd.DataFrame, cfg: dict[str, Any], subject_id: int) -> list[dict[str, torch.Tensor]]:
    win = int(cfg["data"]["window_size"])
    stride = int(cfg["data"]["stride"])

    for c in ["activity", "light", "hr"]:
        if c not in df.columns:
            df[c] = np.nan

    ts = df["timestamp"]
    minutes = ts.dt.hour.to_numpy() * 60 + ts.dt.minute.to_numpy()
    tod = (2.0 * np.pi * minutes / 1440.0).astype(np.float32)

    activity = df["activity"].to_numpy(dtype=np.float32)
    light = df["light"].to_numpy(dtype=np.float32)
    hr = df["hr"].to_numpy(dtype=np.float32)
    miss = np.isnan(hr).astype(np.float32)

    activity = np.nan_to_num(activity, nan=np.nanmedian(activity) if np.isfinite(activity).any() else 0.0)
    light = np.nan_to_num(light, nan=np.nanmedian(light) if np.isfinite(light).any() else 0.0)
    hr_filled = np.nan_to_num(hr, nan=np.nanmean(hr) if np.isfinite(hr).any() else 70.0)

    records = []
    for i in range(0, max(1, len(df) - win + 1), stride):
        j = i + win
        if j > len(df):
            break
        rec = {
            "activity": torch.tensor(activity[i:j]).float(),
            "light": torch.tensor(light[i:j]).float(),
            "tod_sin": torch.tensor(np.sin(tod[i:j])).float(),
            "tod_cos": torch.tensor(np.cos(tod[i:j])).float(),
            "missing_mask": torch.tensor(miss[i:j]).float(),
            "hr": torch.tensor(hr_filled[i:j]).float(),
            "subject_id": torch.tensor(subject_id).long(),
        }
        records.append(rec)
    return records


def _load_mmash_tables(root: Path) -> list[pd.DataFrame]:
    zip_path = root / "MMASH.zip"
    if zip_path.exists():
        return _load_mmash_from_zip(zip_path)
    candidates = list(root.rglob("*.csv")) + list(root.rglob("*.parquet"))
    out = []
    for p in candidates:
        try:
            if p.suffix == ".csv":
                df = pd.read_csv(p)
            else:
                df = pd.read_parquet(p)
            lowered = {c.lower(): c for c in df.columns}
            time_col = lowered.get("timestamp") or lowered.get("time") or lowered.get("datetime")
            if not time_col:
                continue
            rename = {}
            for k in ["activity", "light", "hr"]:
                if k in lowered:
                    rename[lowered[k]] = k
            rename[time_col] = "timestamp"
            df = df.rename(columns=rename)
            out.append(_minute_grid(df, "timestamp"))
        except Exception:
            continue
    return out


def _light_proxy(ts: pd.Series) -> np.ndarray:
    # MMASH does not expose ambient light in the public zip.
    # We use a deterministic daytime proxy to keep the model interface intact.
    h = ts.dt.hour.to_numpy()
    m = ts.dt.minute.to_numpy()
    ang = 2 * np.pi * (h * 60 + m) / 1440.0
    return np.maximum(0.0, np.sin(ang - 0.5)) * 300.0


def _load_mmash_from_zip(zip_path: Path) -> list[pd.DataFrame]:
    tables: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        users = sorted({n.split("/")[1] for n in names if n.startswith("DataPaper/user_") and n.count("/") >= 2})
        for u in users:
            acti_name = f"DataPaper/{u}/Actigraph.csv"
            if acti_name not in names:
                continue
            raw = zf.read(acti_name).decode("utf-8", errors="ignore")
            try:
                df = pd.read_csv(io.StringIO(raw))
            except Exception:
                continue
            if "day" not in df.columns or "time" not in df.columns:
                continue
            hr_col = "HR" if "HR" in df.columns else "hr"
            vm_col = "Vector Magnitude" if "Vector Magnitude" in df.columns else ("activity" if "activity" in df.columns else None)
            if vm_col is None:
                continue

            # Build a synthetic absolute timeline using day index + time-of-day.
            day = pd.to_numeric(df["day"], errors="coerce").fillna(1).astype(int).clip(lower=1)
            base = pd.Timestamp("2025-01-01", tz="UTC")
            clock = pd.to_datetime(df["time"].astype(str), format="%H:%M:%S", errors="coerce")
            hh = clock.dt.hour.fillna(0).astype(int)
            mm = clock.dt.minute.fillna(0).astype(int)
            ss = clock.dt.second.fillna(0).astype(int)
            ts = base + pd.to_timedelta(day - 1, unit="D") + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m") + pd.to_timedelta(ss, unit="s")

            out = pd.DataFrame(
                {
                    "timestamp": ts,
                    "activity": pd.to_numeric(df[vm_col], errors="coerce"),
                    "hr": pd.to_numeric(df[hr_col], errors="coerce"),
                }
            )
            out["light"] = _light_proxy(out["timestamp"])
            tables.append(_minute_grid(out, "timestamp"))
    return tables


def _synthetic_subjects(n_subj: int = 4, n_min: int = 24 * 60 * 4) -> list[pd.DataFrame]:
    base_time = pd.Timestamp("2025-01-01", tz="UTC")
    out = []
    for s in range(n_subj):
        ts = pd.date_range(base_time, periods=n_min, freq="1min")
        m = np.arange(n_min)
        tod = 2 * np.pi * (m % 1440) / 1440
        activity = np.maximum(0, np.random.randn(n_min) * 0.7 + (np.sin(tod - 1.0) + 1.0))
        light = np.maximum(0, 50 + 200 * np.maximum(0, np.sin(tod - 0.5)) + 10 * np.random.randn(n_min))
        hr = 62 + 8 * np.sin(tod + 0.4) + 3 * np.log1p(activity) + 0.01 * light + np.random.randn(n_min)
        miss = np.random.rand(n_min) < 0.08
        hr[miss] = np.nan
        out.append(pd.DataFrame({"timestamp": ts, "activity": activity, "light": light, "hr": hr}))
    return out


def load_mmash(cfg: dict[str, Any]) -> DataBundle:
    root = Path(cfg["data"].get("mmash_root", "data/mmash"))
    tables = _load_mmash_tables(root) if root.exists() else []
    synthetic = False
    if not tables:
        tables = _synthetic_subjects()
        synthetic = True

    all_records = []
    for sid, df in enumerate(tables):
        all_records.extend(_build_windows(df, cfg, sid))

    rng = np.random.default_rng(int(cfg["train"]["seed"]))
    idx = np.arange(len(all_records))
    rng.shuffle(idx)
    n = len(idx)
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    def sub(ids: np.ndarray) -> list[dict[str, torch.Tensor]]:
        return [all_records[i] for i in ids.tolist()]

    mask_rate = float(cfg["data"].get("mask_rate", 0.1))
    seed = int(cfg["train"]["seed"])
    train = WindowDataset(sub(train_idx), mask_rate=mask_rate, deterministic_mask=False, mask_seed=seed)
    val = WindowDataset(sub(val_idx), mask_rate=mask_rate, deterministic_mask=True, mask_seed=seed + 1000)
    test = WindowDataset(sub(test_idx), mask_rate=mask_rate, deterministic_mask=True, mask_seed=seed + 2000)
    return DataBundle(train=train, val=val, test=test, meta={"synthetic": synthetic, "num_subjects": len(tables)})
