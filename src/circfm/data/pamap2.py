from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import zipfile
import io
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


def pamap2_available(root: str | Path) -> bool:
    p = Path(root)
    return p.exists() and (any(p.rglob("*.dat")) or any(p.rglob("*PAMAP2*.zip")) or any(p.rglob("*.zip")))


def _load_table(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    except Exception:
        return None
    if df.shape[1] < 3:
        return None
    t_sec = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    activity = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    hr = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    keep = t_sec.notna()
    if keep.sum() == 0:
        return None
    t_sec = t_sec[keep].to_numpy()
    activity = activity[keep].to_numpy(dtype=np.float32)
    hr = hr[keep].to_numpy(dtype=np.float32)
    t_sec = t_sec - np.nanmin(t_sec)
    ts = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(t_sec, unit="s")
    out = pd.DataFrame(
        {
            "timestamp": ts,
            "activity": activity,
            "light": np.zeros_like(activity, dtype=np.float32),
            "hr": hr,
        }
    )
    out = out.set_index("timestamp").sort_index().resample("1min").mean().reset_index()
    return out


def _load_table_from_text(raw: str) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(io.StringIO(raw), sep=r"\s+", header=None, engine="python")
    except Exception:
        return None
    if df.shape[1] < 3:
        return None
    t_sec = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    activity = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    hr = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    keep = t_sec.notna()
    if keep.sum() == 0:
        return None
    t_sec = t_sec[keep].to_numpy()
    activity = activity[keep].to_numpy(dtype=np.float32)
    hr = hr[keep].to_numpy(dtype=np.float32)
    t_sec = t_sec - np.nanmin(t_sec)
    ts = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(t_sec, unit="s")
    out = pd.DataFrame({"timestamp": ts, "activity": activity, "light": np.zeros_like(activity, dtype=np.float32), "hr": hr})
    out = out.set_index("timestamp").sort_index().resample("1min").mean().reset_index()
    return out


def _build_windows(df: pd.DataFrame, cfg: dict[str, Any], subject_id: int) -> list[dict[str, torch.Tensor]]:
    win = int(cfg["data"]["window_size"])
    stride = int(cfg["data"]["stride"])
    if len(df) < win:
        return []

    ts = df["timestamp"]
    minutes = ts.dt.hour.to_numpy() * 60 + ts.dt.minute.to_numpy()
    tod = (2.0 * np.pi * minutes / 1440.0).astype(np.float32)

    activity = df["activity"].to_numpy(dtype=np.float32)
    light = df["light"].to_numpy(dtype=np.float32)
    hr = df["hr"].to_numpy(dtype=np.float32)
    miss = np.isnan(hr).astype(np.float32)

    activity = np.nan_to_num(activity, nan=np.nanmedian(activity) if np.isfinite(activity).any() else 0.0)
    light = np.nan_to_num(light, nan=0.0)
    hr_filled = np.nan_to_num(hr, nan=np.nanmean(hr) if np.isfinite(hr).any() else 70.0)

    records = []
    for i in range(0, len(df) - win + 1, max(1, stride)):
        j = i + win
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


def load_pamap2(cfg: dict[str, Any]) -> DataBundle:
    root = Path(cfg["data"].get("pamap2_root", "data/pamap2"))
    tables: list[pd.DataFrame] = []
    for p in sorted(root.rglob("*.dat")):
        df = _load_table(p)
        if df is not None and len(df) > 0:
            tables.append(df)
    if not tables:
        for zp in sorted(root.rglob("*.zip")):
            try:
                with zipfile.ZipFile(zp) as zf:
                    for n in zf.namelist():
                        if not n.lower().endswith(".dat"):
                            continue
                        raw = zf.read(n).decode("utf-8", errors="ignore")
                        df = _load_table_from_text(raw)
                        if df is not None and len(df) > 0:
                            tables.append(df)
            except Exception:
                continue
    if not tables:
        raise RuntimeError(f"PAMAP2 data not available under {root}")

    all_records: list[dict[str, torch.Tensor]] = []
    for sid, df in enumerate(tables):
        all_records.extend(_build_windows(df, cfg, sid))
    if not all_records:
        raise RuntimeError("PAMAP2 parsing succeeded but produced no windows. Check window_size/stride and data quality.")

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
    return DataBundle(train=train, val=val, test=test, meta={"synthetic": False, "num_subjects": len(tables)})
