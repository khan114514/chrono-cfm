from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.stats import spearmanr


def circadian_is_iv(x: np.ndarray, period: int = 1440) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < max(4, period):
        return float("nan"), float("nan")
    mu = float(np.mean(x))
    denom = float(np.sum((x - mu) ** 2))
    if denom <= 1e-12:
        return float("nan"), float("nan")

    p = int(period)
    m = (n // p) * p
    if m < p:
        return float("nan"), float("nan")
    x2 = x[:m].reshape(-1, p)
    prof = np.mean(x2, axis=0)
    is_val = (m * float(np.sum((prof - mu) ** 2))) / (p * denom + 1e-12)
    iv_val = (n * float(np.sum(np.diff(x) ** 2))) / ((n - 1) * denom + 1e-12)
    return float(is_val), float(iv_val)


def _circular_rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if n == 0:
        return y
    w = int(max(1, window))
    if w >= n:
        return np.full(n, np.mean(y))
    yy = np.concatenate([y, y[: w - 1]])
    cs = np.cumsum(np.concatenate([[0.0], yy]))
    out = (cs[w:] - cs[:-w]) / float(w)
    return out[:n]


def l5_m10_ra(x: np.ndarray, period: int = 1440) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < max(600, period):
        return float("nan"), float("nan"), float("nan")
    p = int(period)
    m = (n // p) * p
    if m < p:
        return float("nan"), float("nan"), float("nan")
    x2 = x[:m].reshape(-1, p)
    prof = np.mean(x2, axis=0)
    l5 = float(np.min(_circular_rolling_mean(prof, 300)))
    m10 = float(np.max(_circular_rolling_mean(prof, 600)))
    ra = (m10 - l5) / (m10 + l5 + 1e-12)
    return l5, m10, float(ra)


def bootstrap_spearman(
    x: Iterable[float],
    y: Iterable[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    xa = np.asarray(list(x), dtype=np.float64)
    ya = np.asarray(list(y), dtype=np.float64)
    m = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[m]
    ya = ya[m]
    n = xa.size
    if n < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rho, p = spearmanr(xa, ya)
    if not np.isfinite(rho):
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    boots = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        r, _ = spearmanr(xa[idx], ya[idx])
        if np.isfinite(r):
            boots.append(float(r))
    if not boots:
        return float(rho), float(p), float("nan"), float("nan")
    lo, hi = np.percentile(np.asarray(boots), [2.5, 97.5])
    return float(rho), float(p), float(lo), float(hi)


def hypnogram_sleep_metrics(
    onsets_sec: np.ndarray,
    durations_sec: np.ndarray,
    labels: list[str],
) -> dict[str, float]:
    stages = [s.strip() for s in labels]
    if len(stages) == 0:
        return {}
    w_tokens = {"Sleep stage W", "W", "Wake", "Sleep stage ?"}
    sleep_tokens = {"Sleep stage 1", "Sleep stage 2", "Sleep stage 3", "Sleep stage 4", "Sleep stage R", "R"}

    total_min = float(np.sum(durations_sec) / 60.0)
    idx_sleep = [i for i, s in enumerate(stages) if s in sleep_tokens]
    if not idx_sleep:
        return {
            "recording_min": total_min,
            "sleep_onset_min": float("nan"),
            "final_sleep_end_min": float("nan"),
            "tst_min": 0.0,
            "waso_min": float("nan"),
            "sleep_efficiency": float("nan"),
            "awakenings_per_hour": float("nan"),
        }
    i0 = idx_sleep[0]
    i1 = idx_sleep[-1]
    start_sec = float(onsets_sec[i0])
    end_sec = float(onsets_sec[i1] + durations_sec[i1])
    tst = 0.0
    waso = 0.0
    awak = 0
    prev_sleep = False
    for i in range(i0, i1 + 1):
        s = stages[i]
        dur_min = float(durations_sec[i] / 60.0)
        is_sleep = s in sleep_tokens
        is_wake = s in w_tokens
        if is_sleep:
            tst += dur_min
        if is_wake:
            waso += dur_min
        if prev_sleep and is_wake:
            awak += 1
        prev_sleep = is_sleep
    tib_min = max(1e-6, (end_sec - start_sec) / 60.0)
    return {
        "recording_min": total_min,
        "sleep_onset_min": start_sec / 60.0,
        "final_sleep_end_min": end_sec / 60.0,
        "tst_min": float(tst),
        "waso_min": float(waso),
        "sleep_efficiency": float(tst / tib_min),
        "awakenings_per_hour": float(awak / max(1e-6, tst / 60.0)),
    }
