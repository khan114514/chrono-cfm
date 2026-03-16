from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from circfm.data.nhanes_subjects import (
    PRETRAIN_SPLIT_NAME,
    load_subject_activity_windows,
    subject_ids_for_split,
)


class ShiftContrastiveDataset(Dataset):
    def __init__(
        self,
        root: str | Path | None = None,
        window_min: int = 24 * 60,
        stride_min: int = 120,
        max_shift_min: int = 120,
        allow_synthetic: bool = False,
        synthetic_n: int = 4096,
        allowed_seqn: Iterable[int] | None = None,
        split_csv: str | Path | None = None,
        split_name: str | None = None,
    ):
        self.window_min = int(window_min)
        self.max_shift_min = int(max_shift_min)
        self.allowed_subject_ids: list[int] = []
        self.split_name = str(split_name) if split_name is not None else None

        allow = {int(x) for x in allowed_seqn} if allowed_seqn is not None else None
        if split_csv is not None and split_name is not None:
            allow = subject_ids_for_split(split_csv, split_name=split_name, require_anchor_complete=False)
        self.allowed_subject_ids = sorted(allow) if allow is not None else []

        self.windows = load_subject_activity_windows(
            root,
            window_min=self.window_min,
            stride_min=int(stride_min),
            allowed_seqn=allow,
        )
        self.synthetic = False
        if not self.windows:
            if not allow_synthetic:
                raise RuntimeError("NHANES activity windows unavailable. Set allow_synthetic=True to use synthetic fallback.")
            self.windows = self._synthetic_windows(synthetic_n, self.window_min)
            self.synthetic = True

    @property
    def is_pretrain_split(self) -> bool:
        return self.split_name == PRETRAIN_SPLIT_NAME

    def __len__(self) -> int:
        return len(self.windows)

    @staticmethod
    def _synthetic_windows(n: int, t: int) -> list[np.ndarray]:
        out = []
        for _ in range(int(n)):
            m = np.arange(t)
            base = np.sin(m * 2 * np.pi / 1440.0)
            x = np.maximum(0, np.random.randn(t).astype(np.float32) + base.astype(np.float32))
            out.append(x)
        return out

    def __getitem__(self, idx: int):
        x = self.windows[idx % len(self.windows)]
        shift = np.random.randint(-self.max_shift_min, self.max_shift_min + 1)
        x_shift = np.roll(x, shift)
        return torch.tensor(x), torch.tensor(x_shift), torch.tensor(shift, dtype=torch.float32)


def nhanes_available(root: str | Path) -> bool:
    p = Path(root)
    return p.exists() and (
        any(p.rglob("*.csv"))
        or any(p.rglob("*.parquet"))
        or any(p.rglob("*.xpt"))
        or any(p.rglob("*.XPT"))
    )
