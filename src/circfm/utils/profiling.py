from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import torch


@dataclass(frozen=True)
class TrainingProfileSummary:
    params_m: float
    train_time_per_epoch_sec: float
    total_train_time_hr: float
    peak_gpu_memory_gb: float
    epochs_tracked: int
    total_train_time_sec: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


class TrainingProfiler:
    def __init__(self, model: torch.nn.Module, device: torch.device | str | None = None) -> None:
        self.model = model
        self.device = self._resolve_device(model, device)
        self.cuda_device = self.device if self.device.type == "cuda" and torch.cuda.is_available() else None
        self.params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

        self._train_start: float | None = None
        self._epoch_start: float | None = None
        self._epoch_times_sec: list[float] = []
        self._peak_memory_bytes = 0

    @staticmethod
    def _resolve_device(model: torch.nn.Module, device: torch.device | str | None) -> torch.device:
        if device is not None:
            return torch.device(device)
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _synchronize(self) -> None:
        if self.cuda_device is not None:
            torch.cuda.synchronize(self.cuda_device)

    def _update_peak_memory(self) -> None:
        if self.cuda_device is None:
            return
        self._peak_memory_bytes = max(
            self._peak_memory_bytes,
            int(torch.cuda.max_memory_allocated(self.cuda_device)),
        )

    @property
    def peak_gpu_memory_gb(self) -> float:
        self._update_peak_memory()
        return self._peak_memory_bytes / 1e9

    @property
    def epoch_times_sec(self) -> list[float]:
        return list(self._epoch_times_sec)

    def start_training(self) -> None:
        self._epoch_times_sec.clear()
        self._peak_memory_bytes = 0
        self._synchronize()
        if self.cuda_device is not None:
            torch.cuda.reset_peak_memory_stats(self.cuda_device)
        self._train_start = time.perf_counter()
        self._epoch_start = None

    def start_epoch(self) -> None:
        if self._train_start is None:
            raise RuntimeError("call start_training() before start_epoch()")
        self._synchronize()
        self._epoch_start = time.perf_counter()

    def record_batch(self) -> None:
        self._update_peak_memory()

    def end_epoch(
        self,
        *,
        num_batches: int | None = None,
        expected_batches: int | None = None,
    ) -> float:
        if self._epoch_start is None:
            raise RuntimeError("call start_epoch() before end_epoch()")
        self._synchronize()
        elapsed = time.perf_counter() - self._epoch_start
        if (
            num_batches is not None
            and expected_batches is not None
            and expected_batches > 0
            and 0 < num_batches < expected_batches
        ):
            elapsed = elapsed * (expected_batches / num_batches)
        self._epoch_times_sec.append(elapsed)
        self._epoch_start = None
        self._update_peak_memory()
        return elapsed

    def finish_training(self) -> TrainingProfileSummary:
        if self._train_start is None:
            raise RuntimeError("call start_training() before finish_training()")
        if self._epoch_start is not None:
            self.end_epoch()
        self._synchronize()
        total_train_time_sec = time.perf_counter() - self._train_start
        self._update_peak_memory()
        avg_epoch_time_sec = (
            sum(self._epoch_times_sec) / len(self._epoch_times_sec) if self._epoch_times_sec else 0.0
        )
        return TrainingProfileSummary(
            params_m=self.params_m,
            train_time_per_epoch_sec=avg_epoch_time_sec,
            total_train_time_hr=total_train_time_sec / 3600.0,
            peak_gpu_memory_gb=self._peak_memory_bytes / 1e9,
            epochs_tracked=len(self._epoch_times_sec),
            total_train_time_sec=total_train_time_sec,
        )

    @staticmethod
    def format_summary(summary: TrainingProfileSummary) -> str:
        return (
            f"Params (M): {summary.params_m:.3f} | "
            f"Train time / epoch: {summary.train_time_per_epoch_sec:.3f}s | "
            f"Total train time: {summary.total_train_time_hr:.4f}h | "
            f"GPU memory: {summary.peak_gpu_memory_gb:.3f} GB"
        )
