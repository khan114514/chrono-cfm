#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from circfm.utils.profiling import TrainingProfiler


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.randn(512, 32)
    y = torch.randint(0, 4, (512,))
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

    model = nn.Sequential(
        nn.Linear(32, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    epochs = 3

    profiler = TrainingProfiler(model, device=device)
    profiler.start_training()

    for epoch in range(epochs):
        model.train()
        profiler.start_epoch()
        epoch_loss = 0.0

        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            profiler.record_batch()
            epoch_loss += float(loss.item())

        epoch_time_sec = profiler.end_epoch()
        print(
            f"epoch={epoch + 1} "
            f"loss={epoch_loss / len(loader):.4f} "
            f"time={epoch_time_sec:.3f}s "
            f"peak_mem={profiler.peak_gpu_memory_gb:.3f} GB"
        )

    summary = profiler.finish_training()
    print(TrainingProfiler.format_summary(summary))
    print(
        {
            "Params (M)": round(summary.params_m, 3),
            "Train time / epoch (s)": round(summary.train_time_per_epoch_sec, 3),
            "Total train time (h)": round(summary.total_train_time_hr, 4),
            "GPU memory (GB)": round(summary.peak_gpu_memory_gb, 3),
        }
    )


if __name__ == "__main__":
    main()
