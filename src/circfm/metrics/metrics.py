from __future__ import annotations

import math

import torch


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).item())


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean(torch.abs(pred - target)).item())


def imputation_rmse(pred: torch.Tensor, target: torch.Tensor, impute_mask: torch.Tensor) -> float:
    m = impute_mask > 0.5
    if m.sum() == 0:
        return float("nan")
    return float(torch.sqrt(torch.mean((pred[m] - target[m]) ** 2)).item())


def circular_phase_stability(phi_sin: torch.Tensor, phi_cos: torch.Tensor) -> float:
    phi = torch.atan2(phi_sin, phi_cos)
    d = torch.atan2(torch.sin(phi[:, 1:] - phi[:, :-1]), torch.cos(phi[:, 1:] - phi[:, :-1]))
    return float(d.var().item())


def fragmentation_proxy(phi_sin: torch.Tensor, phi_cos: torch.Tensor) -> float:
    phi = torch.atan2(phi_sin, phi_cos)
    d2 = phi[:, 2:] - 2 * phi[:, 1:-1] + phi[:, :-2]
    return float(torch.mean(d2**2).item())


def reentrainment_proxy(
    phi_sin_a: torch.Tensor,
    phi_cos_a: torch.Tensor,
    phi_sin_b: torch.Tensor,
    phi_cos_b: torch.Tensor,
    shift_min: int,
    threshold_rad: float = 0.2,
    hold_min: int = 30,
    max_window_min: int | None = None,
) -> float:
    pa = torch.atan2(phi_sin_a, phi_cos_a)
    pb = torch.atan2(phi_sin_b, phi_cos_b)
    target = shift_min * 2 * math.pi / 1440.0
    diff = torch.atan2(torch.sin(pb - pa - target), torch.cos(pb - pa - target)).abs().mean(dim=0)
    ok = (diff < threshold_rad).to(torch.int64)
    hold = max(1, int(hold_min))
    streak = 0
    for i in range(ok.numel()):
        streak = streak + 1 if int(ok[i].item()) == 1 else 0
        if streak >= hold:
            return float(i - hold + 1)
    if max_window_min is not None:
        return float(max_window_min)
    return float("nan")


def phase_shift_effect(
    phi_sin_a: torch.Tensor,
    phi_cos_a: torch.Tensor,
    phi_sin_b: torch.Tensor,
    phi_cos_b: torch.Tensor,
) -> float:
    pa = torch.atan2(phi_sin_a, phi_cos_a)
    pb = torch.atan2(phi_sin_b, phi_cos_b)
    diff = torch.atan2(torch.sin(pb - pa), torch.cos(pb - pa)).abs().mean()
    return float(diff.item())


def to_serializable(metrics: dict[str, float]) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    for k, v in metrics.items():
        if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
            out[k] = str(v)
        else:
            out[k] = float(v)
    return out
