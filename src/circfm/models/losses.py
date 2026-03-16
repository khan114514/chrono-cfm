from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def cfm_loss(v_pred: torch.Tensor, v_target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    sq = (v_pred - v_target) ** 2
    if weight is None:
        return sq.mean()
    w = weight.to(dtype=sq.dtype)
    return (sq * w).sum() / (w.sum() + 1e-8)


def circular_smoothness(phi_sin: torch.Tensor, phi_cos: torch.Tensor) -> torch.Tensor:
    dphi = 1.0 - (phi_sin[:, 1:] * phi_sin[:, :-1] + phi_cos[:, 1:] * phi_cos[:, :-1])
    return dphi.mean()


def entrainment_global_loss(
    phi_sin_a: torch.Tensor,
    phi_cos_a: torch.Tensor,
    phi_sin_b: torch.Tensor,
    phi_cos_b: torch.Tensor,
    delta_min: int,
) -> torch.Tensor:
    delta = float(delta_min) * 2.0 * math.pi / 1440.0
    phia = torch.atan2(phi_sin_a, phi_cos_a)
    phib = torch.atan2(phi_sin_b, phi_cos_b)
    mean_diff = torch.atan2(torch.sin(phib - phia).mean(), torch.cos(phib - phia).mean())
    return 1.0 - torch.cos(mean_diff - delta)


def entrainment_local_loss(
    phi_sin_a: torch.Tensor,
    phi_cos_a: torch.Tensor,
    phi_sin_b: torch.Tensor,
    phi_cos_b: torch.Tensor,
    delta_steps: int,
) -> torch.Tensor:
    if delta_steps == 0:
        return torch.tensor(0.0, device=phi_sin_a.device)
    t_len = int(phi_sin_a.shape[1])
    if abs(int(delta_steps)) >= t_len:
        return torch.tensor(0.0, device=phi_sin_a.device, dtype=phi_sin_a.dtype)
    if delta_steps > 0:
        pa_s, pa_c = phi_sin_a[:, :-delta_steps], phi_cos_a[:, :-delta_steps]
        pb_s, pb_c = phi_sin_b[:, delta_steps:], phi_cos_b[:, delta_steps:]
    else:
        d = -delta_steps
        pa_s, pa_c = phi_sin_a[:, d:], phi_cos_a[:, d:]
        pb_s, pb_c = phi_sin_b[:, :-d], phi_cos_b[:, :-d]
    if pa_s.numel() == 0 or pb_s.numel() == 0:
        return torch.tensor(0.0, device=phi_sin_a.device, dtype=phi_sin_a.dtype)
    return (1.0 - (pa_s * pb_s + pa_c * pb_c)).mean()


def disentangle_loss(hr_true: torch.Tensor, g_circ: torch.Tensor, g_act: torch.Tensor) -> torch.Tensor:
    return torch.mean((g_circ + g_act - hr_true) ** 2)


def moving_average_1d(x: torch.Tensor, window: int) -> torch.Tensor:
    if window <= 1:
        return x
    w = int(window)
    pad_left = w // 2
    pad_right = w - 1 - pad_left
    x2 = F.pad(x.unsqueeze(1), (pad_left, pad_right), mode="replicate")
    return F.avg_pool1d(x2, kernel_size=w, stride=1).squeeze(1)


def disentangle_lowpass_loss(
    hr_true: torch.Tensor,
    g_circ: torch.Tensor,
    g_act: torch.Tensor,
    lowpass_window: int = 60,
    w_circ: float = 1.0,
    w_act: float = 1.0,
) -> torch.Tensor:
    hr_low = moving_average_1d(hr_true, int(lowpass_window))
    hr_high = hr_true - hr_low
    l_circ = torch.mean((g_circ - hr_low) ** 2)
    l_act = torch.mean((g_act - hr_high) ** 2)
    return float(w_circ) * l_circ + float(w_act) * l_act


def lowfreq_tv_loss(g_circ: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(g_circ[:, 1:] - g_circ[:, :-1]))


def prc_anticollapse_loss(prc_gate: torch.Tensor, std_min: float = 0.05) -> torch.Tensor:
    std = torch.std(prc_gate)
    target = torch.tensor(float(std_min), device=prc_gate.device, dtype=prc_gate.dtype)
    return torch.relu(target - std) ** 2


def mech_lowfreq_prior_loss(
    x_pred: torch.Tensor,
    x_mech: torch.Tensor,
    lowpass_window: int = 60,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    x_pred_low = moving_average_1d(x_pred, int(lowpass_window))
    x_mech_low = moving_average_1d(x_mech, int(lowpass_window))
    sq = (x_pred_low - x_mech_low) ** 2
    if weight is None:
        return torch.mean(sq)
    w = weight.to(dtype=sq.dtype)
    return (sq * w).sum() / (w.sum() + 1e-8)
