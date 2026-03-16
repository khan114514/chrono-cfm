from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelOutput:
    v_pred: torch.Tensor
    phi_sin: torch.Tensor
    phi_cos: torch.Tensor
    amp: torch.Tensor
    prc_gate: torch.Tensor
    alpha_light: torch.Tensor
    x_mech: torch.Tensor
    g_circ: torch.Tensor
    g_act: torch.Tensor


class TimeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        y = self.net(x.reshape(b * t, d))
        return y.reshape(b, t, -1)


class CircadianCFM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        mcfg = cfg["model"]
        self.cfg = cfg
        hidden = int(mcfg.get("hidden", 128))
        self.max_subjects = int(mcfg.get("max_subjects", 256))

        # cond features: activity, light, tod_sin, tod_cos, missing_mask_obs, hr_obs
        self.cond_dim = 6
        self.encoder = TimeMLP(self.cond_dim, hidden, hidden)
        self.phase_head = nn.Linear(hidden, 3)

        self.prc_w = nn.Parameter(torch.zeros(2))
        self.prc_b = nn.Parameter(torch.zeros(1))
        self.alpha_light_global = nn.Parameter(torch.tensor(0.1))
        self.alpha_light_subject = nn.Embedding(self.max_subjects, 1)

        self.circ_head = TimeMLP(3, hidden, 1)
        self.act_head = TimeMLP(hidden, hidden, 1)

        vf_in = 1 + 1 + hidden + 1  # x_t, t, cond_h, x_mech
        self.vf = TimeMLP(vf_in, hidden, 1)
        # Keep mech residual numerically stable at init; raw x_mech is not in HR scale.
        self.mech_residual_scale = nn.Parameter(torch.tensor(float(mcfg.get("mech_residual_init_scale", 0.0))))

    def _phase_amp(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.phase_head(h)
        sin_raw, cos_raw, a_raw = raw[..., 0], raw[..., 1], raw[..., 2]
        norm = torch.sqrt(sin_raw**2 + cos_raw**2 + 1e-6)
        phi_sin = sin_raw / norm
        phi_cos = cos_raw / norm
        amp = F.softplus(a_raw)
        return phi_sin, phi_cos, amp

    def _alpha_light(self, subject_id: torch.Tensor, per_subject: bool) -> torch.Tensor:
        if per_subject:
            sid = subject_id.clamp(0, self.max_subjects - 1)
            return F.softplus(self.alpha_light_subject(sid)).squeeze(-1)
        return F.softplus(self.alpha_light_global).expand(subject_id.shape[0])

    def forward(
        self,
        x_t: torch.Tensor,
        t_scalar: torch.Tensor,
        cond: dict[str, torch.Tensor],
        light_override: torch.Tensor | None = None,
    ) -> ModelOutput:
        activity = cond["activity"]
        light = cond["light"] if light_override is None else light_override
        tod_sin, tod_cos = cond["tod_sin"], cond["tod_cos"]
        miss = cond["missing_mask_obs"]
        hr_obs = cond["hr_obs"]
        sid = cond["subject_id"]

        if bool(self.cfg["model"].get("no_activity", False)):
            activity = torch.zeros_like(activity)
        if bool(self.cfg["model"].get("no_light", False)):
            light = torch.zeros_like(light)
        if bool(self.cfg["model"].get("no_time_embedding", False)):
            tod_sin = torch.zeros_like(tod_sin)
            tod_cos = torch.zeros_like(tod_cos)

        x_cond = torch.stack([activity, light, tod_sin, tod_cos, miss, hr_obs], dim=-1)
        h = self.encoder(x_cond)

        if bool(self.cfg["model"].get("use_phase_head", True)):
            phi_sin, phi_cos, amp = self._phase_amp(h)
        else:
            phi_sin = tod_sin
            phi_cos = tod_cos
            amp = torch.ones_like(phi_sin)
        phi = torch.atan2(phi_sin, phi_cos)

        if bool(self.cfg["model"].get("use_prc_gating", False)):
            g = torch.tanh(self.prc_w[0] * phi_sin + self.prc_w[1] * phi_cos + self.prc_b)
            alpha = self._alpha_light(sid, bool(self.cfg["model"].get("alpha_per_subject", False)))
            prc = alpha[:, None] * light * g
        else:
            g = torch.zeros_like(phi_sin)
            alpha = torch.zeros_like(sid).float()
            prc = torch.zeros_like(light)

        # Hopf-like one-step (Euler, dt=1min) on latent oscillator z.
        dt = 1.0 / 60.0
        omega = 2.0 * math.pi / 24.0
        lam = float(self.cfg["model"].get("hopf_lambda", 0.1))
        beta = float(self.cfg["model"].get("hopf_beta", 0.1))
        z_re = amp * phi_cos
        z_im = amp * phi_sin
        r2 = z_re**2 + z_im**2
        dz_re = lam * z_re - r2 * z_re - omega * z_im + beta * prc
        dz_im = lam * z_im - r2 * z_im + omega * z_re
        z_re_next = z_re + dt * dz_re
        x_mech = z_re_next

        circ_in = torch.stack([phi_sin, phi_cos, amp], dim=-1)
        g_circ = self.circ_head(circ_in).squeeze(-1)
        g_act = self.act_head(h).squeeze(-1)

        b, tt = x_t.shape
        t_feat = t_scalar[:, None, None].expand(b, tt, 1)
        vf_in = torch.cat([x_t[..., None], t_feat, h, x_mech[..., None]], dim=-1)
        v_res = self.vf(vf_in).squeeze(-1)

        use_mech_residual = bool(self.cfg["model"].get("use_mech_residual", False))
        mech_prior_only = bool(self.cfg["model"].get("mech_prior_only", False))
        if use_mech_residual and not mech_prior_only:
            mech_mode = str(self.cfg["model"].get("mech_residual_mode", "scaled_delta")).lower()
            if mech_mode == "raw":
                v_base = x_mech - x_t
            else:
                # Scaled mechanistic delta starts near zero (scale init), avoiding early loss blow-up.
                v_base = self.mech_residual_scale * x_mech
            v_pred = v_base + v_res
        else:
            v_pred = v_res

        return ModelOutput(
            v_pred=v_pred,
            phi_sin=phi_sin,
            phi_cos=phi_cos,
            amp=amp,
            prc_gate=g,
            alpha_light=alpha,
            x_mech=x_mech,
            g_circ=g_circ,
            g_act=g_act,
        )
