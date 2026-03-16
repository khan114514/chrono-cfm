from __future__ import annotations

import copy
from pathlib import Path
import math
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from circfm.data.mmash import load_mmash
from circfm.data.pamap2 import load_pamap2, pamap2_available
from circfm.metrics.metrics import (
    circular_phase_stability,
    fragmentation_proxy,
    imputation_rmse,
    mae,
    phase_shift_effect,
    reentrainment_proxy,
    rmse,
)
from circfm.models.losses import (
    cfm_loss,
    circular_smoothness,
    disentangle_loss,
    disentangle_lowpass_loss,
    entrainment_global_loss,
    entrainment_local_loss,
    lowfreq_tv_loss,
    mech_lowfreq_prior_loss,
    moving_average_1d,
    prc_anticollapse_loss,
)
from circfm.models.model import CircadianCFM
from circfm.utils.io import dump_json
from circfm.utils.logging import CsvLogger
from circfm.utils.profiling import TrainingProfiler
from circfm.utils.seed import set_seed


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def build_dataloaders(cfg: dict[str, Any], dataset: str = "mmash") -> tuple[dict[str, DataLoader], dict[str, Any]]:
    if dataset == "mmash":
        bundle = load_mmash(cfg)
    elif dataset == "pamap2":
        cfg2 = copy.deepcopy(cfg)
        # PAMAP2 protocol recordings are short (~40-75 min), so keep a smaller transfer window.
        cfg2.setdefault("transfer", {})
        cfg2.setdefault("data", {})
        cfg2["data"]["window_size"] = int(cfg2["transfer"].get("pamap2_window_size", 45))
        cfg2["data"]["stride"] = int(cfg2["transfer"].get("pamap2_stride", 5))
        bundle = load_pamap2(cfg2)
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    bsz = int(cfg["train"].get("batch_size", 32))
    loaders = {
        "train": DataLoader(bundle.train, batch_size=bsz, shuffle=True, drop_last=False),
        "val": DataLoader(bundle.val, batch_size=bsz, shuffle=False),
        "test": DataLoader(bundle.test, batch_size=bsz, shuffle=False),
    }
    return loaders, bundle.meta


def _entrainment_aug(light: torch.Tensor, max_shift_min: int) -> tuple[torch.Tensor, int]:
    if max_shift_min <= 0:
        return light, 0
    shift = int(torch.randint(-max_shift_min, max_shift_min + 1, (1,)).item())
    return torch.roll(light, shifts=shift, dims=1), shift


def _forward_loss(
    model: CircadianCFM,
    batch: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    device: torch.device,
    *,
    step: int = 1,
    total_steps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    def _schedule_scale(prefix: str, default_warmup: float = 0.3, default_floor: float = 1.0) -> float:
        use_sched = bool(cfg["loss"].get(f"use_{prefix}_schedule", False))
        if not use_sched:
            return 1.0
        warmup_frac = float(cfg["loss"].get(f"{prefix}_warmup_frac", default_warmup))
        floor = float(cfg["loss"].get(f"{prefix}_floor_scale", default_floor))
        p = min(1.0, max(0.0, step / max(1, total_steps)))
        if p <= warmup_frac:
            return 0.0
        tail = (p - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
        return max(floor, tail)

    x1 = batch["hr"]
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=device)
    x_t = (1.0 - t[:, None]) * x0 + t[:, None] * x1
    v_target = x1 - x0

    out = model(x_t, t, batch)
    cfm_weight = None
    if bool(cfg["loss"].get("use_imputation_weighted_loss", False)):
        impute_w = float(cfg["loss"].get("imputation_weight", 2.0))
        cfm_weight = torch.ones_like(v_target)
        if impute_w != 1.0:
            cfm_weight = cfm_weight + (impute_w - 1.0) * batch["impute_mask"]
    loss_main = cfm_loss(out.v_pred, v_target, weight=cfm_weight)
    loss = loss_main

    if bool(cfg["model"].get("use_phase_head", True)):
        loss = loss + float(cfg["loss"].get("w_circular", 0.1)) * circular_smoothness(out.phi_sin, out.phi_cos)

    if bool(cfg["model"].get("use_disentangle", False)):
        disent_mode = str(cfg["loss"].get("disentangle_mode", "full")).lower()
        if disent_mode == "lowpass":
            l_dis = disentangle_lowpass_loss(
                x1,
                out.g_circ,
                out.g_act,
                lowpass_window=int(cfg["loss"].get("disentangle_lowpass_window", 60)),
                w_circ=float(cfg["loss"].get("w_disentangle_circ", 1.0)),
                w_act=float(cfg["loss"].get("w_disentangle_act", 1.0)),
            )
        else:
            l_dis = disentangle_loss(x1, out.g_circ, out.g_act)
        w_dis = float(cfg["loss"].get("w_disentangle", 0.2)) * _schedule_scale("disentangle", default_warmup=0.3, default_floor=1.0)
        loss = loss + w_dis * l_dis
        if bool(cfg["model"].get("use_lowfreq_regularizer", False)):
            loss = loss + float(cfg["loss"].get("w_lowfreq", 0.05)) * lowfreq_tv_loss(out.g_circ)

    if bool(cfg["loss"].get("use_mech_lowfreq_prior", False)):
        x1_hat = x_t + (1.0 - t[:, None]) * out.v_pred
        prior_weight = None
        if bool(cfg["loss"].get("mech_prior_on_impute_only", False)):
            prior_weight = batch["impute_mask"]
            if bool(cfg["loss"].get("mech_prior_smooth_mask", False)):
                prior_weight = moving_average_1d(
                    prior_weight,
                    int(cfg["loss"].get("mech_prior_mask_smooth_window", 15)),
                )
        loss = loss + float(cfg["loss"].get("w_mech_prior", 0.05)) * mech_lowfreq_prior_loss(
            x1_hat,
            out.x_mech,
            lowpass_window=int(cfg["loss"].get("mech_prior_lowpass_window", 60)),
            weight=prior_weight,
        )

    if bool(cfg["model"].get("use_entrainment_aug", False)):
        mode = str(cfg["model"].get("entrainment_mode", "global"))
        max_shift = int(cfg["augment"].get("max_shift_min", 120))
        if mode == "local":
            max_shift = min(max_shift, max(0, int(batch["light"].shape[1]) - 1))
        light_shift, dmin = _entrainment_aug(batch["light"], max_shift)
        out_shift = model(x_t, t, batch, light_override=light_shift)
        if mode == "local":
            l_ent = entrainment_local_loss(out.phi_sin, out.phi_cos, out_shift.phi_sin, out_shift.phi_cos, int(dmin))
        else:
            l_ent = entrainment_global_loss(out.phi_sin, out.phi_cos, out_shift.phi_sin, out_shift.phi_cos, dmin)
        w_ent = float(cfg["loss"].get("w_entrainment", 0.1))
        if bool(cfg["loss"].get("use_entrainment_schedule", False)):
            warmup_frac = float(cfg["loss"].get("ent_warmup_frac", 0.2))
            floor = float(cfg["loss"].get("ent_floor_scale", 0.2))
            p = min(1.0, max(0.0, step / max(1, total_steps)))
            if p <= warmup_frac:
                scale = 1.0
            else:
                tail = (p - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
                scale = max(floor, 1.0 - tail)
            w_ent = w_ent * scale
        loss = loss + w_ent * l_ent

    if bool(cfg["model"].get("use_prc_gating", False)) and bool(cfg["loss"].get("use_prc_anticollapse", False)):
        w_ac = float(cfg["loss"].get("w_prc_anticollapse", 1e-3))
        std_min = float(cfg["loss"].get("prc_std_min", 0.05))
        loss = loss + w_ac * prc_anticollapse_loss(out.prc_gate, std_min=std_min)

    diag = {
        "phi_var": float(torch.atan2(out.phi_sin, out.phi_cos).var().item()),
        "amp_mean": float(out.amp.mean().item()),
        "alpha_light_mean": float(out.alpha_light.mean().item()),
        "prc_gate_abs_mean": float(out.prc_gate.abs().mean().item()),
        "prc_gate_std": float(out.prc_gate.std().item()),
        "mech_pred_rmse": float(torch.sqrt(torch.mean((out.x_mech - x1) ** 2)).item()),
        "residual_norm": float(torch.mean(torch.abs(out.v_pred - (out.x_mech - x_t))).item()),
        "impute_weight_mean": float(cfm_weight.mean().item()) if cfm_weight is not None else 1.0,
    }
    return loss, loss_main, diag


def _train_steps(
    model: CircadianCFM,
    loader: DataLoader,
    cfg: dict[str, Any],
    device: torch.device,
    opt: torch.optim.Optimizer,
    max_steps: int,
    *,
    csv_logger: CsvLogger | None = None,
    writer: SummaryWriter | None = None,
    profiler: TrainingProfiler | None = None,
    desc: str = "train",
    log_every: int = 50,
) -> None:
    if len(loader) == 0:
        raise RuntimeError(f"{desc} loader is empty")
    pbar = tqdm(total=max_steps, desc=desc, leave=False)
    step = 0
    model.train()
    expected_batches = len(loader)
    while step < max_steps:
        if profiler is not None:
            profiler.start_epoch()
        batches_this_epoch = 0
        for batch in loader:
            batch = _to_device(batch, device)
            loss, loss_main, diag = _forward_loss(model, batch, cfg, device, step=step + 1, total_steps=max_steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if profiler is not None:
                profiler.record_batch()

            step += 1
            batches_this_epoch += 1
            if csv_logger is not None:
                csv_logger.log({"step": step, "loss": float(loss.item()), "cfm_loss": float(loss_main.item())})
            if writer is not None:
                writer.add_scalar(f"{desc}/loss", float(loss.item()), step)
                writer.add_scalar(f"{desc}/cfm_loss", float(loss_main.item()), step)
            if step == 1 or step % max(1, log_every) == 0:
                print(f"{desc} step={step} loss={loss.item():.6f} cfm={loss_main.item():.6f}")
                if step in {1, 50, 100}:
                    print(
                        "[flags] "
                        + f"phase={cfg['model'].get('use_phase_head', True)} "
                        + f"prc={cfg['model'].get('use_prc_gating', False)} "
                        + f"mech={cfg['model'].get('use_mech_residual', False)} "
                        + f"disent={cfg['model'].get('use_disentangle', False)} "
                        + f"entrainment={cfg['model'].get('use_entrainment_aug', False)} "
                        + f"disent_mode={cfg['loss'].get('disentangle_mode', 'full')} "
                        + f"mech_prior={cfg['loss'].get('use_mech_lowfreq_prior', False)} "
                        + f"imp_w={cfg['loss'].get('use_imputation_weighted_loss', False)}"
                    )
                    print(
                        "[evidence] "
                        + f"phi_var={diag['phi_var']:.6f} amp_mean={diag['amp_mean']:.6f} "
                        + f"alpha_light_mean={diag['alpha_light_mean']:.6f} prc_gate_abs_mean={diag['prc_gate_abs_mean']:.6f} prc_gate_std={diag['prc_gate_std']:.6f} "
                        + f"mech_pred_rmse={diag['mech_pred_rmse']:.6f} residual_norm={diag['residual_norm']:.6f} "
                        + f"impute_weight_mean={diag['impute_weight_mean']:.4f}"
                    )
            pbar.update(1)
            if step >= max_steps:
                break
        if profiler is not None:
            profiler.end_epoch(num_batches=batches_this_epoch, expected_batches=expected_batches)
    pbar.close()


def _set_transfer_mode(model: CircadianCFM, mode: str) -> list[torch.nn.Parameter]:
    mode = mode.lower()
    if mode == "full_finetune":
        for p in model.parameters():
            p.requires_grad = True
        return [p for p in model.parameters() if p.requires_grad]
    if mode == "readout_only":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.vf.parameters():
            p.requires_grad = True
        return [p for p in model.parameters() if p.requires_grad]
    raise ValueError(f"unsupported transfer mode for finetune: {mode}")


def _maybe_load_pretrain(model: CircadianCFM, cfg: dict[str, Any], device: torch.device) -> None:
    if not bool(cfg["model"].get("use_nhanes_pretrain", False)):
        return
    ckpt = cfg["model"].get("nhanes_pretrain_ckpt", "")
    if not ckpt or not Path(ckpt).exists():
        print("pretrain checkpoint unavailable, skip")
        return
    s = torch.load(ckpt, map_location=device)
    st = s.get("state_dict", s)
    model_state = model.state_dict()
    for k in list(st.keys()):
        if k.startswith("encoder.") or k.startswith("phase_head."):
            if k in model_state and model_state[k].shape == st[k].shape:
                model_state[k] = st[k]
    model.load_state_dict(model_state, strict=False)
    print(f"loaded pretrain: {ckpt}")


def train_one(cfg: dict[str, Any], override_steps: int | None = None) -> dict[str, Any]:
    set_seed(int(cfg["train"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg["train"].get("device", "auto") != "cpu" else "cpu")

    run_dir = Path(cfg["train"].get("run_dir", "runs/default"))
    run_dir.mkdir(parents=True, exist_ok=True)

    loaders, meta = build_dataloaders(cfg, dataset="mmash")
    model = CircadianCFM(cfg).to(device)
    _maybe_load_pretrain(model, cfg, device)

    writer = SummaryWriter(log_dir=str(run_dir / "tb")) if bool(cfg["train"].get("use_tensorboard", False)) else None
    csv_logger = CsvLogger(run_dir / "train_log.csv", ["step", "loss", "cfm_loss"])
    max_steps = override_steps if override_steps is not None else int(cfg["train"].get("max_steps", 2000))
    profiler = TrainingProfiler(model, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["train"].get("lr", 1e-3)))
    profiler.start_training()
    _train_steps(
        model,
        loaders["train"],
        cfg,
        device,
        opt,
        max_steps,
        csv_logger=csv_logger,
        writer=writer,
        profiler=profiler,
        desc="train",
        log_every=int(cfg["train"].get("log_every", 50)),
    )
    profile_summary = profiler.finish_training()

    metrics = evaluate(model, loaders["test"], device, cfg)
    metrics["synthetic_data"] = bool(meta.get("synthetic", False))
    metrics["run_id"] = str(cfg.get("run_id", "na"))
    metrics["eval_dataset"] = "mmash"
    print(f"[profile] {TrainingProfiler.format_summary(profile_summary)}")

    if bool(cfg.get("transfer", {}).get("run_pamap2_eval", False)):
        pamap_root = cfg["data"].get("pamap2_root", "data/pamap2")
        if pamap2_available(pamap_root):
            transfer_mode = str(cfg.get("transfer", {}).get("mode", "zero_shot")).lower()
            try:
                p_loaders, _ = build_dataloaders(cfg, dataset="pamap2")
                if transfer_mode in {"full_finetune", "readout_only"}:
                    trainable = _set_transfer_mode(model, transfer_mode)
                    if not trainable:
                        raise RuntimeError(f"no trainable params for transfer mode {transfer_mode}")
                    t_opt = torch.optim.Adam(trainable, lr=float(cfg["train"].get("lr", 1e-3)))
                    ft_steps = int(cfg.get("transfer", {}).get("finetune_steps", max(20, max_steps // 2)))
                    _train_steps(
                        model,
                        p_loaders["train"],
                        cfg,
                        device,
                        t_opt,
                        ft_steps,
                        desc=f"pamap2_{transfer_mode}",
                        log_every=max(10, int(cfg["train"].get("log_every", 50))),
                    )
                elif transfer_mode != "zero_shot":
                    raise ValueError(f"unsupported transfer mode: {transfer_mode}")
                metrics = evaluate(model, p_loaders["test"], device, cfg)
                metrics["synthetic_data"] = False
                metrics["eval_dataset"] = "pamap2"
                print(f"pamap2 transfer evaluated mode={transfer_mode}")
            except Exception as e:
                print(f"pamap2 available but eval failed, skipped: {e}")
                metrics["pamap2_unavailable"] = True
                metrics["skipped_reason"] = f"pamap2_eval_failed:{e}"
        else:
            print("pamap2 unavailable, transfer evaluation skipped")
            metrics["pamap2_unavailable"] = True
            metrics["skipped_reason"] = "pamap2_data_unavailable"

    metrics["run_id"] = str(cfg.get("run_id", "na"))
    metrics.update(profile_summary.as_dict())
    dump_json(metrics, run_dir / "metrics.json")
    torch.save({"state_dict": model.state_dict(), "config": copy.deepcopy(cfg)}, run_dir / "checkpoint.pt")
    if writer is not None:
        writer.close()
    return metrics


@torch.no_grad()
def evaluate(model: CircadianCFM, loader: DataLoader, device: torch.device, cfg: dict[str, Any]) -> dict[str, float]:
    model.eval()
    if bool(cfg.get("eval", {}).get("deterministic", True)):
        seed = int(cfg.get("eval", {}).get("seed", int(cfg.get("train", {}).get("seed", 0)) + 12345))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    pred_all, target_all, mask_all = [], [], []
    phi_sin_all, phi_cos_all = [], []
    reent = []
    shift_effects = []
    scan_rows: list[tuple[float, int, float]] = []

    for batch in loader:
        batch = _to_device(batch, device)
        x1 = batch["hr"]
        x0 = torch.randn_like(x1)
        t = torch.ones(x1.shape[0], device=device) * 0.5
        x_t = 0.5 * x0 + 0.5 * x1

        out = model(x_t, t, batch)
        x_hat = x_t + 0.5 * out.v_pred

        pred_all.append(x_hat)
        target_all.append(x1)
        mask_all.append(batch["impute_mask"])
        phi_sin_all.append(out.phi_sin)
        phi_cos_all.append(out.phi_cos)

        shift = int(cfg.get("eval", {}).get("reent_shift_min", 120))
        out_shift = model(x_t, t, batch, light_override=torch.roll(batch["light"], shifts=shift, dims=1))
        shift_effects.append(phase_shift_effect(out.phi_sin, out.phi_cos, out_shift.phi_sin, out_shift.phi_cos))
        reent.append(
            reentrainment_proxy(
                out.phi_sin,
                out.phi_cos,
                out_shift.phi_sin,
                out_shift.phi_cos,
                shift,
                threshold_rad=float(cfg.get("eval", {}).get("reent_threshold_rad", 0.2)),
                hold_min=int(cfg.get("eval", {}).get("reent_hold_min", 30)),
                max_window_min=int(cfg.get("data", {}).get("window_size", 240)),
            )
        )
        if bool(cfg.get("eval", {}).get("run_reent_scan", True)):
            thrs = cfg.get("eval", {}).get("reent_scan_thresholds", [0.2, 0.3, 0.4])
            holds = cfg.get("eval", {}).get("reent_scan_holds", [10, 30, 60])
            for thr in thrs:
                for hold in holds:
                    rt = reentrainment_proxy(
                        out.phi_sin,
                        out.phi_cos,
                        out_shift.phi_sin,
                        out_shift.phi_cos,
                        shift,
                        threshold_rad=float(thr),
                        hold_min=int(hold),
                        max_window_min=int(cfg.get("data", {}).get("window_size", 240)),
                    )
                    scan_rows.append((float(thr), int(hold), float(rt)))

    pred = torch.cat(pred_all, dim=0)
    target = torch.cat(target_all, dim=0)
    im_mask = torch.cat(mask_all, dim=0)
    ps = torch.cat(phi_sin_all, dim=0)
    pc = torch.cat(phi_cos_all, dim=0)

    reent_valid = [x for x in reent if not (isinstance(x, float) and math.isnan(x))]
    outm = {
        "rmse": rmse(pred, target),
        "mae": mae(pred, target),
        "imputation_rmse": imputation_rmse(pred, target, im_mask),
        "phase_stability": circular_phase_stability(ps, pc),
        "fragmentation_proxy": fragmentation_proxy(ps, pc),
        "reentrainment_proxy_min": float(sum(reent_valid) / max(1, len(reent_valid))) if reent_valid else float("nan"),
        "phase_shift_effect": float(sum(shift_effects) / max(1, len(shift_effects))),
    }
    if scan_rows:
        import collections

        grouped: dict[tuple[float, int], list[float]] = collections.defaultdict(list)
        win = int(cfg.get("data", {}).get("window_size", 240))
        for thr, hold, rt in scan_rows:
            grouped[(thr, hold)].append(rt)
        for (thr, hold), vals in grouped.items():
            arr = torch.tensor(vals, dtype=torch.float32)
            hit = (arr < float(win) - 1e-6).float().mean().item()
            outm[f"reent_scan_thr{thr}_hold{hold}_hit_rate"] = float(hit)
            hit_vals = arr[arr < float(win) - 1e-6]
            outm[f"reent_scan_thr{thr}_hold{hold}_median"] = float(hit_vals.median().item()) if hit_vals.numel() else float("nan")
    print(
        "[eval] "
        + " ".join(
            [
                f"rmse={outm['rmse']:.4f}",
                f"mae={outm['mae']:.4f}",
                f"imputation_rmse={outm['imputation_rmse']:.4f}",
                f"reent_min={outm['reentrainment_proxy_min']:.2f}",
            ]
        )
    )
    return outm
