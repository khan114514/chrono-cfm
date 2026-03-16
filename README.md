# ChronoCFM

ChronoCFM is a mechanism-aware Conditional Flow Matching project for wearable heart-rate generation, imputation, transfer evaluation, and circadian proxy analysis.

The codebase centers on MMASH training, optional NHANES subject-level pretraining, PAMAP2 transfer evaluation, and external circadian anchor validation on held-out NHANES and Sleep-EDF style signals.

Author: `khan114514`  
Contact: `khan346820292@qq.com`

## What is included

- Conditional Flow Matching model with a learned phase head, PRC gating, and optional mechanistic residual path.
- MMASH data loader with synthetic fallback, so the training pipeline can be smoke-tested without private datasets.
- NHANES subject registry and frozen split generation for pretrain vs held-out anchor evaluation.
- PAMAP2 zero-shot, readout-only, and full-finetune transfer evaluation flows.
- External anchor tooling for NHANES and Sleep-EDF style circadian consistency checks.
- Plotting and paper-oriented experiment scripts for ablations, diagnostics, and checkpoint comparisons.

## Repository layout

```text
chrono-cfm/
├── configs/        # base config and ablation configs
├── scripts/        # training, evaluation, diagnostics, plotting
├── src/circfm/     # model, losses, metrics, data, utilities
├── data/           # local datasets only, ignored by Git
└── runs/           # local outputs/checkpoints only, ignored by Git
```

## Environment

Recommended:

- Python `3.10+`
- Linux
- CUDA is optional; CPU smoke tests work

Install the base environment:

```bash
pip install -r requirements.txt
```

Optional dependencies used by some analysis scripts:

- `prophet` for the Prophet baseline in `scripts/benchmark_classical_circadian.py`

If you want the full analysis stack including that baseline:

```bash
pip install prophet
```

## Installed dependencies

The repository `requirements.txt` covers the main training and analysis stack:

- PyTorch
- NumPy
- Pandas
- PyYAML
- tqdm
- TensorBoard
- scikit-learn
- SciPy
- matplotlib
- pyEDFlib
- statsmodels

## Quickstart

Smoke test:

```bash
python scripts/smoke_test.py --config configs/base.yaml
```

Train one model:

```bash
python scripts/train.py --config configs/base.yaml
```

Run the ablation grid:

```bash
python scripts/run_ablation_grid.py --config-dir configs/ablations --out runs/summary.csv
python scripts/summarize_results.py --summary runs/summary.csv
```

## Data layout

By default the code expects local datasets under:

```text
data/mmash
data/nhanes
data/pamap2
data/physionet/sleep-cassette
```

Notes:

- `data/` is intentionally ignored by Git.
- `runs/` is intentionally ignored by Git.
- If MMASH data is missing, core training scripts fall back to synthetic data for pipeline validation.
- PAMAP2 transfer evaluation is skipped when PAMAP2 data is unavailable.

## Main workflow

### 1. Build NHANES protocol artifacts

This creates hourly activity tables, subject-level circadian anchors, a subject registry, and a frozen subject split for pretraining vs held-out evaluation.

```bash
python scripts/extract_nhanes_circadian_metrics.py \
  --nhanes-root data/nhanes \
  --out runs/nhanes_circadian_subject_metrics.csv \
  --out-hourly runs/nhanes_hourly_grid.csv
```

Generated artifacts include:

- `runs/nhanes_circadian_subject_metrics.csv`
- `runs/nhanes_hourly_grid.csv`
- `runs/nhanes_subject_registry.csv`
- `runs/nhanes_subject_split_seed2026.csv`
- `runs/nhanes_anchor_eval_subjects_seed2026.csv`

### 2. Optional NHANES pretraining

```bash
python scripts/pretrain_nhanes.py \
  --config configs/base.yaml \
  --out runs/nhanes_pretrain.pt
```

This uses the pretrain split from the frozen NHANES split CSV. Run step 1 first.

### 3. Train on MMASH

```bash
python scripts/train.py --config configs/base.yaml
```

For the strongest default model, use:

```bash
python scripts/train.py --config configs/ablations/full_model.yaml
```

### 4. Evaluate held-out NHANES subject-level proxies

Infer learned proxies on the frozen held-out NHANES subject set:

```bash
python scripts/infer_nhanes_model_proxies.py \
  --hourly-csv runs/nhanes_hourly_grid.csv \
  --anchor-csv runs/nhanes_circadian_subject_metrics.csv \
  --config configs/base.yaml \
  --checkpoint runs/full_model/checkpoint.pt \
  --out runs/nhanes_model_proxies.csv
```

Run the external consistency analysis:

```bash
python scripts/external_anchor_validation.py \
  --proxy-csv runs/nhanes_model_proxies.csv \
  --anchor-csv runs/nhanes_circadian_subject_metrics.csv \
  --join-key subject_id \
  --proxies fragmentation_proxy,phase_stability \
  --anchors iv_hourly,is_hourly,ra_hourly,l5_hourly,m10_hourly \
  --covars total_activity_mean,wear_hours_mean_per_day \
  --out-prefix runs/external_anchor_nhanes
```

### 5. Sleep-EDF macro-sleep metrics

```bash
python scripts/extract_sleepedfx_hypnogram_metrics.py \
  --hypnogram-dir data/physionet/sleep-cassette \
  --out runs/sleepedfx_hypnogram_metrics.csv
```

Optional model-vs-sleep anchor analysis:

```bash
python scripts/external_anchor_sleepedf.py \
  --sleep-root data/physionet/sleep-cassette \
  --config configs/base.yaml \
  --checkpoint runs/full_model/checkpoint.pt
```

## Important scripts

- `scripts/train.py`: train one MMASH experiment
- `scripts/smoke_test.py`: minimal end-to-end pipeline validation
- `scripts/run_ablation_grid.py`: run config sweep over `configs/ablations`
- `scripts/run_full_ablation_two_datasets.py`: larger MMASH + PAMAP2 + NHANES evaluation pipeline
- `scripts/pretrain_nhanes.py`: NHANES shift-contrastive pretraining
- `scripts/infer_nhanes_model_proxies.py`: infer held-out NHANES subject-level learned proxies
- `scripts/external_anchor_validation.py`: proxy vs anchor association analysis
- `scripts/benchmark_classical_circadian.py`: classical baseline benchmark
- `scripts/plot_paper_figures.py`: figure generation from saved outputs

## Configs

Key configs:

- `configs/base.yaml`: base training config
- `configs/ablations/full_model.yaml`: strongest full model variant
- `configs/ablations/base_pure_cfm.yaml`: base CFM without the mechanism-aware extras
- `configs/ablations/pamap2_zero_shot.yaml`: transfer protocol
- `configs/ablations/pamap2_readout_ft.yaml`: readout-only transfer protocol
- `configs/ablations/pamap2_full_ft.yaml`: full finetune transfer protocol

## Outputs

Typical outputs in `runs/<experiment>/`:

- `checkpoint.pt`
- `metrics.json`
- `train_log.csv`

Summary scripts also write CSV tables directly into `runs/`.

## Reproducibility notes

- The repository includes a frozen NHANES split protocol with seed-based artifact paths.
- MMASH smoke tests and basic training can run on synthetic fallback data.
- Some scripts reference prior checkpoints under `runs/` by default; those are convenience defaults for local research workflows and can be overridden through CLI flags.

## License

No license file has been added yet. Choose and add a license before treating the repository as a true open-source release.
