from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from circfm.metrics.metrics import circular_phase_stability, fragmentation_proxy


DEFAULT_NHANES_SPLIT_SEED = 2026
DEFAULT_HELDOUT_FRACTION = 0.2
PRETRAIN_SPLIT_NAME = "pretrain"
HELDOUT_EVAL_SPLIT_NAME = "heldout_eval"
DEFAULT_STRATIFY_CANDIDATES: tuple[tuple[str, ...], ...] = (
    ("survey_cycle", "sex", "age_bin"),
    ("survey_cycle", "sex"),
    ("survey_cycle",),
)


@dataclass(frozen=True)
class NhanesSplitMetadata:
    split_seed: int
    heldout_fraction: float
    stratify_scheme: str
    n_registry: int
    n_eval_pool: int
    n_pretrain: int
    n_heldout_eval: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "split_seed": int(self.split_seed),
            "heldout_fraction": float(self.heldout_fraction),
            "stratify_scheme": str(self.stratify_scheme),
            "n_registry": int(self.n_registry),
            "n_eval_pool": int(self.n_eval_pool),
            "n_pretrain": int(self.n_pretrain),
            "n_heldout_eval": int(self.n_heldout_eval),
        }


def protocol_artifact_paths(
    out_root: str | Path,
    *,
    split_seed: int = DEFAULT_NHANES_SPLIT_SEED,
) -> dict[str, Path]:
    base = Path(out_root)
    return {
        "anchor_csv": base / "nhanes_circadian_subject_metrics.csv",
        "hourly_csv": base / "nhanes_hourly_grid.csv",
        "registry_csv": base / "nhanes_subject_registry.csv",
        "split_csv": base / f"nhanes_subject_split_seed{int(split_seed)}.csv",
        "eval_subjects_csv": base / f"nhanes_anchor_eval_subjects_seed{int(split_seed)}.csv",
    }


def _read_table(path: Path) -> pd.DataFrame | None:
    try:
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        if path.suffix.lower() == ".parquet":
            return pd.read_parquet(path)
        if path.suffix.lower() == ".xpt":
            return pd.read_sas(path, format="xport")
    except Exception:
        return None
    return None


def _cycle_from_stem(stem: str) -> str:
    s = str(stem).strip()
    if not s:
        return s
    parts = s.split("_")
    return parts[-1] if len(parts) > 1 else s


def _decode_day(x: object) -> int | None:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    if isinstance(x, (bytes, bytearray)):
        x = x.decode("utf-8", errors="ignore")
    s = str(x).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except Exception:
        return None


def _coerce_seqn(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    return out.astype("Int64")


def ensure_seqn_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "SEQN" in out.columns:
        out["SEQN"] = _coerce_seqn(out["SEQN"])
        return out
    if "subject_id" in out.columns:
        out["SEQN"] = _coerce_seqn(out["subject_id"])
        return out
    raise KeyError("expected one of ['SEQN', 'subject_id']")


def load_nhanes_demographics(root: str | Path | None) -> pd.DataFrame:
    if root is None:
        return pd.DataFrame(columns=["SEQN", "survey_cycle", "sex", "age_years", "age_bin"])

    p = Path(root)
    if not p.exists():
        return pd.DataFrame(columns=["SEQN", "survey_cycle", "sex", "age_years", "age_bin"])

    fps = sorted(p.glob("DEMO_*.xpt")) + sorted(p.glob("DEMO_*.XPT"))
    if not fps:
        fps = sorted(p.glob("DEMO*.csv")) + sorted(p.glob("DEMO*.parquet"))

    rows: list[pd.DataFrame] = []
    for fp in fps:
        df = _read_table(fp)
        if df is None or df.empty:
            continue
        upper = {str(c).upper(): c for c in df.columns}
        seqn_col = upper.get("SEQN")
        if seqn_col is None:
            continue
        age_col = upper.get("RIDAGEYR") or upper.get("AGE") or upper.get("AGE_YEARS")
        sex_col = upper.get("RIAGENDR") or upper.get("SEX") or upper.get("GENDER")
        part = pd.DataFrame(
            {
                "SEQN": _coerce_seqn(df[seqn_col]),
                "survey_cycle_demo": _cycle_from_stem(fp.stem),
                "age_years": pd.to_numeric(df[age_col], errors="coerce") if age_col is not None else np.nan,
                "sex_raw": df[sex_col] if sex_col is not None else np.nan,
            }
        )
        rows.append(part)

    if not rows:
        return pd.DataFrame(columns=["SEQN", "survey_cycle", "sex", "age_years", "age_bin"])

    demo = pd.concat(rows, ignore_index=True)
    demo = demo.dropna(subset=["SEQN"]).copy()
    demo["SEQN"] = demo["SEQN"].astype(int)

    sex_num = pd.to_numeric(demo["sex_raw"], errors="coerce")
    sex_txt = demo["sex_raw"].astype(str).str.strip().str.lower()
    sex = pd.Series(pd.NA, index=demo.index, dtype="object")
    sex.loc[sex_num == 1] = "male"
    sex.loc[sex_num == 2] = "female"
    sex.loc[sex_txt.isin({"male", "m"})] = "male"
    sex.loc[sex_txt.isin({"female", "f"})] = "female"
    demo["sex"] = sex

    age = pd.to_numeric(demo["age_years"], errors="coerce")
    age_bin = pd.Series(pd.NA, index=demo.index, dtype="object")
    age_bin.loc[(age >= 20) & (age <= 39)] = "20-39"
    age_bin.loc[(age >= 40) & (age <= 59)] = "40-59"
    age_bin.loc[age >= 60] = "60+"
    demo["age_bin"] = age_bin

    demo = demo.rename(columns={"survey_cycle_demo": "survey_cycle"})
    keep = ["SEQN", "survey_cycle", "sex", "age_years", "age_bin"]
    demo = demo[keep].drop_duplicates(subset=["SEQN"], keep="first").reset_index(drop=True)
    return demo


def load_nhanes_hourly_hr_tables(root: str | Path) -> pd.DataFrame:
    p = Path(root)
    fps = sorted(p.glob("PAXHR_*.xpt")) + sorted(p.glob("PAXHR_*.XPT"))
    if not fps:
        raise FileNotFoundError(f"No PAXHR xpt files found under {p}")

    parts: list[pd.DataFrame] = []
    for fp in fps:
        df = pd.read_sas(fp, format="xport")
        df.columns = [str(c).upper() for c in df.columns]
        need = ["SEQN", "PAXDAYH", "PAXSSNHP", "PAXAISMH", "PAXTMH"]
        miss = [c for c in need if c not in df.columns]
        if miss:
            continue
        part = df[need].copy()
        part["survey_cycle"] = _cycle_from_stem(fp.stem)
        parts.append(part)

    if not parts:
        raise RuntimeError("PAXHR files found but no valid schema rows")

    all_df = pd.concat(parts, ignore_index=True)
    all_df["SEQN"] = _coerce_seqn(all_df["SEQN"])
    all_df["day"] = all_df["PAXDAYH"].map(_decode_day)
    all_df["sec"] = pd.to_numeric(all_df["PAXSSNHP"], errors="coerce")
    all_df["activity"] = pd.to_numeric(all_df["PAXAISMH"], errors="coerce")
    all_df["valid_min"] = pd.to_numeric(all_df["PAXTMH"], errors="coerce")
    all_df = all_df.dropna(subset=["SEQN", "day", "sec", "activity"])
    all_df["SEQN"] = all_df["SEQN"].astype(int)
    all_df = all_df.sort_values(["SEQN", "day", "sec"]).copy()
    # PAXSSNHP is not guaranteed to be a clean seconds-since-midnight column in this export.
    all_df["hour"] = all_df.groupby(["SEQN", "day"]).cumcount().astype(int)
    all_df = all_df[(all_df["hour"] >= 0) & (all_df["hour"] <= 23)]
    all_df = all_df[(all_df["day"] >= 1) & (all_df["day"] <= 7)]
    return all_df[["SEQN", "survey_cycle", "day", "hour", "activity", "valid_min"]]


def build_hourly_grid(raw_hr: pd.DataFrame) -> pd.DataFrame:
    raw = ensure_seqn_column(raw_hr)
    ids = sorted(raw["SEQN"].dropna().astype(int).unique().tolist())
    rows: list[dict[str, Any]] = []
    for sid in ids:
        sub = raw[raw["SEQN"] == sid]
        survey_cycle = str(sub["survey_cycle"].iloc[0]) if "survey_cycle" in sub.columns and len(sub) else ""
        for day in range(1, 8):
            day_sub = sub[sub["day"] == day]
            hour_map = {int(r.hour): float(r.activity) for r in day_sub.itertuples(index=False)}
            valid_map = {
                int(r.hour): float(r.valid_min) if np.isfinite(r.valid_min) else np.nan
                for r in day_sub.itertuples(index=False)
            }
            for hour in range(24):
                rows.append(
                    {
                        "SEQN": int(sid),
                        "subject_id": int(sid),
                        "survey_cycle": survey_cycle,
                        "day": day,
                        "hour": hour,
                        "activity": hour_map.get(hour, np.nan),
                        "valid_min": valid_map.get(hour, np.nan),
                    }
                )
    return pd.DataFrame(rows)


def _is_iv_hourly(x: np.ndarray) -> tuple[float, float]:
    x = x.astype(float)
    if x.size < 48:
        return float("nan"), float("nan")
    if not np.isfinite(x).any():
        return float("nan"), float("nan")
    fill = np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0
    x = np.where(np.isfinite(x), x, fill)

    n = x.size
    p = 24
    mu = float(np.mean(x))
    denom = float(np.sum((x - mu) ** 2))
    if denom <= 1e-12:
        return float("nan"), float("nan")

    reshaped = x.reshape(n // p, p)
    profile = reshaped.mean(axis=0)
    is_val = (n * float(np.sum((profile - mu) ** 2))) / (p * denom)
    iv_val = (n * float(np.sum(np.diff(x) ** 2))) / ((n - 1) * denom)
    return float(is_val), float(iv_val)


def _l5_m10_hourly(x24: np.ndarray) -> tuple[float, float]:
    if x24.size != 24:
        return float("nan"), float("nan")
    if not np.isfinite(x24).any():
        return float("nan"), float("nan")
    fill = np.nanmedian(x24[np.isfinite(x24)])
    z = np.where(np.isfinite(x24), x24, fill)
    z2 = np.concatenate([z, z])
    l5 = min(float(np.mean(z2[i : i + 5])) for i in range(24))
    m10 = max(float(np.mean(z2[i : i + 10])) for i in range(24))
    return l5, m10


def compute_subject_metrics(hourly: pd.DataFrame) -> pd.DataFrame:
    work = ensure_seqn_column(hourly)
    rows: list[dict[str, Any]] = []
    for sid, sub in work.groupby("SEQN"):
        sub = sub.sort_values(["day", "hour"]).copy()
        x = sub["activity"].to_numpy(dtype=float)
        if x.size % 24 != 0:
            continue

        is_val, iv_val = _is_iv_hourly(x)

        l5s: list[float] = []
        m10s: list[float] = []
        wear_hours: list[int] = []
        for _, day_df in sub.groupby("day"):
            day_x = day_df.sort_values("hour")["activity"].to_numpy(dtype=float)
            l5, m10 = _l5_m10_hourly(day_x)
            if np.isfinite(l5):
                l5s.append(float(l5))
            if np.isfinite(m10):
                m10s.append(float(m10))
            wear_hours.append(int(np.isfinite(day_x).sum()))

        l5 = float(np.mean(l5s)) if l5s else float("nan")
        m10 = float(np.mean(m10s)) if m10s else float("nan")
        ra = float((m10 - l5) / (m10 + l5)) if np.isfinite(m10) and np.isfinite(l5) and (m10 + l5) > 1e-9 else float("nan")
        survey_cycle = str(sub["survey_cycle"].iloc[0]) if "survey_cycle" in sub.columns and len(sub) else ""

        rows.append(
            {
                "SEQN": int(sid),
                "subject_id": int(sid),
                "survey_cycle": survey_cycle,
                "n_hours": int(sub.shape[0]),
                "wear_hours_mean_per_day": float(np.mean(wear_hours)) if wear_hours else float("nan"),
                "is_hourly": is_val,
                "iv_hourly": iv_val,
                "l5_hourly": l5,
                "m10_hourly": m10,
                "ra_hourly": ra,
                "total_activity_mean": float(np.nanmean(x)),
            }
        )
    return pd.DataFrame(rows)


def build_subject_registry(
    hourly: pd.DataFrame,
    subject_metrics: pd.DataFrame,
    demographics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    hourly_df = ensure_seqn_column(hourly)
    metrics_df = ensure_seqn_column(subject_metrics)
    demo_df = ensure_seqn_column(demographics) if demographics is not None and not demographics.empty else pd.DataFrame(columns=["SEQN"])

    base = (
        hourly_df.groupby("SEQN", as_index=False)
        .agg(
            n_grid_rows=("SEQN", "size"),
            survey_cycle_hourly=("survey_cycle", "first"),
            observed_hours=("activity", lambda x: int(np.isfinite(pd.to_numeric(x, errors="coerce")).sum())),
        )
        .copy()
    )
    registry = base.merge(metrics_df, on="SEQN", how="left", suffixes=("", "_metric"))
    if not demo_df.empty:
        registry = registry.merge(demo_df, on="SEQN", how="left", suffixes=("", "_demo"))

    survey_cycle = registry.get("survey_cycle")
    if survey_cycle is None:
        survey_cycle = pd.Series(pd.NA, index=registry.index, dtype="object")
    survey_cycle = survey_cycle.where(survey_cycle.notna() & (survey_cycle.astype(str).str.len() > 0), registry.get("survey_cycle_hourly"))
    if "survey_cycle_demo" in registry.columns:
        survey_cycle = survey_cycle.where(survey_cycle.notna(), registry["survey_cycle_demo"])
    registry["survey_cycle"] = survey_cycle

    registry["subject_id"] = registry["SEQN"].astype(int)
    registry["has_activity_grid"] = registry["n_grid_rows"].fillna(0).astype(int) >= 168
    registry["has_IS"] = pd.to_numeric(registry.get("is_hourly"), errors="coerce").notna()
    registry["has_IV"] = pd.to_numeric(registry.get("iv_hourly"), errors="coerce").notna()
    registry["has_L5"] = pd.to_numeric(registry.get("l5_hourly"), errors="coerce").notna()
    registry["has_M10"] = pd.to_numeric(registry.get("m10_hourly"), errors="coerce").notna()
    registry["has_RA"] = pd.to_numeric(registry.get("ra_hourly"), errors="coerce").notna()
    registry["pretrain_eligible"] = registry["has_activity_grid"]
    registry["anchor_complete"] = (
        registry["has_activity_grid"]
        & registry["has_IS"]
        & registry["has_IV"]
        & registry["has_L5"]
        & registry["has_M10"]
        & registry["has_RA"]
    )
    registry["eval_eligible"] = registry["anchor_complete"]
    keep = [
        "SEQN",
        "subject_id",
        "survey_cycle",
        "sex",
        "age_years",
        "age_bin",
        "has_activity_grid",
        "pretrain_eligible",
        "has_IS",
        "has_IV",
        "has_L5",
        "has_M10",
        "has_RA",
        "anchor_complete",
        "eval_eligible",
        "n_hours",
        "wear_hours_mean_per_day",
        "total_activity_mean",
        "observed_hours",
    ]
    for col in keep:
        if col not in registry.columns:
            registry[col] = pd.NA
    registry = registry[keep].drop_duplicates(subset=["SEQN"]).sort_values("SEQN").reset_index(drop=True)
    return registry


def _build_stratify_labels(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    parts = []
    for col in cols:
        if col not in df.columns:
            raise KeyError(f"missing stratify column: {col}")
        part = df[col].astype("object").where(df[col].notna(), "missing").astype(str)
        parts.append(part)
    if not parts:
        return pd.Series(["all"] * len(df), index=df.index, dtype="object")
    return pd.concat(parts, axis=1).agg("::".join, axis=1)


def _stable_stratify_columns(df: pd.DataFrame, heldout_fraction: float) -> tuple[tuple[str, ...], pd.Series | None]:
    if df.empty:
        return tuple(), None
    n_test = max(1, int(round(float(heldout_fraction) * len(df))))
    for cols in DEFAULT_STRATIFY_CANDIDATES:
        try:
            labels = _build_stratify_labels(df, cols)
        except KeyError:
            continue
        counts = labels.value_counts(dropna=False)
        if counts.empty:
            continue
        if int(counts.min()) < 2:
            continue
        if int(counts.size) > n_test or int(counts.size) > (len(df) - n_test):
            continue
        return tuple(cols), labels
    return tuple(), None


def make_subject_split(
    registry: pd.DataFrame,
    *,
    split_seed: int = DEFAULT_NHANES_SPLIT_SEED,
    heldout_fraction: float = DEFAULT_HELDOUT_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, NhanesSplitMetadata]:
    reg = ensure_seqn_column(registry)
    reg = reg[reg["has_activity_grid"].fillna(False).astype(bool)].copy()
    reg["SEQN"] = reg["SEQN"].astype(int)
    if reg.empty:
        raise RuntimeError("No QC-passed NHANES subjects available for splitting")

    if "pretrain_eligible" not in reg.columns:
        reg["pretrain_eligible"] = reg["has_activity_grid"].fillna(False).astype(bool)
    if "eval_eligible" not in reg.columns:
        reg["eval_eligible"] = reg["anchor_complete"].fillna(False).astype(bool)

    eval_pool = reg[reg["eval_eligible"].fillna(False).astype(bool)].copy()
    if len(eval_pool) < 2:
        raise RuntimeError("Need at least two anchor-complete subjects for held-out evaluation")

    stratify_cols, stratify_labels = _stable_stratify_columns(eval_pool, heldout_fraction=float(heldout_fraction))
    test_size = float(heldout_fraction)
    if len(eval_pool) >= 10:
        _, heldout_ids = train_test_split(
            eval_pool["SEQN"].to_numpy(dtype=int),
            test_size=test_size,
            random_state=int(split_seed),
            stratify=stratify_labels.to_numpy(dtype=object) if stratify_labels is not None else None,
        )
    else:
        rng = np.random.default_rng(int(split_seed))
        ids = eval_pool["SEQN"].to_numpy(dtype=int).copy()
        rng.shuffle(ids)
        n_holdout = min(len(ids) - 1, max(1, int(round(test_size * len(ids)))))
        heldout_ids = ids[:n_holdout]

    heldout_set = {int(x) for x in np.asarray(heldout_ids, dtype=int).tolist()}
    split_df = reg.copy()
    split_df["split"] = PRETRAIN_SPLIT_NAME
    split_df.loc[split_df["SEQN"].isin(heldout_set), "split"] = HELDOUT_EVAL_SPLIT_NAME
    split_df["pretrain_eligible"] = split_df["pretrain_eligible"].fillna(False).astype(bool)
    split_df["eval_eligible"] = split_df["eval_eligible"].fillna(False).astype(bool)
    split_df["split_seed"] = int(split_seed)
    split_df["heldout_fraction"] = float(heldout_fraction)
    split_df["stratify_scheme"] = "+".join(stratify_cols) if stratify_cols else "unstratified"
    front_cols = [
        "SEQN",
        "subject_id",
        "split",
        "survey_cycle",
        "sex",
        "age_years",
        "age_bin",
        "has_activity_grid",
        "pretrain_eligible",
        "has_IS",
        "has_IV",
        "has_L5",
        "has_M10",
        "has_RA",
        "anchor_complete",
        "eval_eligible",
        "split_seed",
        "heldout_fraction",
        "stratify_scheme",
    ]
    split_df = split_df[[c for c in front_cols if c in split_df.columns] + [c for c in split_df.columns if c not in front_cols]]

    eval_subjects = split_df[
        (split_df["split"] == HELDOUT_EVAL_SPLIT_NAME) & split_df["eval_eligible"].fillna(False).astype(bool)
    ].copy()
    meta = NhanesSplitMetadata(
        split_seed=int(split_seed),
        heldout_fraction=float(heldout_fraction),
        stratify_scheme="+".join(stratify_cols) if stratify_cols else "unstratified",
        n_registry=int(len(split_df)),
        n_eval_pool=int(len(eval_pool)),
        n_pretrain=int((split_df["split"] == PRETRAIN_SPLIT_NAME).sum()),
        n_heldout_eval=int(len(eval_subjects)),
    )
    return split_df.sort_values("SEQN").reset_index(drop=True), eval_subjects.sort_values("SEQN").reset_index(drop=True), meta


def load_split_table(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = ensure_seqn_column(df)
    df = df.dropna(subset=["SEQN"]).copy()
    df["SEQN"] = df["SEQN"].astype(int)
    return df


def subject_ids_for_split(
    split_csv: str | Path,
    *,
    split_name: str,
    require_anchor_complete: bool = False,
) -> set[int]:
    split_df = load_split_table(split_csv)
    mask = split_df["split"].astype(str) == str(split_name)
    if require_anchor_complete:
        if "eval_eligible" in split_df.columns:
            mask = mask & split_df["eval_eligible"].fillna(False).astype(bool)
        elif "anchor_complete" in split_df.columns:
            mask = mask & split_df["anchor_complete"].fillna(False).astype(bool)
    return {int(x) for x in split_df.loc[mask, "SEQN"].dropna().astype(int).tolist()}


def subject_ids_from_table(subject_csv: str | Path) -> set[int]:
    subject_df = load_split_table(subject_csv)
    return {int(x) for x in subject_df["SEQN"].dropna().astype(int).tolist()}


def filter_frame_by_split(
    df: pd.DataFrame,
    split_csv: str | Path,
    *,
    split_name: str,
    require_anchor_complete: bool = False,
) -> pd.DataFrame:
    work = ensure_seqn_column(df)
    ids = subject_ids_for_split(split_csv, split_name=split_name, require_anchor_complete=require_anchor_complete)
    return work[work["SEQN"].isin(ids)].copy()


def filter_frame_by_subject_table(df: pd.DataFrame, subject_csv: str | Path) -> pd.DataFrame:
    work = ensure_seqn_column(df)
    ids = subject_ids_from_table(subject_csv)
    return work[work["SEQN"].isin(ids)].copy()


def prepare_subject_level_activity_inputs(
    anchor_csv: str | Path,
    hourly_csv: str | Path,
    *,
    subject_csv: str | Path | None = None,
    split_csv: str | Path | None = None,
    split_name: str = HELDOUT_EVAL_SPLIT_NAME,
    require_anchor_complete: bool = True,
    max_subjects: int = 0,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    anchor = ensure_seqn_column(pd.read_csv(anchor_csv))
    hourly = ensure_seqn_column(pd.read_csv(hourly_csv))

    if require_anchor_complete and "anchor_complete" in anchor.columns:
        anchor = anchor[anchor["anchor_complete"].fillna(False).astype(bool)].copy()

    if subject_csv is not None:
        anchor = filter_frame_by_subject_table(anchor, subject_csv)
        hourly = filter_frame_by_subject_table(hourly, subject_csv)
    elif split_csv is not None:
        anchor = filter_frame_by_split(anchor, split_csv, split_name=split_name, require_anchor_complete=require_anchor_complete)
        hourly = filter_frame_by_split(hourly, split_csv, split_name=split_name, require_anchor_complete=require_anchor_complete)

    subject_ids = sorted(set(anchor["SEQN"].dropna().astype(int).tolist()) & set(hourly["SEQN"].dropna().astype(int).tolist()))
    if int(max_subjects) > 0:
        subject_ids = subject_ids[: int(max_subjects)]
    if not subject_ids:
        raise RuntimeError("No NHANES subjects available after split filtering")

    base = hourly[hourly["SEQN"].isin(subject_ids)].copy()
    base = base.sort_values(["SEQN", "day", "hour"])
    vectors: list[np.ndarray] = []
    kept_ids: list[int] = []
    for sid, sub in base.groupby("SEQN"):
        x = sub["activity"].to_numpy(dtype=float)
        if x.size < 24:
            continue
        fill = float(np.nanmedian(x[np.isfinite(x)])) if np.isfinite(x).any() else 0.0
        x = np.where(np.isfinite(x), x, fill)
        x = np.log1p(np.maximum(0.0, x)).astype(np.float32)
        vectors.append(x)
        kept_ids.append(int(sid))

    if not vectors:
        raise RuntimeError("No valid NHANES activity vectors after split filtering")

    t_min = min(v.shape[0] for v in vectors)
    if t_min < 24:
        raise RuntimeError(f"Shortest series too short for proxy inference: {t_min}")
    arr = np.stack([v[:t_min] for v in vectors], axis=0)
    anchor = anchor[anchor["SEQN"].isin(kept_ids)].copy().sort_values("SEQN").reset_index(drop=True)
    return anchor, arr, kept_ids


def infer_subject_level_proxy_table(
    model: Any,
    activity_vectors: np.ndarray,
    subject_ids: Sequence[int],
    *,
    device: torch.device,
    batch_size: int = 512,
) -> pd.DataFrame:
    arr = np.asarray(activity_vectors, dtype=np.float32)
    kept_ids = [int(x) for x in subject_ids]
    if arr.ndim != 2 or arr.shape[0] != len(kept_ids):
        raise ValueError("activity_vectors must have shape [n_subjects, t] matching subject_ids")

    n, t_min = arr.shape
    mins = np.arange(t_min, dtype=np.float32)
    ang = 2.0 * np.pi * ((mins % 24.0) / 24.0)
    tod_sin = torch.tensor(np.sin(ang), dtype=torch.float32, device=device).unsqueeze(0)
    tod_cos = torch.tensor(np.cos(ang), dtype=torch.float32, device=device).unsqueeze(0)

    rows: list[dict[str, float | int]] = []
    with torch.no_grad():
        bs = max(1, int(batch_size))
        for i in range(0, n, bs):
            j = min(n, i + bs)
            xb = torch.tensor(arr[i:j], dtype=torch.float32, device=device)
            b = xb.shape[0]
            zeros = torch.zeros_like(xb)
            cond = {
                "activity": xb,
                "light": zeros,
                "tod_sin": tod_sin.expand(b, t_min),
                "tod_cos": tod_cos.expand(b, t_min),
                "missing_mask_obs": zeros,
                "hr_obs": zeros,
                # NHANES subjects are all unseen at MMASH train time, so use a neutral slot.
                "subject_id": torch.zeros((b,), dtype=torch.long, device=device),
            }
            out = model(
                torch.zeros((b, t_min), dtype=torch.float32, device=device),
                torch.zeros((b,), dtype=torch.float32, device=device),
                cond,
            )
            ps = out.phi_sin.detach().cpu()
            pc = out.phi_cos.detach().cpu()
            for k in range(b):
                frag = float(fragmentation_proxy(ps[k : k + 1], pc[k : k + 1]))
                rows.append(
                    {
                        "SEQN": int(kept_ids[i + k]),
                        "subject_id": int(kept_ids[i + k]),
                        "phase_stability": float(circular_phase_stability(ps[k : k + 1], pc[k : k + 1])),
                        "fragmentation_proxy": frag,
                        "signed_fragmentation": -frag,
                    }
                )
    return pd.DataFrame(rows)


def _subject_groups(df: pd.DataFrame) -> list[tuple[int | None, pd.DataFrame]]:
    lowered = {str(c).lower(): c for c in df.columns}
    subj_col = lowered.get("seqn") or lowered.get("subject_id")
    if subj_col is None:
        return [(None, df.copy())]
    seqn = pd.to_numeric(df[subj_col], errors="coerce")
    work = df.copy()
    work["_seqn"] = seqn
    work = work.dropna(subset=["_seqn"]).copy()
    groups: list[tuple[int | None, pd.DataFrame]] = []
    for sid, sub in work.groupby("_seqn"):
        groups.append((int(sid), sub.drop(columns=["_seqn"]).copy()))
    return groups


def table_to_activity_series(df: pd.DataFrame) -> np.ndarray | None:
    lowered = {str(c).lower(): c for c in df.columns}
    time_col = (
        lowered.get("timestamp")
        or lowered.get("time")
        or lowered.get("datetime")
        or lowered.get("date_time")
        or lowered.get("datetimestamp")
    )
    day_col = lowered.get("paxday") or lowered.get("day")
    hour_col = lowered.get("paxhour") or lowered.get("hour")
    minute_col = lowered.get("paxminut") or lowered.get("minute")
    day_h_col = lowered.get("paxdayh")
    sec_col = lowered.get("paxssnhp")
    act_col = (
        lowered.get("activity")
        or lowered.get("act")
        or lowered.get("counts")
        or lowered.get("paxaismh")
        or lowered.get("paxinten")
        or lowered.get("paxvmh")
        or lowered.get("paxvm")
        or lowered.get("paxcal")
        or lowered.get("mims")
        or lowered.get("value")
    )
    if act_col is None:
        return None

    if time_col is not None:
        ts = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    elif day_h_col is not None and sec_col is not None:
        day = pd.to_numeric(df[day_h_col], errors="coerce").fillna(1).astype(int).clip(lower=1)
        sec = pd.to_numeric(df[sec_col], errors="coerce").fillna(0)
        base = pd.Timestamp("2010-01-01", tz="UTC")
        ts = base + pd.to_timedelta(day - 1, unit="D") + pd.to_timedelta(sec, unit="s")
    elif day_col is not None and hour_col is not None and minute_col is not None:
        day = pd.to_numeric(df[day_col], errors="coerce").fillna(1).astype(int).clip(lower=1)
        hour = pd.to_numeric(df[hour_col], errors="coerce").fillna(0).astype(int).clip(lower=0, upper=23)
        minute = pd.to_numeric(df[minute_col], errors="coerce").fillna(0).astype(int).clip(lower=0, upper=59)
        base = pd.Timestamp("2010-01-01", tz="UTC")
        ts = base + pd.to_timedelta(day - 1, unit="D") + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(minute, unit="m")
    else:
        ts = pd.date_range("2015-01-01", periods=len(df), freq="1min", tz="UTC")

    x = pd.to_numeric(df[act_col], errors="coerce")
    tmp = pd.DataFrame({"timestamp": ts, "activity": x}).dropna(subset=["timestamp"])
    if tmp.empty:
        return None
    tmp = tmp.set_index("timestamp").sort_index().resample("1min").mean().reset_index()
    arr = tmp["activity"].to_numpy(dtype=np.float32)
    if arr.size == 0:
        return None
    if np.isfinite(arr).any():
        arr = np.nan_to_num(arr, nan=float(np.nanmedian(arr)))
    else:
        arr = np.zeros_like(arr)
    return arr


def load_subject_activity_windows(
    root: str | Path | None,
    *,
    window_min: int,
    stride_min: int,
    allowed_seqn: Iterable[int] | None = None,
) -> list[np.ndarray]:
    if root is None:
        return []
    p = Path(root)
    if not p.exists():
        return []

    allow = {int(x) for x in allowed_seqn} if allowed_seqn is not None else None
    out: list[np.ndarray] = []
    candidates = list(p.rglob("*.csv")) + list(p.rglob("*.parquet")) + list(p.rglob("*.xpt")) + list(p.rglob("*.XPT"))
    for fp in candidates:
        df = _read_table(fp)
        if df is None or df.empty:
            continue
        for sid, sub in _subject_groups(df):
            if allow is not None:
                if sid is None or int(sid) not in allow:
                    continue
            series = table_to_activity_series(sub)
            if series is None or series.shape[0] < int(window_min):
                continue
            for i in range(0, series.shape[0] - int(window_min) + 1, max(1, int(stride_min))):
                out.append(series[i : i + int(window_min)].astype(np.float32))
    return out
