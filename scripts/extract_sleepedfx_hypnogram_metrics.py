#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

SLEEP_LABELS = {
    "Sleep stage 1",
    "Sleep stage 2",
    "Sleep stage 3",
    "Sleep stage 4",
    "Sleep stage R",
}
WAKE_LABELS = {"Sleep stage W"}
IGNORE_LABELS = {"Sleep stage ?", "Movement time"}


def _read_hypnogram(fp: Path) -> pd.DataFrame:
    r = pyedflib.EdfReader(str(fp))
    onset, duration, ann = r.readAnnotations()
    r.close()

    rows = []
    for on, du, lab in zip(onset, duration, ann):
        label = str(lab)
        if label in IGNORE_LABELS:
            continue
        rows.append({"onset_s": float(on), "duration_s": float(du), "label": label})
    return pd.DataFrame(rows)


def _sleep_metrics_from_annotations(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "time_in_bed_min": float("nan"),
            "sol_min": float("nan"),
            "tst_min": float("nan"),
            "waso_min": float("nan"),
            "sleep_efficiency": float("nan"),
            "awakenings_count": float("nan"),
            "awakenings_per_hour": float("nan"),
            "stage_transition_rate_per_hour": float("nan"),
        }

    d = df.sort_values("onset_s").copy()
    d["is_sleep"] = d["label"].isin(SLEEP_LABELS)
    d["is_wake"] = d["label"].isin(WAKE_LABELS)

    sleep_rows = d[d["is_sleep"]]
    if sleep_rows.empty:
        return {
            "time_in_bed_min": float("nan"),
            "sol_min": float("nan"),
            "tst_min": 0.0,
            "waso_min": float("nan"),
            "sleep_efficiency": float("nan"),
            "awakenings_count": float("nan"),
            "awakenings_per_hour": float("nan"),
            "stage_transition_rate_per_hour": float("nan"),
        }

    first_sleep_onset = float(sleep_rows["onset_s"].iloc[0])
    last_sleep_end = float((sleep_rows["onset_s"] + sleep_rows["duration_s"]).max())

    if last_sleep_end <= first_sleep_onset:
        return {
            "time_in_bed_min": float("nan"),
            "sol_min": float("nan"),
            "tst_min": float("nan"),
            "waso_min": float("nan"),
            "sleep_efficiency": float("nan"),
            "awakenings_count": float("nan"),
            "awakenings_per_hour": float("nan"),
            "stage_transition_rate_per_hour": float("nan"),
        }

    in_bed = d[(d["onset_s"] >= first_sleep_onset) & (d["onset_s"] < last_sleep_end)].copy()
    tib_s = last_sleep_end - first_sleep_onset
    tst_s = float(in_bed.loc[in_bed["is_sleep"], "duration_s"].sum())
    wake_s = float(in_bed.loc[in_bed["is_wake"], "duration_s"].sum())

    pre_sleep = d[d["onset_s"] < first_sleep_onset]
    sol_s = float(pre_sleep.loc[pre_sleep["is_wake"], "duration_s"].sum())

    awakenings = 0
    labels = in_bed["label"].tolist()
    for i in range(1, len(labels)):
        if labels[i - 1] in SLEEP_LABELS and labels[i] in WAKE_LABELS:
            awakenings += 1

    transitions = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            transitions += 1

    tib_h = tib_s / 3600.0
    return {
        "time_in_bed_min": tib_s / 60.0,
        "sol_min": sol_s / 60.0,
        "tst_min": tst_s / 60.0,
        "waso_min": wake_s / 60.0,
        "sleep_efficiency": float(tst_s / tib_s) if tib_s > 1e-9 else float("nan"),
        "awakenings_count": float(awakenings),
        "awakenings_per_hour": float(awakenings / tib_h) if tib_h > 1e-9 else float("nan"),
        "stage_transition_rate_per_hour": float(transitions / tib_h) if tib_h > 1e-9 else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[1]
    ap.add_argument("--hypnogram-dir", default=str(repo_root / "data" / "physionet" / "sleep-cassette"))
    ap.add_argument("--out", default=str(repo_root / "runs" / "sleepedfx_hypnogram_metrics.csv"))
    args = ap.parse_args()

    root = Path(args.hypnogram_dir)
    fps = sorted(root.glob("*-Hypnogram.edf"))
    if not fps:
        raise FileNotFoundError(f"No hypnogram edf found under {root}")

    rows = []
    for fp in fps:
        ann = _read_hypnogram(fp)
        m = _sleep_metrics_from_annotations(ann)
        rows.append({"record": fp.stem, **m})

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"saved: {out} rows={len(df)}")
    if len(df):
        cols = ["record", "sol_min", "tst_min", "waso_min", "sleep_efficiency", "awakenings_per_hour"]
        print(df[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
