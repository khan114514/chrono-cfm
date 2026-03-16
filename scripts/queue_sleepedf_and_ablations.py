#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(f"[{ts}] {msg}", flush=True)


def _run(cmd: Sequence[str], cwd: Path) -> None:
    _log(f"run: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _pgrep(pattern: str) -> list[str]:
    p = subprocess.run(
        ["pgrep", "-af", pattern],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    return lines


def _spawn_wget_resume(url: str, zip_path: Path, log_path: Path) -> None:
    pattern = f"wget -c -O {zip_path}"
    if _pgrep(pattern):
        _log("downloader already running; skip spawn")
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("a", encoding="utf-8")
    _log(f"spawn downloader: wget -c -O {zip_path} {url}")
    subprocess.Popen(
        ["wget", "-c", "-O", str(zip_path), url],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def _kill_wget_for(zip_path: Path) -> None:
    pattern = f"wget -c -O {zip_path}"
    lines = _pgrep(pattern)
    if not lines:
        return
    _log(f"stopping downloader(s): {len(lines)}")
    subprocess.run(["pkill", "-f", pattern], check=False)


def _wait_for_complete_zip(zip_path: Path, expected_bytes: int, poll_seconds: int) -> None:
    if poll_seconds < 1:
        raise ValueError("poll_seconds must be >= 1")

    while True:
        size = zip_path.stat().st_size if zip_path.exists() else 0
        remaining = max(0, expected_bytes - size)
        pct = 100.0 * size / expected_bytes if expected_bytes > 0 else 0.0
        _log(f"zip_size={size} expected={expected_bytes} remaining={remaining} pct={pct:.4f}%")
        if size >= expected_bytes:
            break
        time.sleep(poll_seconds)


def _verify_zip(zip_path: Path) -> None:
    _log("verifying zip integrity ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"zip integrity failed at entry: {bad}")
        _log(f"zip verified, entries={len(zf.infolist())}")


def _extract_zip(zip_path: Path, extract_root: Path) -> None:
    _log(f"extracting {zip_path} -> {extract_root}")
    extract_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(path=extract_root)
    _log("extract done")


def _discover_hypnogram_dir(extract_root: Path) -> Path | None:
    candidates = [
        extract_root / "1.0.0" / "sleep-cassette",
        extract_root / "sleep-edfx" / "1.0.0" / "sleep-cassette",
        extract_root / "physionet.org" / "files" / "sleep-edfx" / "1.0.0" / "sleep-cassette",
    ]
    for d in candidates:
        if d.exists() and any(d.glob("*Hypnogram.edf")):
            return d
    return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Wait for Sleep-EDF zip completion, then extract and run ablation suite."
    )
    ap.add_argument(
        "--zip-path",
        default=str(ROOT / "data" / "physionet" / "sleep-edfx-1.0.0.zip"),
        help="Path to sleep-edfx zip file.",
    )
    ap.add_argument(
        "--expected-bytes",
        type=int,
        default=8715317980,
        help="Expected complete zip size in bytes.",
    )
    ap.add_argument(
        "--extract-root",
        default=str(ROOT / "data" / "physionet"),
        help="Directory to extract zip into.",
    )
    ap.add_argument(
        "--poll-seconds",
        type=int,
        default=60,
        help="Polling interval while waiting for zip completion.",
    )
    ap.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python executable used for downstream scripts.",
    )
    ap.add_argument(
        "--download-url",
        default="https://physionet.org/content/sleep-edfx/get-zip/1.0.0/",
        help="Sleep-EDF zip url for auto-resume downloader.",
    )
    ap.add_argument(
        "--download-log",
        default=str(ROOT / "runs" / "logs" / "sleep_edfx_setsid.log"),
        help="Downloader log path.",
    )
    ap.add_argument(
        "--repair-attempts",
        type=int,
        default=3,
        help="How many full redownload repair attempts when zip integrity fails.",
    )
    ap.add_argument(
        "--mode",
        choices=["ablation_only", "full_suite"],
        default="full_suite",
        help="Run only ablation grid or full suite.",
    )
    ap.add_argument(
        "--skip-extract-if-present",
        action="store_true",
        help="If set, skip extraction when hypnogram files already present.",
    )
    args = ap.parse_args()

    zip_path = Path(args.zip_path)
    extract_root = Path(args.extract_root)
    py = args.python_bin
    download_log = Path(args.download_log)

    _log("queue started")
    attempt = 0
    while True:
        _spawn_wget_resume(args.download_url, zip_path, download_log)
        _wait_for_complete_zip(zip_path, args.expected_bytes, args.poll_seconds)
        try:
            _verify_zip(zip_path)
            break
        except Exception as e:
            attempt += 1
            _log(f"zip verify failed attempt={attempt}: {e}")
            if attempt > args.repair_attempts:
                raise RuntimeError(f"zip verify failed after {args.repair_attempts} repair attempts") from e
            _kill_wget_for(zip_path)
            if zip_path.exists():
                zip_path.unlink()
            aria2_meta = Path(str(zip_path) + ".aria2")
            if aria2_meta.exists():
                aria2_meta.unlink()
            _log("corrupt zip removed; restarting download from scratch")
            time.sleep(3)

    hypnogram_dir = _discover_hypnogram_dir(extract_root)
    if args.skip_extract_if_present and hypnogram_dir is not None:
        _log(f"skip extract: existing hypnogram dir {hypnogram_dir}")
    else:
        _extract_zip(zip_path, extract_root)
        hypnogram_dir = _discover_hypnogram_dir(extract_root)

    _run(
        [py, "scripts/run_ablation_grid.py", "--config-dir", "configs/ablations", "--out", "runs/summary.csv"],
        cwd=ROOT,
    )
    _run([py, "scripts/summarize_results.py", "--summary", "runs/summary.csv", "--outdir", "runs"], cwd=ROOT)

    if args.mode == "full_suite":
        _run(
            [py, "scripts/run_task_ladders.py", "--config-dir", "configs/ablations", "--summary", "runs/task_ladder_summary.csv"],
            cwd=ROOT,
        )
        _run(
            [
                py,
                "scripts/run_full_model_diagnostics.py",
                "--base-config",
                "configs/ablations/full_model.yaml",
                "--out",
                "runs/full_model_diagnostics.csv",
            ],
            cwd=ROOT,
        )

    if hypnogram_dir is not None:
        _run(
            [
                py,
                "scripts/extract_sleepedfx_hypnogram_metrics.py",
                "--hypnogram-dir",
                str(hypnogram_dir),
                "--out",
                "runs/sleepedfx_hypnogram_metrics.csv",
            ],
            cwd=ROOT,
        )
    else:
        _log("hypnogram dir not found after extraction; skip sleep-edfx metric extraction")

    _log("queue finished")


if __name__ == "__main__":
    main()
