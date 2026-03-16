#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT}/runs/logs"
LOG_FILE="${LOG_DIR}/sleepedf_ablation_queue.log"
PID_FILE="${LOG_DIR}/sleepedf_ablation_queue.pid"

mkdir -p "${LOG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${MODE:-full_suite}"
POLL_SECONDS="${POLL_SECONDS:-60}"

nohup "${PYTHON_BIN}" "${ROOT}/scripts/queue_sleepedf_and_ablations.py" \
  --mode "${MODE}" \
  --poll-seconds "${POLL_SECONDS}" \
  > "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "queue_pid=$(cat "${PID_FILE}")"
echo "log_file=${LOG_FILE}"
