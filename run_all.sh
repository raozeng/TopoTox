#!/usr/bin/env bash
# Runner script for TopoTox training, evaluation, packaging, and local dry-run tests.
# Usage: bash run_all.sh {start|status|logs|package|stop|dry-run}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

detect_python() {
    if [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
        echo "${PYTHON_BIN}"
        return
    fi
    local candidates=(
        "${SCRIPT_DIR}/.venv/bin/python"
        "${SCRIPT_DIR}/../.venv/bin/python"
        "${SCRIPT_DIR}/../../.venv/bin/python"
        "${SCRIPT_DIR}/../../../.venv/bin/python"
    )
    for cand in "${candidates[@]}"; do
        if [[ -x "$cand" ]]; then
            echo "$cand"
            return
        fi
    done
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return
    fi
    command -v python
}

PYTHON_BIN="$(detect_python)"
PID_FILE="${SCRIPT_DIR}/.topotox_run.pid"
LOG_DIR="${SCRIPT_DIR}/results/logs"
MASTER_LOG="${LOG_DIR}/master.log"

RAW_CMD="${1:-help}"
CMD="${RAW_CMD#--}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "$CMD" in
    start)
        mkdir -p "$LOG_DIR"
        if [[ -f "$PID_FILE" ]]; then
            OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
            if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
                echo "[INFO] TopoTox suite is already running (PID=$OLD_PID)."
                echo "       Use 'bash run_all.sh status' or 'bash run_all.sh logs'."
                exit 0
            fi
        fi
        echo "========================================================================"
        echo "Launching TopoTox Complete GPU Suite in background..."
        echo "  Python : $PYTHON_BIN"
        echo "  Log    : $MASTER_LOG"
        echo "========================================================================"
        nohup "$PYTHON_BIN" -u run.py --mode full "$@" >> "$MASTER_LOG" 2>&1 &
        NEW_PID=$!
        echo "$NEW_PID" > "$PID_FILE"
        sleep 1
        echo "[OK] Background process started with PID=$NEW_PID (survives SSH disconnect)."
        echo "  - Check progress : bash run_all.sh status"
        echo "  - Stream logs    : bash run_all.sh logs"
        echo "  - Package bundle : bash run_all.sh package"
        ;;

    status)
        echo "========================================================================"
        echo "TopoTox GPU Suite Status"
        echo "========================================================================"
        if [[ -f "$PID_FILE" ]]; then
            CUR_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
            if [[ -n "$CUR_PID" ]] && kill -0 "$CUR_PID" 2>/dev/null; then
                echo "Process State : RUNNING (PID=$CUR_PID)"
            else
                echo "Process State : STOPPED / FINISHED (last PID=$CUR_PID)"
            fi
        else
            echo "Process State : NOT STARTED"
        fi
        "$PYTHON_BIN" run.py --mode full --status || true
        if command -v nvidia-smi >/dev/null 2>&1; then
            echo "--- GPU Utilization ---"
            nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
        fi
        if [[ -f "$MASTER_LOG" ]]; then
            echo "--- Last 15 Lines of $MASTER_LOG ---"
            tail -n 15 "$MASTER_LOG"
        fi
        ;;

    logs)
        if [[ ! -f "$MASTER_LOG" ]]; then
            echo "[WARN] Log file not found yet at $MASTER_LOG"
            exit 1
        fi
        tail -n 40 -f "$MASTER_LOG"
        ;;

    package)
        echo "[PACKAGE] Re-aggregating & bundling experiment_results_bundle.tar.gz..."
        "$PYTHON_BIN" -u run.py --mode full --package-only "$@"
        ls -lh "${SCRIPT_DIR}/experiment_results_bundle.tar.gz"
        ;;

    stop)
        if [[ -f "$PID_FILE" ]]; then
            CUR_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
            if [[ -n "$CUR_PID" ]] && kill -0 "$CUR_PID" 2>/dev/null; then
                echo "[STOP] Sending SIGTERM to PID=$CUR_PID..."
                kill "$CUR_PID" || true
                sleep 1
                echo "[OK] Stopped PID=$CUR_PID (completed runs preserved; 'start' auto-resumes)."
            else
                echo "[INFO] Process PID=$CUR_PID is not running."
            fi
            rm -f "$PID_FILE"
        else
            echo "[INFO] No active .topotox_run.pid file found."
        fi
        ;;

    dry-run)
        echo "========================================================================"
        echo "Running isolated local dry-run test"
        echo "  Python      : $PYTHON_BIN"
        echo "  Data Dir    : ./data_dry_run (./data/processed untouched)"
        echo "  Results Dir : ./results_dry_run"
        echo "  Ckpt Dir    : ./checkpoints_dry_run"
        echo "========================================================================"
        "$PYTHON_BIN" -u run.py --mode dry-run "$@"

        for req in \
            "results_dry_run/metrics_summary.json" \
            "results_dry_run/curve_data.json" \
            "results_dry_run/mechanistic_analysis.json" \
            "results_dry_run/efficiency_benchmark.json" \
            "results_dry_run/external_eval_summary.json" \
            "results_dry_run/mutagenesis_refold.json" \
            "results_dry_run/integrity_report.json" \
            "results_dry_run/TOPOTOX_REPORT.md" \
            "results_dry_run/experiment_results_bundle.tar.gz"; do
            if [[ ! -s "${SCRIPT_DIR}/${req}" ]]; then
                echo "[ERROR] Missing ${req} after dry-run."
                exit 1
            fi
        done
        tar -tzf "${SCRIPT_DIR}/results_dry_run/experiment_results_bundle.tar.gz" | grep -q "checkpoints/best.pth"
        tar -tzf "${SCRIPT_DIR}/results_dry_run/experiment_results_bundle.tar.gz" | grep -q "results/metrics_summary.json"
        tar -tzf "${SCRIPT_DIR}/results_dry_run/experiment_results_bundle.tar.gz" | grep -q "results/external_eval_summary.json"
        tar -tzf "${SCRIPT_DIR}/results_dry_run/experiment_results_bundle.tar.gz" | grep -q "results/mutagenesis_refold.json"
        echo "[DRY-RUN PASS] Completed dry-run checks and generated results archive."
        ;;

    *)
        echo "Usage: bash run_all.sh {start|status|logs|package|stop|dry-run}"
        exit 1
        ;;
esac

