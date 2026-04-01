#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONDA_SH="/root/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV="${CONDA_ENV:-bevplace2}"
SOURCE_RUN_DIR="${SOURCE_RUN_DIR:-$PROJECT_DIR/runs/Apr01_11-49-13}"
CKPT_KIND="${CKPT_KIND:-latest}"
EXTRA_EPOCHS="${EXTRA_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_NEG="${NUM_NEG:-4}"
CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-32}"
THREADS="${THREADS:-4}"
OMP_THREADS="${OMP_THREADS:-1}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_NAME="${SESSION_NAME:-resume_$TIMESTAMP}"

SESSIONS_DIR="$PROJECT_DIR/background_sessions"
SESSION_DIR="$SESSIONS_DIR/$SESSION_NAME"
LAUNCH_SCRIPT="$SESSION_DIR/launch_command.sh"
LOG_FILE="$SESSION_DIR/train.log"
PID_FILE="$SESSION_DIR/train.pid"
INFO_FILE="$SESSION_DIR/session_info.txt"

LATEST_CKPT="$SOURCE_RUN_DIR/checkpoint.pth.tar"
BEST_CKPT="$SOURCE_RUN_DIR/model_best.pth.tar"

if [[ ! -f "$CONDA_SH" ]]; then
  echo "ERROR: missing conda init script: $CONDA_SH" >&2
  exit 1
fi

if [[ ! -d "$SOURCE_RUN_DIR" ]]; then
  echo "ERROR: missing source run dir: $SOURCE_RUN_DIR" >&2
  exit 1
fi

if [[ "$CKPT_KIND" == "latest" ]]; then
  if [[ ! -f "$LATEST_CKPT" ]]; then
    echo "ERROR: missing latest checkpoint: $LATEST_CKPT" >&2
    exit 1
  fi
elif [[ "$CKPT_KIND" == "best" ]]; then
  if [[ ! -f "$BEST_CKPT" ]]; then
    echo "ERROR: missing best checkpoint: $BEST_CKPT" >&2
    exit 1
  fi
else
  echo "ERROR: CKPT_KIND must be 'latest' or 'best', got: $CKPT_KIND" >&2
  exit 1
fi

mkdir -p "$SESSION_DIR"
ln -sfn "$SESSION_DIR" "$SESSIONS_DIR/latest"

{
  echo '#!/usr/bin/env bash'
  echo 'set -euo pipefail'
  printf 'export OMP_NUM_THREADS=%q\n' "$OMP_THREADS"
  echo 'export PYTHONUNBUFFERED=1'
  printf 'source %q\n' "$CONDA_SH"
  printf 'conda activate %q\n' "$CONDA_ENV"
  printf 'cd %q\n' "$PROJECT_DIR"
  printf 'exec python main.py --dataset bevplace --mode train --load_from %q --ckpt %q --nEpochs %q --batchSize %q --numNeg %q --cacheBatchSize %q --threads %q\n' \
    "$SOURCE_RUN_DIR" "$CKPT_KIND" "$EXTRA_EPOCHS" "$BATCH_SIZE" "$NUM_NEG" "$CACHE_BATCH_SIZE" "$THREADS"
} > "$LAUNCH_SCRIPT"

chmod +x "$LAUNCH_SCRIPT"

nohup bash "$LAUNCH_SCRIPT" > "$LOG_FILE" 2>&1 &
PID=$!
printf '%s\n' "$PID" > "$PID_FILE"

{
  echo "session_name=$SESSION_NAME"
  echo "started_at=$(date '+%Y-%m-%d %H:%M:%S')"
  echo "project_dir=$PROJECT_DIR"
  echo "source_run_dir=$SOURCE_RUN_DIR"
  echo "ckpt_kind=$CKPT_KIND"
  echo "extra_epochs=$EXTRA_EPOCHS"
  echo "batch_size=$BATCH_SIZE"
  echo "num_neg=$NUM_NEG"
  echo "cache_batch_size=$CACHE_BATCH_SIZE"
  echo "threads=$THREADS"
  echo "omp_num_threads=$OMP_THREADS"
  echo "pid=$PID"
  echo "launch_script=$LAUNCH_SCRIPT"
  echo "log_file=$LOG_FILE"
  echo "pid_file=$PID_FILE"
  echo "follow_log=tail -f \"$LOG_FILE\""
  echo "check_process=ps -fp $PID"
  echo "scan_log=rg \"Saving state to|Epoch|Recall@|Best Recall\" \"$LOG_FILE\""
  echo "watch_gpu=watch -n 2 nvidia-smi"
  echo "stop=kill $PID"
} > "$INFO_FILE"

echo "Started background training."
echo "Session dir: $SESSION_DIR"
echo "PID: $PID"
echo "Log file: $LOG_FILE"
echo "Info file: $INFO_FILE"
echo
echo "Follow log: tail -f \"$LOG_FILE\""
echo "Check process: ps -fp $PID"
echo "Watch GPU: watch -n 2 nvidia-smi"
