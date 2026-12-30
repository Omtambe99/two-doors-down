#!/usr/bin/env bash
# One rented account = one cross-fitting group.  For each model, in order:
#   check (data + tokenizer + benchmark + ETA)  ->  train (resumable)  ->  score all splits  ->  pack
#   results_<model>_<group>.zip right away (so a run that dies later still returns the finished model).
#
#   bash run_account.sh A                      # account 1: xlmr on group A   (package v2 default: xlmr only)
#   bash run_account.sh B                      # account 2: xlmr on group B
#   bash run_account.sh A --models xlmr,e5     # also e5 (not needed for the v2 / t01 run)
#   bash run_account.sh A --check-only         # checks + ETA only, no training
#
# Models: xlmr = FacebookAI/xlm-roberta-large, e5 = intfloat/multilingual-e5-large, xlmr-base (small GPUs).
# v2 data (cloud_ce_xl_v2): v1's pairs + 3.94M score-only extra pairs (extra = True); the training set is v1's.
# Rerun the same command after any interruption: finished steps are skipped, training resumes from its checkpoint,
# scoring from its last 1M-pair part.  The final line lists the zip files to bring back.
#
# Environment knobs (all optional):
#   HOURS_LEFT=4.5     GPU hours left on the account when the run FIRST starts (0 = no time guard).  Each model gets an
#                      equal share of the time left.  If a model's training would not leave time to score it, the
#                      schedule is compressed (fewer steps, full LR decay) and --deadline stops training at the latest
#                      moment (best checkpoint kept).  At the planned ~1.6 h per model on an H200 it does not bind.
#   RESERVE_MIN=15     minutes kept free at the end for downloading the zips
#   DEVICE=auto        auto | cuda | cpu
#   PYTHON=...         interpreter (default: python3 or python that has torch)
#   TRAIN_ARGS / SCORE_ARGS / CHECK_ARGS   extra ce_train.py options, placed after the GPU presets (they win)
#   TRAIN_ARGS_XLMR / TRAIN_ARGS_E5        extra train options for one model
#   MODEL_XLMR / MODEL_E5                  other HF name or local dir for a key (the tag stays xlmr / e5)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"
usage() { echo "usage: bash run_account.sh <A|B> [--models xlmr[,e5]] [--check-only]"; exit 2; }
GROUP="${1:-}"
[ $# -gt 0 ] && shift
MODELS="xlmr"
CHECK_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --models) [ $# -ge 2 ] || usage; MODELS="$2"; shift 2 ;;
    --models=*) MODELS="${1#*=}"; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    *) echo "unknown option: $1"; usage ;;
  esac
done
case "$GROUP" in A|B) ;; *) usage ;; esac

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c "import torch, transformers, polars" >/dev/null 2>&1; then
      PY="$c"; break
    fi
  done
fi
[ -n "$PY" ] || { echo "ERROR: no python with torch + transformers + polars (run setup first, or set PYTHON=...)"; exit 1; }
export HF_HOME="${HF_HOME:-$HERE/hf_cache}"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 TOKENIZERS_PARALLELISM=true
DEVICE="${DEVICE:-auto}"
HOURS_LEFT="${HOURS_LEFT:-4.5}"
RESERVE_MIN="${RESERVE_MIN:-15}"
TRAIN_ARGS="${TRAIN_ARGS:-}"
SCORE_ARGS="${SCORE_ARGS:-}"
CHECK_ARGS="${CHECK_ARGS:-}"
mkdir -p logs runs

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
stage() { echo "=== STAGE $1 $GROUP $2 $(date +%s) $(ts)"; }   # parsed by the monitor cell of RUN_ME.ipynb

# ---- one run per group at a time (the notebook and a terminal must not both train the same model)
LOCK="logs/.run_${GROUP}.lock"
LPID="$(cat "$LOCK" 2>/dev/null || true)"
# a stale lock (box restarted, PID reused by another program) must not block: require that the PID is run_account.sh
if [ -n "$LPID" ] && kill -0 "$LPID" 2>/dev/null && { [ ! -r "/proc/$LPID/cmdline" ] || tr '\0' ' ' < "/proc/$LPID/cmdline" | grep -q run_account; }; then
  say "ERROR: run_account.sh $GROUP is already running (pid $(cat "$LOCK")); watch logs/run_${GROUP}.log"
  exit 3
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

model_name() {
  case "$1" in
    xlmr) echo "${MODEL_XLMR:-FacebookAI/xlm-roberta-large}" ;;
    e5) echo "${MODEL_E5:-intfloat/multilingual-e5-large}" ;;
    xlmr-base) echo "${MODEL_XLMR_BASE:-FacebookAI/xlm-roberta-base}" ;;
    *) echo "$1" ;;
  esac
}
model_tag() {
  case "$1" in
    xlmr|e5|xlmr-base) echo "$1" ;;
    *) basename "$1" | sed 's/[^A-Za-z0-9_.-]/_/g' ;;
  esac
}
per_model_args() { local v; v="TRAIN_ARGS_$(echo "$1" | tr 'a-z.-' 'A-Z__')"; echo "${!v:-}"; }

# ---- setup check + GPU presets (training effective batch stays 128 everywhere: batch x grad-accum)
stage all setup
read -r GPU_GB GPU_NAME < <("$PY" - "$DEVICE" <<'EOF'
import sys, torch
if sys.argv[1] != "cpu" and torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(int(p.total_memory / 1e9), p.name.replace(" ", "_"))
else:
    print(0, "cpu")
EOF
)
GPU_GB="${GPU_GB:-0}"
GPU_NAME="$(printf %s "$GPU_NAME" | tr -d '\015')"   # Windows test runs print CRLF
if [ "$GPU_GB" -ge 100 ]; then
  TP="--batch 128 --grad-accum 1 --infer-batch 1024"; SP="--infer-batch 2048"; PRESET="141 GB class (H200)"
elif [ "$GPU_GB" -ge 70 ]; then
  TP="--batch 128 --grad-accum 1 --infer-batch 512"; SP="--infer-batch 1024"; PRESET="80 GB class (H100/A100-80)"
elif [ "$GPU_GB" -ge 30 ]; then
  TP="--batch 64 --grad-accum 2 --infer-batch 256"; SP="--infer-batch 512"; PRESET="40-48 GB class (A100-40/L40S)"
elif [ "$GPU_GB" -ge 1 ]; then
  TP="--batch 32 --grad-accum 4 --infer-batch 128"; SP="--infer-batch 256"; PRESET="24 GB class (use xlmr-base)"
else
  TP="--batch 8 --grad-accum 16 --infer-batch 64"; SP="--infer-batch 64"; PRESET="CPU (smoke tests only)"
fi
FREE_GB=$("$PY" -c "import shutil; print(int(shutil.disk_usage('.').free / 1e9))")
say "run_account.sh group $GROUP | models $MODELS | $(uname -n) | python $PY"
say "GPU $GPU_NAME (${GPU_GB} GB) -> preset $PRESET: train '$TP', score '$SP'"
say "extra args: TRAIN_ARGS='$TRAIN_ARGS' SCORE_ARGS='$SCORE_ARGS' CHECK_ARGS='$CHECK_ARGS'; HF_HOME=$HF_HOME"
say "disk free: ${FREE_GB} GB"
[ "$FREE_GB" -ge 30 ] || say "WARNING: under 30 GB free (a large model needs ~16 GB while training + 2.3 GB per model download)"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader

START_F="logs/account_start_${GROUP}.txt"
if [ "$CHECK_ONLY" = 0 ] && [ ! -s "$START_F" ]; then date +%s > "$START_F"; fi
START=$(cat "$START_F" 2>/dev/null || date +%s)
[ "$CHECK_ONLY" = 1 ] && START=$(date +%s)
DEADLINE=$("$PY" -c "import sys; h = float(sys.argv[1]); print(0 if h <= 0 else int(float(sys.argv[2]) + h * 3600 - float(sys.argv[3]) * 60))" "$HOURS_LEFT" "$START" "$RESERVE_MIN")
if [ "$DEADLINE" -gt 0 ]; then
  say "time guard: HOURS_LEFT=$HOURS_LEFT from $(date -d "@$START" '+%H:%M' 2>/dev/null || echo "$START"), minus ${RESERVE_MIN} min for downloads -> all work ends by $(date -d "@$DEADLINE" '+%H:%M' 2>/dev/null || echo "$DEADLINE") (delete $START_F to restart the clock)"
else
  say "time guard: off (HOURS_LEFT=0)"
fi

# ---- the models, in order
IFS=',' read -r -a KEYS <<< "$MODELS"
NK=${#KEYS[@]}
PROBLEMS=()
for ((i = 0; i < NK; i++)); do
  key="${KEYS[$i]// /}"
  [ -n "$key" ] || continue
  name="$(model_name "$key")"
  tag="$(model_tag "$key")"
  left=$((NK - i))
  C=(--model "$name" --tag "$tag" --device "$DEVICE")
  L="logs/${tag}_${GROUP}"
  say "================ model $((i + 1))/$NK: $tag = $name, group $GROUP ================"

  stage "$tag" check
  # shellcheck disable=SC2086
  "$PY" ce_train.py check "${C[@]}" $TP --reuse $CHECK_ARGS 2>&1 | tee -a "${L}_check.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    say "ERROR: $tag check failed (see ${L}_check.log): model skipped"; PROBLEMS+=("$tag:check-failed"); continue
  fi

  stage "$tag" plan
  PLAN_OUT="$("$PY" ce_train.py plan "${C[@]}" --group "$GROUP" --deadline "$DEADLINE" --models-left "$left" 2>&1)"
  echo "$PLAN_OUT" | grep -v '^PLAN '
  read -r _ ACTION TD MS <<< "$(echo "$PLAN_OUT" | grep '^PLAN ' | tail -n 1)"
  ACTION="${ACTION:-run}"
  TD="${TD:-0}"
  MSARG=""
  [ "${MS:-0}" -gt 0 ] && MSARG="--max-steps $MS"
  if [ "$CHECK_ONLY" = 1 ]; then
    # surface the time-guard decision so the check cell does not say "all checks OK" when a model would be cut
    [ "$ACTION" = skip ] && PROBLEMS+=("$tag:WOULD-BE-SKIPPED(time-guard;measured-speed-too-low-or-HOURS_LEFT-too-small)")
    [ "${MS:-0}" -gt 0 ] && [ "$ACTION" != skip ] && PROBLEMS+=("$tag:WOULD-BE-SHORTENED-to-${MS}-steps(time-guard)")
    continue
  fi
  if [ "$ACTION" = skip ]; then PROBLEMS+=("$tag:skipped-no-time-left"); continue; fi

  stage "$tag" train
  EXTRA="$(per_model_args "$key")"
  # shellcheck disable=SC2086
  "$PY" ce_train.py train "${C[@]}" --group "$GROUP" $TP --deadline "$TD" $MSARG $TRAIN_ARGS $EXTRA 2>&1 | tee -a "${L}_train.log"
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    say "ERROR: $tag train exited with code $rc (see ${L}_train.log); rerun the same command to resume"
    PROBLEMS+=("$tag:train-failed"); continue
  fi

  stage "$tag" score
  # shellcheck disable=SC2086
  "$PY" ce_train.py score "${C[@]}" --group "$GROUP" --splits all $SP $SCORE_ARGS 2>&1 | tee -a "${L}_score.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || { say "ERROR: $tag score exited with code $rc (see ${L}_score.log)"; PROBLEMS+=("$tag:score-failed"); }

  stage "$tag" pack
  "$PY" ce_train.py pack "${C[@]}" --group "$GROUP" 2>&1 | tee -a "${L}_pack.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || PROBLEMS+=("$tag:zip-incomplete")
  stage "$tag" done
done

stage all end
if [ "$CHECK_ONLY" = 1 ]; then
  say "CHECK-ONLY finished: ${PROBLEMS[*]:-all checks OK}"
  [ ${#PROBLEMS[@]} -eq 0 ]; exit $?
fi
say "problems: ${PROBLEMS[*]:-none}"
"$PY" - "$GROUP" <<'EOF'
import glob, json, os, sys, zipfile
g = sys.argv[1]
good, bad = [], []
for z in sorted(glob.glob(f"results_*_{g}.zip")):
    try:
        with zipfile.ZipFile(z) as f:
            info = json.loads(f.read(next(n for n in f.namelist() if n.endswith(f"/results_{g}.json"))))
        (good if info.get("complete") else bad).append(os.path.abspath(z))
    except Exception:  # noqa: BLE001
        bad.append(os.path.abspath(z))
if bad:
    print("INCOMPLETE (rerun to finish, or bring back for the logs): " + " ".join(bad))
print("BRING BACK: " + (" ".join(good) if good else "nothing complete yet") + "  -> local data_cache/cexl/incoming/")
EOF
[ ${#PROBLEMS[@]} -eq 0 ]
