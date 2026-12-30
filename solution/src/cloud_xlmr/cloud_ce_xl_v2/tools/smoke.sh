#!/usr/bin/env bash
# Tiny end-to-end run of every code path of ce_train.py: check -> train A (stopped at step 20, then resumed with a
# different micro-batch split of the same effective batch) -> train B -> score A (test in 2 shards) / B (1,000 pairs
# per split) -> plan -> pack.  About 2 minutes on a GPU, 5-10 minutes on a CPU for a small model.
#   MODEL=xlmr DEVICE=cuda bash tools/smoke.sh
#   MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 DEVICE=cpu OUT=/tmp/smoke bash tools/smoke.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
MODEL="${MODEL:-xlmr}"
DEVICE="${DEVICE:-auto}"
OUT="${OUT:-runs_smoke}"
TAG="${TAG:-smoke}"
C=(--model "$MODEL" --tag "$TAG" --device "$DEVICE" --out "$OUT")
T=(--max-train 2000 --max-steps 30 --eval-every-steps 10 --ckpt-every 10 --ckpt-minutes 0 --log-every 10 --infer-batch 64)
S=(--max-per-split 1000 --chunk 400 --infer-batch 64)
"$PY" ce_train.py check "${C[@]}" --batch 8 --bench 5 --bench-pairs 256 --infer-batch 64
set +e
"$PY" ce_train.py train --group A "${C[@]}" "${T[@]}" --batch 8 --stop-after 20
rc=$?
set -e
[ "$rc" -eq 3 ] || { echo "expected exit 3 from --stop-after, got $rc"; exit 1; }
"$PY" ce_train.py train --group A "${C[@]}" "${T[@]}" --batch 4 --grad-accum 2   # resumes at step 20, same steps
"$PY" ce_train.py train --group B "${C[@]}" "${T[@]}" --batch 8
"$PY" ce_train.py score --group A "${C[@]}" --splits oof,val,synval "${S[@]}"
"$PY" ce_train.py score --group A "${C[@]}" --splits test "${S[@]}" --shard 0/2
"$PY" ce_train.py score --group A "${C[@]}" --splits test "${S[@]}" --shard 1/2
"$PY" ce_train.py score --group B "${C[@]}" --splits all "${S[@]}"
"$PY" ce_train.py plan --group A "${C[@]}" --deadline "$(($(date +%s) + 3600))"
# smoke scores are subsets (--max-per-split), so pack must report INCOMPLETE with row counts and exit 1
for g in A B; do
  set +e; out="$("$PY" ce_train.py pack --group "$g" "${C[@]}" --pack-to "$OUT/results_${TAG}_$g.zip" 2>&1)"; rc=$?; set -e
  echo "$out"
  [ "$rc" -eq 1 ] && echo "$out" | grep -q 'INCOMPLETE' || { echo "expected an INCOMPLETE pack for a subset run (rc $rc)"; exit 1; }
done
echo "SMOKE OK"
