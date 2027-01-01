#!/usr/bin/env bash
# Check every step on a sample of your data: SFT -> HARM-DPO -> evaluation -> generation.
# Usage: scripts/smoke.sh DATA.jsonl [MODEL_ALIAS] [extra model options, e.g. --local-model DIR --offline]
# ROWS (default 300) and EPOCHS (default 2) keep the check short.
set -euo pipefail
INPUT=$(realpath "${1:?Usage: scripts/smoke.sh DATA.jsonl [MODEL_ALIAS]}"); shift
cd "$(dirname "$0")/.."
MODEL=${1:-qwen3-1.7b}; shift || true
OUT=${SMOKE_OUTPUT:-outputs/smoke}/$MODEL
DATA=$OUT/data
PY=${PYTHON:-python}
run() { echo "+ koscope.py $*" >&2; "$PY" koscope.py "$@"; }

mkdir -p "$DATA"
shuf -n "${ROWS:-300}" --random-source=<(yes) "$INPUT" > "$DATA/sample.jsonl"
run prepare --input "$DATA/sample.jsonl" --output "$DATA" --held-out 0.15
run evaluate --model "$MODEL" "$@" --data "$DATA/test.jsonl" --output "$OUT/eval-base"
run train --stage sft --model "$MODEL" "$@" --data "$DATA/sft.jsonl" --validation "$DATA/validation.jsonl" \
    --output "$OUT/sft" --epochs "${EPOCHS:-2}"
run train --stage dpo --checkpoint "$OUT/sft/last.pt" "$@" --data "$DATA/preferences.jsonl" \
    --validation "$DATA/validation.jsonl" --output "$OUT/dpo" --epochs "${EPOCHS:-2}"
run evaluate --checkpoint "$OUT/dpo/best.pt" "$@" --data "$DATA/test.jsonl" --output "$OUT/eval"
run answers generate --checkpoint "$OUT/dpo/best.pt" "$@" --input "$DATA/test.jsonl" --batch-size 8 \
    --max-new-tokens 128 --output "$OUT/answers.jsonl"
run latency --checkpoint "$OUT/dpo/best.pt" "$@" --input "$DATA/test.jsonl" --limit 5 --repeats 1 \
    --max-new-tokens 256 --output "$OUT/latency.json" --details "$OUT/latency.jsonl"
echo "Finished: $OUT"
