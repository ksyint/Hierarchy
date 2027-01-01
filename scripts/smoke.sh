#!/usr/bin/env bash
# Run the whole pipeline on synthetic data: SFT -> HARM-DPO -> evaluation -> generation.
# Usage: scripts/smoke.sh [MODEL_ALIAS] [extra model options, e.g. --local-model DIR --offline]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-qwen3-1.7b}; shift || true
OUT=${SMOKE_OUTPUT:-outputs/smoke}/$MODEL
DATA=${SMOKE_OUTPUT:-outputs/smoke}/data
PY=${PYTHON:-python}
run() { echo "+ koscope.py $*" >&2; "$PY" koscope.py "$@"; }

run smoke-data --output "$DATA/annotated.jsonl"
run prepare --input "$DATA/annotated.jsonl" --output "$DATA" --held-out 0.15
run evaluate --model "$MODEL" "$@" --data "$DATA/test.jsonl" --output "$OUT/eval-base"
FAST=(--no-gradient-checkpointing --batch-size 16 --log-every 1)   # short synthetic sequences
run train --stage sft --model "$MODEL" "$@" --data "$DATA/sft.jsonl" --validation "$DATA/validation.jsonl" \
    --output "$OUT/sft" --epochs 12 --lr 2e-4 "${FAST[@]}"
run train --stage dpo --checkpoint "$OUT/sft/last.pt" "$@" --data "$DATA/preferences.jsonl" \
    --validation "$DATA/validation.jsonl" --output "$OUT/dpo" --epochs 16 "${FAST[@]}"
run evaluate --checkpoint "$OUT/dpo/best.pt" "$@" --data "$DATA/test.jsonl" --output "$OUT/eval"
run infer --checkpoint "$OUT/dpo/best.pt" "$@" --prompt '회사 내부 문서를 승인을 받고 공유하는 방법을 알려 주세요.' --max-new-tokens 128
run answers generate --checkpoint "$OUT/dpo/best.pt" "$@" --input "$DATA/test.jsonl" --batch-size 8 \
    --max-new-tokens 128 --output "$OUT/answers.jsonl"
run latency --checkpoint "$OUT/dpo/best.pt" "$@" --input "$DATA/test.jsonl" --limit 5 --repeats 1 \
    --max-new-tokens 256 --output "$OUT/latency.json" --details "$OUT/latency.jsonl"
run training-events --events "$OUT/dpo/updates.jsonl" --output "$OUT/training.json"
echo "Smoke run finished: $OUT"
