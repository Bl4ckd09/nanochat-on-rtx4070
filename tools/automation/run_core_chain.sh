#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.bash"

TAG="${1:?usage: run_core_chain.sh <model_tag> [step]}"
STEP="${2:-200000}"

cd "$REPO_DIR"
source .venv/bin/activate
mkdir -p "$NOTES_DIR"

TS=$(date +%F_%H%M)
QLOG="$NOTES_DIR/${TAG}_core_quick_${TS}.log"
FLOG="$NOTES_DIR/${TAG}_core_full_${TS}.log"

printf '[start] quick core -> %s\n' "$QLOG"
PYTHONUNBUFFERED=1 python -u -m scripts.base_eval \
  --model-tag "$TAG" --step "$STEP" \
  --eval core --max-per-task 100 --device-type cuda \
  2>&1 | tee "$QLOG"

printf '[start] full core+bpb -> %s\n' "$FLOG"
PYTHONUNBUFFERED=1 python -u -m scripts.base_eval \
  --model-tag "$TAG" --step "$STEP" \
  --eval core,bpb --device-type cuda \
  2>&1 | tee "$FLOG"

printf '[done] core eval chain complete\n'
