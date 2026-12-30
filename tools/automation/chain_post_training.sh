#!/usr/bin/env bash
# Chain Steps 3-5: base eval → SFT → GSM8K/benchmarks
# Usage: bash tools/automation/chain_post_training.sh
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.bash"

cd "$REPO_DIR"
mkdir -p "$NOTES_DIR"
PYTHON="$REPO_DIR/.venv/bin/python"
CKPT_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/base_checkpoints/d18"

echo "=== Chain script started at $(date) ==="

# Verify checkpoint exists
if [ ! -f "$CKPT_DIR/model_020000.pt" ]; then
    echo "ERROR: model_020000.pt not found in $CKPT_DIR"
    ls -la "$CKPT_DIR"/
    exit 1
fi
echo "Checkpoint model_020000.pt confirmed."

# ─────────────────────────────────────────────
# Step 3: Base eval at step 20000
# ─────────────────────────────────────────────
echo ""
echo "=== Step 3: Base eval (started $(date)) ==="
TS=$(date +%F_%H%M)
WANDB_MODE=disabled "$PYTHON" -m scripts.base_eval \
    --model-tag d18 --step 20000 \
    --eval bpb,sample \
    --split-tokens 524288 \
    --device-type cuda \
    --device-batch-size 8 \
    2>&1 | tee "$NOTES_DIR/base-d18-eval_20k_${TS}.txt"
echo "=== Step 3: Base eval done ($(date)) ==="

# ─────────────────────────────────────────────
# Step 4: SFT from step 20000 base
# ─────────────────────────────────────────────
echo ""
echo "=== Step 4: SFT (started $(date)) ==="
TS=$(date +%F_%H%M)
PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1 WANDB_MODE=disabled "$PYTHON" -u -m scripts.chat_sft \
    --model-tag d18 --model-step 20000 \
    --output-tag d18_20k \
    --adamw-only --weight-decay 0.1 \
    --total-batch-size 8192 --device-batch-size 4 --max-seq-len 2048 \
    --num-iterations 500 \
    --eval-every 50 --eval-tokens 524288 \
    --max-grad-norm 1.0 --keep-best-k 1 --no-save-optimizer \
    --run sft_d18_20k \
    2>&1 | tee "$NOTES_DIR/sft-d18_20k_${TS}.txt"
echo "=== Step 4: SFT done ($(date)) ==="

# ─────────────────────────────────────────────
# Step 5: GSM8K + benchmark evals
# ─────────────────────────────────────────────
echo ""
echo "=== Step 5: Evals (started $(date)) ==="

# Determine SFT best step from checkpoint dir
SFT_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}/chatsft_checkpoints/d18_20k"
BEST_STEP_NUM=-1
for checkpoint in "$SFT_DIR"/model_*.pt; do
    [[ -f "$checkpoint" && "${checkpoint##*/}" =~ ^model_([0-9]+)[.]pt$ ]] || continue
    step=$((10#${BASH_REMATCH[1]}))
    if (( step > BEST_STEP_NUM )); then
        BEST_STEP_NUM=$step
    fi
done
if (( BEST_STEP_NUM < 0 )); then
    echo "No SFT checkpoint found in $SFT_DIR" >&2
    exit 1
fi
echo "Using SFT step: $BEST_STEP_NUM"

# GSM8K pass@1
TS=$(date +%F_%H%M)
echo "--- GSM8K pass@1 ---"
WANDB_MODE=disabled "$PYTHON" -m scripts.chat_eval \
    -i sft -g d18_20k -s "$BEST_STEP_NUM" -a GSM8K \
    -t 0 -n 1 -m 1024 -k 50 \
    -x 300 --device-type cuda \
    2>&1 | tee "$NOTES_DIR/sft-d18_20k-gsm8k-pass1_${TS}.txt"

# GSM8K pass@8
TS=$(date +%F_%H%M)
echo "--- GSM8K pass@8 ---"
WANDB_MODE=disabled "$PYTHON" -m scripts.chat_eval \
    -i sft -g d18_20k -s "$BEST_STEP_NUM" -a GSM8K \
    -t 0.7 -n 8 -m 1024 -k 50 \
    -x 300 --device-type cuda \
    2>&1 | tee "$NOTES_DIR/sft-d18_20k-gsm8k-pass8_${TS}.txt"

# MMLU + SpellingBee
TS=$(date +%F_%H%M)
echo "--- MMLU + SpellingBee ---"
WANDB_MODE=disabled "$PYTHON" -m scripts.chat_eval \
    -i sft -g d18_20k -s "$BEST_STEP_NUM" -a "MMLU|SpellingBee" \
    -x 200 --device-type cuda \
    2>&1 | tee "$NOTES_DIR/sft-d18_20k-benchmarks_${TS}.txt"

echo ""
echo "=== All steps complete at $(date) ==="
echo "Check results in $NOTES_DIR/"
