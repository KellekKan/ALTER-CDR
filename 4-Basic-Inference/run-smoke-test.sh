#!/usr/bin/env bash

set -Eeuo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$BASE/.." && pwd)"

CORE="$ROOT/3-Shared-Core"

case "${1:-}" in

    VH-VL)
        CASE="$BASE/1-VH-VL-example"
        WEIGHTS="$ROOT/1-VH-VL/3-model-weight"
        MODEL="epoch31_step62341"
        EXPECTED_CHAINS=2
        ;;

    VHH)
        CASE="$BASE/2-VHH-example"
        WEIGHTS="$ROOT/2-VHH/3-model-weight"
        MODEL="epoch_best"
        EXPECTED_CHAINS=1
        ;;

    *)
        echo "Usage: $0 VH-VL or VHH"
        exit 1
        ;;
esac

INPUT="$CASE/1-input"

for f in \
    "$CORE/protein_mpnn_run.py" \
    "$CORE/protein_mpnn_utils.py" \
    "$WEIGHTS/$MODEL.pt" \
    "$INPUT/1-parsed-pdbs.jsonl" \
    "$INPUT/2-chain-id.jsonl" \
    "$INPUT/3-fixed-positions.jsonl"
do
    test -r "$f"
done

# Create an independent output directory for each run.
mkdir -p "$CASE/2-output"

N=1

while ! mkdir "$CASE/2-output/$N-run" 2>/dev/null
do
    if [[ ! -e "$CASE/2-output/$N-run" ]]; then
        echo "[FAIL] Cannot create output directory"
        exit 1
    fi
    N=$((N + 1))
done

OUT="$CASE/2-output/$N-run"

touch "$OUT/INCOMPLETE"

export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH

cd "$OUT"

echo "===== MODEL PROVENANCE ====="

{
    echo "Format: $1"
    echo "Model: $MODEL"
    echo "Python: $(command -v python)"
    date
    sha256sum \
        "$CORE/protein_mpnn_run.py" \
        "$CORE/protein_mpnn_utils.py" \
        "$WEIGHTS/$MODEL.pt" \
        "$INPUT/"*.jsonl
} | tee provenance.txt

echo "===== RUN PROTEINMPNN ====="

python "$CORE/protein_mpnn_run.py" \
    --jsonl_path "$INPUT/1-parsed-pdbs.jsonl" \
    --chain_id_jsonl "$INPUT/2-chain-id.jsonl" \
    --fixed_positions_jsonl "$INPUT/3-fixed-positions.jsonl" \
    --path_to_model_weights "$WEIGHTS/" \
    --model_name "$MODEL" \
    --out_folder "$OUT/1-proteinmpnn-output" \
    --num_seq_per_target 10 \
    --sampling_temp "0.3" \
    --batch_size 2 \
    --seed 37 \
    --backbone_noise 0.0 \
    --save_probs 1 \
    2>&1 | tee inference.log

echo "===== QUALITY CONTROL ====="

python "$BASE/check-inference.py" \
    "$INPUT" \
    "$OUT/1-proteinmpnn-output" \
    10 \
    "$EXPECTED_CHAINS" \
    2>&1 | tee qc.txt

rm "$OUT/INCOMPLETE"

echo "[PASS] $1 BASIC INFERENCE"
echo "Output: $OUT"

