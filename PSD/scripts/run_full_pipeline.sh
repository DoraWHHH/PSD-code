#!/usr/bin/env bash
# Convenience wrapper that runs the full PSD pipeline end-to-end for one
# LaMP task.  Run it from the repository root after you have:
#
#   * downloaded the OPPU LaMP data into ./data
#   * placed prompt/prompt.json
#   * trained (or copied) the MLP classifier checkpoint
#
# Usage:
#   bash scripts/run_full_pipeline.sh <task_name> <draft_model> <target_model> <mlp_ckpt> [k]

set -euo pipefail

TASK="${1:?usage: run_full_pipeline.sh <task_name> <draft_model> <target_model> <mlp_ckpt> [k]}"
DRAFT_MODEL="${2:?missing draft model path}"
TARGET_MODEL="${3:?missing target model path}"
MLP_CKPT="${4:?missing MLP classifier path}"
K="${5:-0}"

TASK_LORA="./ckpt/${TASK}/k${K}-${TASK}-Qwen3-4B-Instruct-2507-task_LoRA_ckpt"

echo "======================================================================"
echo "  Stage 1/3 -- Train task-level LoRA on user_others"
echo "======================================================================"
python scripts/train_task_lora.py \
    --task_name "${TASK}" \
    --model_name "${DRAFT_MODEL}" \
    --k "${K}" \
    --batch_size 16 \
    --max_epoch 3 \
    --skip_eval

echo "======================================================================"
echo "  Stage 2/3 -- Train one OPPU LoRA per test user"
echo "======================================================================"
python scripts/train_oppu_lora.py \
    --task_name "${TASK}" \
    --model_name "${DRAFT_MODEL}" \
    --k "${K}" \
    --batch_size 16 \
    --max_epoch 2 \
    --task_lora "${TASK_LORA}" \
    --skip_eval

echo "======================================================================"
echo "  Stage 3/3 -- Run PSD inference"
echo "======================================================================"
python scripts/run_inference.py \
    --task_name "${TASK}" \
    --model_name "${DRAFT_MODEL}" \
    --k "${K}" \
    --use_speculative \
    --lookahead_k 4 \
    --target_model_path "${TARGET_MODEL}" \
    --mlp_classifier_path "${MLP_CKPT}" \
    --measure_latency \
    --estimate_flops

echo "[done] Pipeline finished for task=${TASK} k=${K}"
echo "Predictions are under ./output/OPPU/"
echo

# Map friendly task name -> LaMP task id (must match utils.name2taskid).
case "${TASK}" in
    citation)         LAMP_ID="LaMP_1"  ;;
    movie_tagging)    LAMP_ID="LaMP_2M" ;;
    news_categorize)  LAMP_ID="LaMP_2N" ;;
    news_headline)    LAMP_ID="LaMP_4"  ;;
    product_rating)   LAMP_ID="LaMP_3"  ;;
    scholarly_title)  LAMP_ID="LaMP_5"  ;;
    tweet_paraphrase) LAMP_ID="LaMP_7"  ;;
    *)                LAMP_ID="<LaMP_X>" ;;
esac

echo "To compute LaMP metrics, run:"
echo "  python scripts/evaluate.py \\"
echo "    --golds_json ./data/${TASK}/gold.json \\"
echo "    --preds_json ./output/OPPU/output-Speculative-...json \\"
echo "    --task_name  ${LAMP_ID} \\"
echo "    --output_file ./output/OPPU/metrics_${TASK}.json"
