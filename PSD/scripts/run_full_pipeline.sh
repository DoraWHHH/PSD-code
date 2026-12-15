#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task=${1:?task}
draft=${2:?draft}
target=${3:?target}
router=${4:?router}
base=$(basename "$draft")
adapter="./ckpt/$task/k0-$task-$base-task_LoRA_ckpt"
python scripts/train_task_lora.py --task_name "$task" --model_name "$draft" --skip_eval
python scripts/train_oppu_lora.py --task_lora "$adapter" --task_name "$task" --model_name "$draft" --skip_eval
python scripts/run_inference.py --task_name "$task" --model_name "$draft" --use_speculative --task_lora "$adapter" \
  --device "${DEVICE:-cuda}" --target_model_path "$target" --mlp_classifier_path "$router" --measure_latency
