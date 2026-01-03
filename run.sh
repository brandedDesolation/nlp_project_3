#!/usr/bin/env bash
set -euo pipefail

# Project 3 runner script (relative paths)
# Usage example:
#   bash run.sh
# Note: Uses python3 since python command is not available on this system

python3 train.py \
  --model_save_path "models/ner_model" \
  --dataset_path "data/train_merged.json" \
  --num_train_epoch "3"

python3 pipeline.py \
  --model_load_path "models/ner_model" \
  --input_file "data/test_15pct_dataset1.txt" \
  --output_file "outputs/predictions.json"
