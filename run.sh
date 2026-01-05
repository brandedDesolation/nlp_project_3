#!/usr/bin/env bash
set -euo pipefail

# Project 3 runner script (relative paths)
# Usage example:
#   bash run.sh
# Note: Uses python3 since python command is not available on this system

# Step 1: Train the model
python3 train.py \
  --model_save_path "models/ner_model" \
  --dataset_path "data/train_merged.json" \
  --num_train_epoch "3"

# Step 2: Run pipeline with evaluation on actual test data (15% Dataset1)
python3 pipeline.py \
  --model_load_path "models/ner_model" \
  --input_file "data/test_15pct_dataset1.txt" \
  --output_file "outputs/predictions.json" \
  --gold_labels_file "data/test_15pct_dataset1_labeled.json"
