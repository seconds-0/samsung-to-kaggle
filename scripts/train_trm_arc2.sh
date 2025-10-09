#!/usr/bin/env bash
set -euo pipefail

# Simple convenience script to build ARC-AGI-2 data and kick off a TRM training run.
# Adjust hyperparameters and device flags to your environment.

cd "$(dirname "$0")/.."  # repo root

# 1) Build data (ARC-AGI-2: training2 + evaluation2 + concept; evaluation2 used as test)
cd trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir ../data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
cd ..

# 2) Start training (single GPU example; tune to your setup)
python trm_repo/pretrain.py \
  arch=trm \
  data_paths="[data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
  +run_name=pretrain_att_arc2concept \
  ema=True

# 3) For multi-GPU, use torchrun; e.g. 4 GPUs:
# torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 trm_repo/pretrain.py \
#   arch=trm data_paths="[data/arc2concept-aug-1000]" arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
#   +run_name=pretrain_att_arc2concept ema=True
