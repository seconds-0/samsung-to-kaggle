#!/usr/bin/env bash
#
# TRM 30-Minute Smoke Test Runner
# Run this inside the provisioned instance after bootstrap completes
#
set -euo pipefail

# Configuration
WORKSPACE="/workspace/trm/trm_repo"
# Prefer tiny smoke dataset if present; fallback to full
DATA_PATH="${DATA_PATH:-}"
if [ -z "$DATA_PATH" ]; then
  if [ -d "/workspace/data/arc2concept-aug-100" ]; then
    DATA_PATH="/workspace/data/arc2concept-aug-100"
  else
    DATA_PATH="/workspace/data/arc2concept-aug-1000"
  fi
fi
CHECKPOINT_PATH="/workspace/checkpoints/smoke_test"
RUN_NAME="smoke_test_h100_30min_$(date +%Y%m%d_%H%M%S)"
WANDB_PROJECT="trm-arc2-smoke-test"
WANDB_ENTITY="${WANDB_ENTITY:-}"  # Set if you have a team
DURATION_MINUTES=30

echo "=================================================="
echo "TRM 30-Minute Smoke Test"
echo "=================================================="
echo "Start time: $(date)"
echo "Run name: $RUN_NAME"
echo "W&B Project: $WANDB_PROJECT"
echo "Checkpoint path: $CHECKPOINT_PATH"
echo "Duration: $DURATION_MINUTES minutes"
echo "=================================================="
echo ""

# Verify GPUs
echo "🔍 GPU Check:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Verify data exists
if [ ! -d "$DATA_PATH" ]; then
    echo "❌ ERROR: Dataset not found at $DATA_PATH"
    echo "Run bootstrap script first!"
    exit 1
fi

# Create checkpoint directory
mkdir -p "$CHECKPOINT_PATH"

# Change to workspace
cd "$WORKSPACE"

# Set up environment
export WANDB_PROJECT="$WANDB_PROJECT"
export WANDB_NAME="$RUN_NAME"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export NCCL_ASYNC_ERROR_HANDLING=1
if [ -n "$WANDB_ENTITY" ]; then
    export WANDB_ENTITY="$WANDB_ENTITY"
fi

# Disable torch.compile for stability (can enable later if stable)
export DISABLE_COMPILE=1

# Launch training in tmux session
echo "🚀 Launching training in tmux session 'trm-smoke'"
echo "   To attach: tmux attach -t trm-smoke"
echo "   To detach: Ctrl+B then D"
echo ""

# Create start time marker
START_TIME=$(date +%s)
echo $START_TIME > /workspace/smoke_test_start_time.txt

# Create tmux session and run training
tmux new-session -d -s trm-smoke "
    cd $WORKSPACE
    echo '=== Training Started at \$(date) ==='
    echo '=== W&B Dashboard: https://wandb.ai ==='
    echo ''

    # Run training
    DISABLE_COMPILE=1 \
    WANDB_PROJECT=$WANDB_PROJECT \
    WANDB_NAME=$RUN_NAME \
    torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
      arch=trm \
      data_paths=\"[$DATA_PATH]\" \
      arch.L_layers=2 \
      arch.H_cycles=3 \
      arch.L_cycles=6 \
      global_batch_size=768 \
      +run_name=$RUN_NAME \
      ema=True \
      +checkpoint_path=$CHECKPOINT_PATH \
      2>&1 | tee /workspace/training.log

    echo ''
    echo '=== Training Completed/Stopped at \$(date) ==='

    # Keep session alive
    bash
"

echo "✅ Training started in background tmux session"
echo ""
echo "📊 Monitoring:"
echo "   • W&B Dashboard: https://wandb.ai"
echo "   • tmux attach: tmux attach -t trm-smoke"
echo "   • Training log: tail -f /workspace/training.log"
echo "   • GPU usage: watch -n 1 nvidia-smi"
echo ""
echo "⏰ Auto-stop timer:"
echo "   Run in another terminal to stop after $DURATION_MINUTES minutes:"
echo "   sleep $((DURATION_MINUTES * 60)) && tmux send-keys -t trm-smoke C-c"
echo ""
echo "🛑 To manually stop training:"
echo "   tmux attach -t trm-smoke  # then Ctrl+C"
echo ""
echo "💾 After stopping, checkpoint will be at:"
echo "   $CHECKPOINT_PATH"
echo ""
