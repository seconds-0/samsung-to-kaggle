#!/usr/bin/env bash
#
# TRM Training Bootstrap Script - 30min Smoke Test
# For 4×H100 on Prime Intellect (or similar cloud provider)
#
set -euo pipefail

echo "=== TRM Training Bootstrap: Starting ==="
echo "Timestamp: $(date)"
echo "Hostname: $(hostname)"
echo "GPUs: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | wc -l) detected"

# System packages
echo "=== Installing system dependencies ==="
apt-get update -qq
apt-get install -y git tmux build-essential libssl-dev htop nvtop curl wget

# Python environment
echo "=== Setting up Python environment ==="
python3 -m pip install --upgrade pip wheel setuptools

# Clone repository
echo "=== Cloning samsung-to-kaggle repository ==="
mkdir -p /workspace && cd /workspace
if [ -d "trm" ]; then
    echo "Repository already exists, pulling latest..."
    cd trm && git pull && cd /workspace
else
    git clone https://github.com/seconds-0/samsung-to-kaggle.git trm
fi
cd /workspace/trm

# Install Python dependencies
echo "=== Installing Python dependencies ==="
pip install einops tqdm coolname pydantic argdantic omegaconf hydra-core packaging numba triton

# Install PyTorch (CUDA 12.1)
echo "=== Installing PyTorch ==="
pip install --pre --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install adam-atan2 optimizer (CUDA build for H100)
echo "=== Installing adam-atan2 optimizer ==="
export TORCH_CUDA_ARCH_LIST="9.0"  # H100 SM90
export FORCE_CUDA=1
pip install --no-cache-dir --no-build-isolation adam-atan2 || echo "WARNING: adam-atan2 install failed, will fallback to Adam"

# Install Weights & Biases (optional). Default: disabled; enable only if needed.
echo "=== Installing Weights & Biases (optional) ==="
pip install -q wandb || true
if [ -n "${WANDB_API_KEY:-}" ]; then
  echo "Using provided WANDB_API_KEY to login"
  wandb login "$WANDB_API_KEY" || true
else
  echo "WANDB_DISABLED=true (no login). Set WANDB_API_KEY to enable logging."
  export WANDB_MODE=disabled
  export WANDB_DISABLED=true
fi

# Build ARC-AGI-2 dataset
echo "=== Building ARC-AGI-2 dataset ==="
cd /workspace/trm/trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2

echo "=== Dataset build complete ==="
ls -lh /workspace/data/arc2concept-aug-1000/

# Verify GPU setup
echo "=== GPU Information ==="
nvidia-smi
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

echo "=== Bootstrap complete! Ready for training ==="
echo ""
echo "To start 30-minute smoke test, run:"
echo ""
echo "cd /workspace/trm/trm_repo"
echo "WANDB_PROJECT=trm-arc2-smoke-test WANDB_NAME=h100-smoke-30min \\"
echo "  torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \\"
echo "  arch=trm data_paths=\"[/workspace/data/arc2concept-aug-1000]\" \\"
echo "  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \\"
echo "  global_batch_size=768 \\"
echo "  +run_name=smoke_test_h100_30min \\"
echo "  ema=True \\"
echo "  +checkpoint_path=/workspace/checkpoints/smoke_test"
echo ""
echo "Monitor at: https://wandb.ai"
