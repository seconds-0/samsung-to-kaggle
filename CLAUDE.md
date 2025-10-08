# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements a complete pipeline for submitting Tiny Recursive Models (TRM) to the ARC Prize 2025 Kaggle competition. TRM is a 7M parameter recursive reasoning model that achieves ~45% on ARC-AGI-1 and ~8% on ARC-AGI-2.

The pipeline covers:
1. Training TRM models on ARC datasets (offline, multi-GPU)
2. Packaging trained weights and inference code as Kaggle datasets
3. Deploying as a Kaggle Notebook/Script submission (no internet, ≤12h runtime, L4x4 GPU)

## Repository Structure

```
trm_repo/                    # Upstream TRM training code (Samsung SAIL Montreal)
  dataset/                   # Dataset builders (ARC, Sudoku, Maze)
  models/                    # TRM architecture and components
  pretrain.py                # Main training entrypoint (Hydra config)
  evaluators/arc.py          # ARC evaluation + submission.json generation

kaggle_trm_code/             # Kaggle inference code dataset (offline-friendly)
  infer_arc.py               # v1: Baseline solver (identity + mode fill)
  infer_trm_arc.py           # v2: TRM inference with fallback to baseline
  trm_vendor/                # Minimal vendored TRM modules for inference

kaggle_trm_weights/          # Kaggle weights dataset
  weights/model.pt           # Trained checkpoint
  weights/config.json        # Model config (must match training hyperparams)
  dataset-metadata.json      # Kaggle dataset metadata

kaggle_kernel_trm/           # Kaggle kernel (script submission)
  trm_arc2_infer.py          # Shim that loads code/weights datasets and runs inference
  kernel-metadata.json       # Kaggle kernel metadata (GPU, no internet, datasets, competition)

scripts/
  train_trm_arc2.sh          # Convenience script for building data + training
  package_kaggle_weights.sh  # Package checkpoint into Kaggle dataset folder

docs/
  prd.md                     # Complete execution plan (constraints, API flow, commands)
  full-training-guide.md     # End-to-end training guide (hardware, setup, costs)
  trm-replication.md         # (if present) Replication notes
```

## Common Commands

### Dataset Building

Build ARC-AGI-2 training data:
```bash
cd trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
```

### Training

Single GPU (local):
```bash
cd trm_repo
python pretrain.py \
  arch=trm \
  data_paths="[/workspace/data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
  +run_name=pretrain_att_arc2concept \
  ema=True
```

Multi-GPU (4×H100, recommended):
```bash
cd trm_repo
DISABLE_COMPILE=1 WANDB_MODE=disabled \
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
  arch=trm \
  data_paths="[/workspace/data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
  +run_name=pretrain_att_arc2concept \
  ema=True \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

Resume from checkpoint:
```bash
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
  arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
  load_checkpoint=/workspace/checkpoints/trm_arc2_run1/step_<N> \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1_resume
```

### Packaging for Kaggle

Package trained checkpoint:
```bash
scripts/package_kaggle_weights.sh checkpoints/step_100000 kaggle_trm_weights
```

### Kaggle Dataset Management

Create new dataset:
```bash
kaggle datasets init -p kaggle_trm_weights/
# Edit dataset-metadata.json as needed
kaggle datasets create -p kaggle_trm_weights/ --public
```

Update existing dataset:
```bash
kaggle datasets version -p kaggle_trm_weights/ -m "v2: improved checkpoint"
```

### Kaggle Kernel Management

Push kernel:
```bash
kaggle kernels init -p kaggle_kernel_trm/
# Edit kernel-metadata.json as needed
kaggle kernels push -p kaggle_kernel_trm/
```

Check kernel status:
```bash
kaggle kernels status <username>/trm-arc2-kernel-v1
```

Download kernel outputs:
```bash
kaggle kernels output <username>/trm-arc2-kernel-v1 -p out/
```

## Architecture Notes

### TRM Model Architecture

TRM uses recursive reasoning with two key cycles:
- **H-cycles** (`arch.H_cycles`): High-level recursive latent updates given question x, answer y, and latent z
- **L-cycles** (`arch.L_cycles`): Low-level answer refinement cycles
- **L-layers** (`arch.L_layers`): Transformer layers per cycle (typically 2)
- **Halt mechanism**: Adaptive Computation Time (ACT) for early stopping when confident

Key hyperparameters:
- `hidden_size=512`, `num_heads=8`, `expansion=4` (MLP expansion factor)
- `seq_len=900` (30×30 flattened grid with padding)
- `vocab_size=12` (0=PAD, 1=EOS, 2-11 map to ARC colors 0-9)
- `forward_dtype="bfloat16"` (precision; use float32 if unstable)
- `pos_encodings="rope"` (RoPE positional encodings)
- `halt_max_steps=16` (max ACT iterations)

### Training Pipeline (pretrain.py)

- Uses Hydra for configuration management
- Supports distributed training via `torchrun` (NCCL backend)
- AdamATan2 optimizer (fallback to Adam if CUDA build fails)
- EMA (exponential moving average) for model weights (`ema=True`)
- Checkpoints saved at eval intervals under `+checkpoint_path`
- Optional evaluators (e.g., `evaluators='[{name: arc@ARC}]'`) generate submission.json

### Inference Pipeline (Kaggle)

1. **Kernel shim** (`kaggle_kernel_trm/trm_arc2_infer.py`): Adds dataset paths to `sys.path` and imports inference code
2. **Inference code** (`kaggle_trm_code/infer_trm_arc.py`):
   - Locates test JSON at `/kaggle/input/arc-prize-2025/arc-agi_test-challenges.json`
   - Loads TRM from weights dataset (env: `TRM_WEIGHTS_DIR` or default `/kaggle/input/seconds0/trm-arc2-weights-v1/weights`)
   - For each test input: pads to 30×30, runs ACT loop, crops output
   - Writes `/kaggle/working/submission.json` with exactly two attempts per test case
   - Falls back to baseline (identity + mode fill) if weights not found
3. **Baseline fallback** (`kaggle_trm_code/infer_arc.py`): Identity grid + modal color fill (v1 code dataset)

### Kaggle Constraints (ARC Prize 2025)

- **No internet** at runtime (`enable_internet: false`)
- **GPU required** (`enable_gpu: true`); target is L4x4 (~96 GB VRAM)
- **Time limit**: ≤12 hours total runtime
- **Output format**: Must write `/kaggle/working/submission.json` (exact name)
  - Structure: `{task_id: [{attempt_1: grid, attempt_2: grid}, ...], ...}`
  - Exactly two attempts per test case, preserving input order
- **Competition sources**: `["arc-prize-2025"]` (no "c/" prefix in metadata)
- **Dataset sources**: Attach both code and weights datasets in `kernel-metadata.json`

## Environment Setup

### Dependencies (Training)

```bash
pip install --upgrade pip wheel setuptools
pip install einops tqdm coolname pydantic argdantic omegaconf hydra-core packaging numba triton
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # Adjust for CUDA version
export TORCH_CUDA_ARCH_LIST="9.0"  # H100 (8.0 for A100, 8.9 for L40S)
export FORCE_CUDA=1
pip install --no-cache-dir --no-build-isolation adam-atan2
```

### Kaggle API Setup

```bash
pip install kaggle
# Place kaggle.json at ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle --version
```

## Training Costs & Hardware

Recommended: 4×H100 (80GB), ~3 days runtime
- H100: $1.5-$3.5/GPU-hr → ~$400-$1000 total
- A100-80G: $1.0-$2.5/GPU-hr → ~$300-$700 total
- L40S (48GB): $0.4-$1.2/GPU-hr → ~$100-$350 total (may need tuning)

Cloud providers: Vast.ai (CLI), Prime Intellect (API)

## Important Notes

1. **Do not mix ARC-AGI-1 and ARC-AGI-2**: ARC-AGI-2 training data contains some ARC-AGI-1 eval tasks
2. **Weights config must match training**: `kaggle_trm_weights/weights/config.json` must have exact hyperparams used during training (H_cycles, L_cycles, hidden_size, vocab_size, seq_len, etc.)
3. **Kaggle submission is UI-only**: After kernel run completes, submit from the Output tab (click "Submit to Competition")
4. **Checkpoint format**: Use `.pt` or `.safetensors`; loaded via `torch.load()`
5. **Disable W&B for Kaggle**: Set `WANDB_MODE=disabled` and `WANDB_DISABLED=true` (no internet at runtime)
6. **Torch compile instability**: Start with `DISABLE_COMPILE=1`; enable later if stable

## References

- **PRD** (`docs/prd.md`): Complete execution plan with API commands, constraints, templates
- **Training guide** (`docs/full-training-guide.md`): Hardware selection, environment setup, costs, provisioning scripts
- **TRM paper**: https://arxiv.org/abs/2510.04871 (Less is More: Recursive Reasoning with Tiny Networks)
- **TRM repo**: https://github.com/SamsungSAILMontreal/TinyRecursiveModels
- **ARC Prize 2025**: https://www.kaggle.com/competitions/arc-prize-2025
