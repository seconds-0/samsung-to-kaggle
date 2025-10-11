# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements a complete pipeline for submitting Tiny Recursive Models (TRM) to the ARC Prize 2025 Kaggle competition. TRM is a 7M parameter recursive reasoning model that achieves ~45% on ARC-AGI-1 and ~8% on ARC-AGI-2.

The pipeline covers:
1. Training TRM models on ARC datasets (offline, multi-GPU)
2. Packaging trained weights and inference code as Kaggle datasets
3. Deploying as a Kaggle Notebook/Script submission (no internet, ≤12h runtime, L4x4 GPU)

## Current Status (2025-10-09)

Multi-node training YAMLs are implemented and pinned to a specific upstream commit for reproducibility. Runtime hotpatching was removed; vendor code is fixed in-repo.

### What's Complete

✅ **16-GPU Multi-Node Architecture** - Implemented Service + Master/Worker Job approach for 2×8 H200 GPU training
- `jobs/test-nccl-16gpu.yaml` - 16-GPU NCCL test (master + worker jobs)
- `jobs/trm-smoke-test-coreweave.yaml` - 1-hour smoke test (16 GPUs)
- `jobs/trm-production-16gpu.yaml` - 3-day production training (16 GPUs)

✅ **CoreWeave Cluster Active**
- 2 nodes online: gd90782, gd956ec (8×H200 GPUs each)
- kubectl access working with cluster-admin permissions
- 8-GPU single-node NCCL test passed ✅

### Architecture

Each multi-node deployment uses:
1. **Kubernetes Service** for DNS-based master discovery
2. **Master Job** (node_rank=0) - Listens on port 29500, runs 8 GPUs
3. **Worker Job** (node_rank=1) - Connects to master via Service, runs 8 GPUs
4. **Init Container** on worker - Waits for master to be ready before starting
5. **torchrun** with `--nnodes=2 --nproc-per-node=8 --rdzv_endpoint=<service>:29500`

### Big Run Readiness

- Vendor code: All `nn.Buffer(...)` replaced with `register_buffer(...)` for broad PyTorch compatibility.
- Optimizer wiring: Sparse embedding optimizer receives `[local_weights, local_ids, weights]`.
- Jobs: Upstream TRM commit pinned; hotpatch removed from YAMLs.
- Default: `WANDB_DISABLED=true` unless explicitly logging.

### Documentation Maintenance

- Whenever we make meaningful progress (new checkpoint, eval milestone, throughput finding, infra change), update the results section of the implementation paper at `docs/trm-arc2-implementation.md` (WIP). Include:
  - W&B run URL(s), checkpoint SHA256, evaluator submission hash
  - Timing/throughput notes (per‑step, per‑interval), GPU utilization snapshots
  - Any deviations from planned configs (batch size, eval cadence, compile, etc.)

### Test Plan (≈5 min each)

1) Local CPU smoke
- Command:
  - `DISABLE_COMPILE=1 WANDB_DISABLED=true python3 trm_repo/pretrain.py arch=trm data_paths="[data/arc2-smoke]" epochs=1 eval_interval=1 arch.hidden_size=64 arch.num_heads=4 arch.L_layers=1 arch.H_cycles=1 arch.L_cycles=1 arch.puzzle_emb_ndim=0 arch.puzzle_emb_len=0 arch.forward_dtype=float32 +run_name=smoke`
- Expect: 1 step completes, checkpoint saved.

2) Single‑GPU cluster smoke
- Deploy a 1‑GPU Job (derive from `jobs/trm-smoke-test.yaml` with `--nproc-per-node=1`, `nvidia.com/gpu: 1`).
- Expect: dataset builds (2 files), training starts, 1–2 steps.

3) Single‑node multi‑GPU smoke (2–4 GPUs)
- Use `jobs/trm-smoke-test.yaml` (adjust GPU count) with `torchrun --nproc-per-node=<gpus>`.

4) Dual‑node 16‑GPU smoke
- Use `jobs/trm-smoke-test-coreweave.yaml` (Service + master/worker with 8 GPUs each). Verify rendezvous + training starts.

5) Optional: Puzzle‑embedding smoke
- Run with `arch.puzzle_emb_ndim>0` to validate optimizer path.

### Key Learnings

- **Single pod cannot exceed node GPU capacity** - Must use 2 jobs (8 GPUs each), not 1 job (16 GPUs)
- **Service-based discovery** - Reliable way to coordinate master/worker pods in Kubernetes
- **Init containers** - Essential for ensuring worker waits for master to be ready
- **Separate storage per pod** - Master uses PVC, worker uses emptyDir (dataset built on each node)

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
  monitor_dashboard.py       # Terminal (curses) dashboard for GPU/CPU monitoring
  monitor_web.py             # HTML web dashboard for GPU/CPU monitoring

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

Multi-GPU (4×H100/H200, recommended):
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
export TORCH_CUDA_ARCH_LIST="9.0"  # H200/H100 (8.0 for A100, 8.9 for L40S)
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

Recommended: 4×H100 (80GB) or 4×H200 (141GB), ~3 days runtime

**CoreWeave pricing** (check pricing portal for current rates):
- 8×H200 InfiniBand: ~$68.80/hr → ~$247/day → ~$740 for 3 days
- 8×H100 InfiniBand: ~$49.24/hr → ~$177/day → ~$530 for 3 days
- 8×A100: ~$21.60/hr → ~$78/day → ~$233 for 3 days

**H200 benefits:** 141GB VRAM (vs 80GB H100), same SM90 architecture, allows larger batch sizes

**Cloud provider:** CoreWeave (Kubernetes-based managed clusters)

## CoreWeave Kubernetes Workflow (H200)

CoreWeave provides GPUs via Kubernetes. For H200 clusters, use Kubernetes Jobs.

**Key differences from Prime Intellect:**
- Uses Kubernetes (kubectl) instead of REST API
- Single-node or multi-node jobs via nodeSelector
- Persistent volumes recommended for checkpoints
- Pricing: ~$68.80/hr for 8×H200 InfiniBand (check CoreWeave pricing portal)

**Discover available H200 nodes:**
```bash
kubectl get nodes --show-labels | rg -i 'h200|gpu|product'
# Look for: nvidia.com/gpu.product=NVIDIA-H200-SXM5-141GB
```

**Example Job (4×H200, single-node):**
```yaml
# cw-trm-h200-job.yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: trm-arc2-h200
spec:
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB
      containers:
      - name: trainer
        image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
        command: ["bash","-lc"]
        args:
          - |
            # Setup (see docs/full-training-guide.md Section 3b for full script)
            apt-get update && apt-get install -y git build-essential
            pip install --upgrade pip wheel setuptools
            mkdir -p /workspace && cd /workspace
            git clone <your-repo> trm
            # ... install deps, build dataset, verify ...
            # Launch training
            torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
              trm_repo/pretrain.py arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
              arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 ema=True \
              +checkpoint_path=/workspace/checkpoints/trm_h200_run1
        resources:
          limits:
            nvidia.com/gpu: 4
            cpu: "16"
            memory: 128Gi
```

**Apply and monitor:**
```bash
kubectl apply -f cw-trm-h200-job.yaml
kubectl logs -f job/trm-arc2-h200
```

**H200-specific notes:**
- Use `TORCH_CUDA_ARCH_LIST=9.0` (same as H100, SM90)
- Increase `global_batch_size` by ~25-50% to leverage 141GB VRAM
- Single-node 4×GPU is sufficient for TRM; multi-node requires additional NCCL config

See `docs/full-training-guide.md` Section 3b for complete setup script and Section 5c for smoke test workflow.

## Best Practices (Learned from Production Runs)

### Pre-Launch Checklist

Before starting any training run:
1. ✅ Verify dependencies installed with correct versions (setuptools < 70.0.0)
2. ✅ Fix PATH to include `~/.local/bin` for wandb/pip binaries
3. ✅ Create and fix permissions on `/workspace` directories
4. ✅ Test dataset builder completes successfully (10-15 min)
5. ✅ Verify W&B login works and can write logs
6. ✅ Set up auto-kill timer for cost control
7. ✅ Confirm training command runs (even briefly) before long runs

### Common Pitfalls and Fixes

**1. setuptools Compatibility**
- **Problem**: `antlr4-python3-runtime` fails with setuptools 80.x
- **Fix**: Always install `pip install 'setuptools<70.0.0'` BEFORE hydra/omegaconf
- **When**: During initial environment setup

**2. PATH Configuration**
- **Problem**: `wandb: command not found` after pip install
- **Root cause**: User-level pip installs to `~/.local/bin` (not in default PATH)
- **Fix**: Add `export PATH="$HOME/.local/bin:$PATH"` to all scripts and sessions
- **When**: Before any wandb commands or python scripts that use vendored binaries

**3. Workspace Permissions**
- **Problem**: `PermissionError: [Errno 13] Permission denied: '/workspace/data'`
- **Root cause**: `/workspace` doesn't exist or has wrong ownership
- **Fix**:
  ```bash
  sudo mkdir -p /workspace/data
  sudo chown -R ubuntu:ubuntu /workspace
  ```
- **When**: Before dataset building or any `/workspace` writes

**4. Dataset Building Time**
- **Expectation**: 10-15 minutes for arc2concept-aug-1000 (1280 puzzles)
- **Verification**:
  ```bash
  # Check if dataset.json exists in train/test subdirs (TRM creates 2 splits, not 3)
  find /workspace/data/arc2concept-aug-1000/ -name 'dataset.json'
  # Should return 2 files (train, test) - NO validation split by design
  ```
- **Never**: Assume dataset is ready just because directory exists - verify files inside!

**5. CoreWeave Kubernetes Job Management**
- **Resource limits**: Always specify GPU, CPU, and memory limits in job spec
- **Node selectors**: Use exact GPU labels from `kubectl get nodes --show-labels`
- **Cost control**: Use `activeDeadlineSeconds` to auto-terminate long-running jobs

**6. Cost Control (CoreWeave)**
- **Purpose**: Prevent runaway costs from long-running jobs
- **Method**: Use `activeDeadlineSeconds` in Kubernetes Job spec
- **Best practice**: Set deadline before applying job

**Implementation** (add to Job spec):
```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: trm-h200-training
spec:
  activeDeadlineSeconds: 259200  # 3 days = 259200 seconds
  ttlSecondsAfterFinished: 3600  # Auto-cleanup 1hr after completion
  backoffLimit: 0
  template:
    # ... rest of job spec
```

**Common deadlines:**
- Smoke test (30 min): `activeDeadlineSeconds: 1800`
- Smoke test (1 hour): `activeDeadlineSeconds: 3600`
- Full training (3 days): `activeDeadlineSeconds: 259200`

**Manual termination** (if needed):
```bash
kubectl delete job trm-h200-training
```

**Check job status:**
```bash
kubectl get jobs
kubectl describe job trm-h200-training
```

**7. W&B Monitoring**
- **Setup**: `wandb login $WANDB_API_KEY` (after fixing PATH)
- **Env vars**:
  ```bash
  export WANDB_PROJECT=trm-arc2-smoke-test  # Or your project name
  export WANDB_MODE=online                  # Or 'disabled' for no logging
  ```
- **Dashboard**: Look for "View run at https://wandb.ai/..." in training logs
- **Offline mode**: Set `WANDB_MODE=disabled` if no internet (e.g., Kaggle runtime)

**8. adam-atan2 Build Failures**
- **Expected**: adam-atan2 may fail to build on some systems (CUDA compilation issues)
- **Fallback**: Code automatically falls back to standard Adam optimizer
- **Performance**: Negligible difference for smoke tests; may matter for 3-day runs
- **Fix** (optional): Ensure `TORCH_CUDA_ARCH_LIST` and `FORCE_CUDA=1` are set

**9. Dataset Building (arc2concept-aug-1000)**
- **Duration**: 10-15 minutes (observed: 11-12 min on 4×H100)
- **Memory usage**: ~15GB RAM peak (single-threaded Python process)
- **CPU usage**: 100%+ on one core
- **Output**: 2 dataset.json files (train/ and test/ subdirectories) - TRM does NOT create a validation split
- **Critical**: MUST verify completion before starting training

**Verification (MANDATORY before training):**
```bash
# Must return 2 (train, test) - TRM creates only 2 splits, no validation
find /workspace/data/arc2concept-aug-1000/ -name 'dataset.json' | wc -l

# Verify each split exists and has content
ls -lh /workspace/data/arc2concept-aug-1000/train/dataset.json
ls -lh /workspace/data/arc2concept-aug-1000/test/dataset.json

# Check file sizes (should be >1MB each)
du -h /workspace/data/arc2concept-aug-1000/*/dataset.json
```

**Common failure modes:**
- **Incomplete build**: Only 1/2 dataset.json files created (silent failure)
- **Permission errors**: `/workspace/data` doesn't exist or wrong ownership
- **Out of memory**: Unlikely with 15GB usage, but possible on smaller instances
- **Silent crash**: Builder exits without error but dataset incomplete

**Recovery from failure:**
```bash
# Clean up failed build
sudo rm -rf /workspace/data/arc2concept-aug-1000

# Ensure permissions
sudo mkdir -p /workspace/data
sudo chown -R ubuntu:ubuntu /workspace

# Rebuild from scratch
cd /workspace/trm/trm_repo
python3 -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2

# Wait and verify
sleep 60
find /workspace/data/arc2concept-aug-1000/ -name 'dataset.json' | wc -l
```

**Monitoring dataset build progress:**
```bash
# Check if builder is running
ps aux | grep build_arc_dataset | grep -v grep

# Monitor memory usage
ps aux | grep build_arc_dataset | awk '{print $6/1024/1024 " GB"}'

# Watch for output files (run in loop)
watch -n 30 'find /workspace/data/arc2concept-aug-1000/ -name "dataset.json" | wc -l'
```

### Smoke Test Workflow (30-Minute Validation)

**Purpose**: Verify configuration works before committing to expensive multi-day runs

**Expected duration**: ~65 minutes (cost depends on CoreWeave instance type)

**Steps:**

1. **Provision CoreWeave Job** (~2-5 min)
   - 4×H200 or 4×H100 Kubernetes Job
   - Use smoke test YAML from `docs/full-training-guide.md` Section 5c

2. **Fix environment** (~15 min)
   - Install setuptools<70.0.0
   - Install PyTorch + dependencies
   - Fix PATH for wandb/pip binaries
   - Create /workspace directories with correct permissions
   - W&B login

3. **Build dataset** (~15 min)
   - Run dataset builder
   - **CRITICAL**: Wait for completion (don't start timer yet!)
   - See "Dataset Building" section above for details

4. **Verify dataset** (~1 min) - **MANDATORY STEP**
   ```bash
   # Must return 2 (TRM creates only train and test splits, no validation)
   find /workspace/data/arc2concept-aug-1000/ -name 'dataset.json' | wc -l

   # Both must exist
   ls -lh /workspace/data/arc2concept-aug-1000/{train,test}/dataset.json
   ```
   If verification fails, DO NOT proceed - rebuild dataset first!

5. **Training runs automatically** (~30 min)
   - Job spec includes dataset build, verify, and training
   - Monitor logs: `kubectl logs -f job/trm-h200-smoke`
   ```bash
   cd /workspace/trm/trm_repo
   export PATH="$HOME/.local/bin:$PATH"
   export WANDB_PROJECT=trm-arc2-smoke-test

   tmux new-session -d -s trm-smoke "
     export PATH=\$HOME/.local/bin:\$PATH
     export WANDB_PROJECT=trm-arc2-smoke-test
     cd /workspace/trm/trm_repo

     torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
       arch=trm \
       data_paths='[/workspace/data/arc2concept-aug-1000]' \
       arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
       global_batch_size=768 \
       +run_name=smoke_test_\$(date +%Y%m%d_%H%M) \
       ema=True \
       +checkpoint_path=/workspace/checkpoints/smoke \
       2>&1 | tee /workspace/training.log
   "
   ```

7. **Monitor W&B** (~2 min)
   - Get dashboard URL from logs: `tail -100 /workspace/training.log | grep 'wandb.ai'`
   - Verify loss is decreasing in first few steps
   - Check for OOM errors, NaN losses, or crashes

8. **Download checkpoint** (before auto-kill)
   - Verify checkpoint saved: `ls -lh /workspace/checkpoints/smoke/`
   - Download if needed for later inspection

**Cost breakdown:**
- Environment setup: ~$1.89 (15 min)
- Dataset building: ~$1.89 (15 min)
- Training: ~$3.78 (30 min)
- Buffer/verification: ~$0.64 (5 min)
- **Total**: ~$8.20 (65 min)

### Multi-Day Run Workflow

Only proceed after successful smoke test!

1. **Use same environment setup** (don't change deps between smoke and production)
2. **Increase checkpoint frequency**: `eval_interval=1000` or lower
3. **Enable W&B**: Keep `WANDB_MODE=online` for monitoring
4. **Set conservative auto-kill**: Add 10-20% buffer to expected runtime
5. **Monitor first 1-2 hours**: Check for OOM, loss divergence, checkpoint writes
6. **Periodic checks**: Every 12-24 hours, verify W&B logs and disk space

## Important Notes

1. **Do not mix ARC-AGI-1 and ARC-AGI-2**: ARC-AGI-2 training data contains some ARC-AGI-1 eval tasks
2. **Weights config must match training**: `kaggle_trm_weights/weights/config.json` must have exact hyperparams used during training (H_cycles, L_cycles, hidden_size, vocab_size, seq_len, etc.)
3. **Kaggle submission is UI-only**: After kernel run completes, submit from the Output tab (click "Submit to Competition")
4. **Checkpoint format**: Use `.pt` or `.safetensors`; loaded via `torch.load()`
5. **Disable W&B for Kaggle**: Set `WANDB_MODE=disabled` and `WANDB_DISABLED=true` (no internet at runtime)
6. **Torch compile instability**: Start with `DISABLE_COMPILE=1`; enable later if stable

## CLI Tools (CoreWeave Management)

Required tools for managing Kubernetes training jobs on CoreWeave:

- **kubectl** (v1.32.2): Kubernetes CLI - ✅ Installed
- **k9s** (v0.50.15): Terminal UI for Kubernetes - ✅ Installed

**Complete CLI guide:** `docs/coreweave-cli-guide.md`

### Quick Start (Once You Have CoreWeave Access)

1. **Set up kubeconfig:**
   ```bash
   export KUBECONFIG=~/.kube/coreweave-config
   # Save provided kubeconfig to this path
   ```

2. **Verify access:**
   ```bash
   kubectl cluster-info
   kubectl get nodes
   ```

3. **Launch k9s for monitoring:**
   ```bash
   k9s
   # Press :jobs to view training jobs
   # Press l on a job to stream logs
   ```

4. **Apply training job:**
   ```bash
   kubectl apply -f jobs/trm-h200-smoke.yaml
   kubectl logs -f job/trm-arc2-h200-smoke
   ```

See `docs/coreweave-cli-guide.md` for complete workflows, troubleshooting, and reference.

## Monitoring Tools

Non-invasive monitoring tools for tracking GPU/CPU utilization during training runs.

### Terminal Dashboard (Curses UI)

Real-time color-coded dashboard in your terminal:

```bash
python3 scripts/monitor_dashboard.py
```

**Features:**
- Live GPU metrics for all 16 GPUs (master + worker pods)
- Color-coded utilization bars (green <70%, yellow 70-90%, red >90%)
- Memory usage, temperature, power draw per GPU
- Training progress with ETA
- Cluster summary statistics
- Auto-refresh every 5 seconds
- Keyboard controls: `q` to quit, `r` to force refresh

### HTML Web Dashboard

Browser-based dashboard with auto-refresh:

**Quick start (HTTP server mode):**
```bash
python3 scripts/monitor_web.py --serve --port 8000
# Opens http://localhost:8000/trm_dashboard.html
# Auto-updates backend + auto-refreshes in browser every 30s
```

**Other modes:**

```bash
# Single generation (manual browser refresh)
python3 scripts/monitor_web.py --output dashboard.html

# Continuous update (regenerates HTML every 30s)
python3 scripts/monitor_web.py --output dashboard.html --watch --interval 30
```

**Features:**
- Gradient UI with glassmorphism design
- Summary cards: total GPUs, avg utilization, memory, temp, power
- Training progress bar with W&B link
- Full GPU tables for both master and worker pods
- Mini utilization bars with color coding
- Configurable auto-refresh interval

**Pod configuration:**
- Update `MASTER_POD` and `WORKER_POD` variables in scripts if pod names change
- Both tools use read-only `kubectl exec` commands (zero training impact)

## Checkpoint Backup & Management

Training checkpoints are saved on the CoreWeave PVC (`trm-shared-pvc`) but should be backed up locally and to cloud storage for safety.

### Current Checkpoint Status

- **Location**: CoreWeave PVC (`trm-shared-pvc`, 500GB, RWX)
- **Frequency**: Every `eval_interval` (~18k steps, ~2.5 hours)
- **Size per checkpoint**: 2.3GB model + 500KB evaluator output
- **Expected total**: ~47GB for full run (20 checkpoints)

### Download Checkpoints Locally

Use the provided script to download checkpoints from cluster:

```bash
# Download latest checkpoint only (~2.3GB)
./scripts/download_checkpoints.sh latest

# Download key milestones (~10-15GB total)
./scripts/download_checkpoints.sh milestone

# Download specific checkpoint
./scripts/download_checkpoints.sh step_90595

# List available checkpoints on cluster
./scripts/download_checkpoints.sh list

# Download all checkpoints (⚠️ ~47GB)
./scripts/download_checkpoints.sh all
```

Checkpoints are saved to `checkpoints/production/` in this repository.

### Cloud Storage Backup (Recommended)

**TL;DR**: Use **Backblaze B2 Overdrive** for automatic offsite backup:
- **Cost**: $0.75/month for 50GB ($1.50/month for 100GB final)
- **Egress**: Unlimited (no download fees)
- **Setup time**: 15 minutes

**Complete guide**: `docs/checkpoint-backup-guide.md`

**Quick Setup** (Backblaze B2 + rclone):

```bash
# 1. Create Backblaze B2 account (https://www.backblaze.com/b2/sign-up.html)
# 2. Create bucket: trm-arc2-checkpoints
# 3. Get App Key (keyID + applicationKey)

# 4. Configure rclone
rclone config
# name: b2
# Storage: backblaze
# account: <keyID>
# key: <applicationKey>

# 5. Test backup
rclone sync checkpoints/production b2:trm-arc2-checkpoints/production --progress

# 6. Automate (optional - add to crontab)
crontab -e
# Add: 0 */6 * * * /usr/local/bin/rclone sync /Users/alexanderhuth/samsung-to-kaggle/checkpoints/production b2:trm-arc2-checkpoints/production
```

**Alternative options**: CoreWeave Object Storage (native, fastest), AWS S3, Google Cloud Storage

See `docs/checkpoint-backup-guide.md` for detailed comparison and Kubernetes CronJob setup.

### ⚠️ Critical: Before Cluster Teardown

**MUST download before deleting PVC or cluster**:
1. Final checkpoint (step_361049 or highest)
2. Best checkpoint (highest pass@K from evaluator outputs)
3. All `evaluator_ARC_step_*/submission.json` files

Otherwise, all training results will be lost!

## References

### Primary Documentation

- **Full Training Guide** (`docs/full-training-guide.md`): **⭐ PRIMARY DOCUMENT** for CoreWeave smoke tests and full training runs
  - Hardware selection, environment setup, costs
  - Docker workflow (pre-built images) vs inline scripts
  - Complete smoke test procedures with verifications
  - Dataset building and verification (2 files: train, test)
  - Troubleshooting, cost control, post-mortem lessons
  - All-in-one guide for training TRM on CoreWeave H200/H100

### Supporting Documentation

- **PRD** (`docs/prd.md`): Complete execution plan with API commands, constraints, templates
- **Docker Workflow Guide** (`docs/docker-workflow-guide.md`): Detailed Docker validation workflow
- **CLI Guide** (`docs/coreweave-cli-guide.md`): kubectl/k9s commands, job management, monitoring

### External Resources

- **TRM paper**: https://arxiv.org/abs/2510.04871 (Less is More: Recursive Reasoning with Tiny Networks)
- **TRM repo**: https://github.com/SamsungSAILMontreal/TinyRecursiveModels
- **ARC Prize 2025**: https://www.kaggle.com/competitions/arc-prize-2025
