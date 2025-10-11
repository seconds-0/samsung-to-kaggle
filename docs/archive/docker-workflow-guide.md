# Docker-Based Kubernetes Workflow for TRM Training

This guide provides a complete implementation plan for converting TRM training jobs from inline-script Kubernetes Jobs to Docker-based Jobs.

**Audience:** Engineers implementing the Docker workflow for CoreWeave H200 cluster
**Status:** Implementation plan (not yet implemented)
**Date:** 2025-10-08

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Benefits & Tradeoffs](#benefits--tradeoffs)
4. [Implementation Plan](#implementation-plan)
5. [Build & Push Workflow](#build--push-workflow)
6. [Job Configuration](#job-configuration)
7. [Testing Strategy](#testing-strategy)
8. [Migration Guide](#migration-guide)
9. [Troubleshooting](#troubleshooting)
10. [Comparison Table](#comparison-table)

---

## Overview

### Current Approach (Inline Scripts)

Existing Job YAMLs (`jobs/trm-h200-smoke.yaml`, `jobs/trm-h200-full.yaml`) use:
- Base image: `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel`
- Inline script in Job YAML that runs:
  - `apt-get install` (system packages)
  - `git clone` (repository)
  - `pip install` (Python dependencies)
  - Dataset building
  - Training

**Problem:** Every Job run reinstalls everything from scratch (~10-15 min setup time).

### Docker Approach (Recommended by CoreWeave)

Pre-build a custom Docker image containing:
- System packages (git, build-essential, etc.)
- Python dependencies (torch, einops, hydra, etc.)
- Repository code
- Compiled CUDA extensions (adam-atan2)

Job YAML simply:
- Pulls pre-built image
- Runs training directly
- Startup time: ~1-2 min (vs 10-15 min)

---

## Architecture

### Docker Image Layers (Optimized for Caching)

```dockerfile
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

# Layer 1: System packages (changes rarely)
RUN apt-get update && apt-get install -y git build-essential python3 ...

# Layer 2: Python tooling (changes rarely)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Layer 3: Python dependencies (changes occasionally)
COPY pyproject.toml .
RUN uv pip install --system -r pyproject.toml

# Layer 4: Application code (changes frequently)
COPY . .
RUN uv pip install --system --no-deps .

CMD ["python3", "trm_repo/pretrain.py"]
```

**Key insight:** Docker layer caching means rebuilding after code changes only re-runs Layer 4 (~30 seconds), not Layers 1-3 (~10 minutes).

---

## Benefits & Tradeoffs

### Benefits of Docker Approach

1. **Faster startup**: 1-2 min vs 10-15 min
   - Smoke test: Save ~10 min → ~$1.26 at $7.56/hr
   - Full run: Save ~10 min → ~$1.26 (negligible over 72 hours)

2. **Reproducibility**: Exact same environment every time
   - No risk of transient pip/apt failures
   - Dependency versions locked in image

3. **Iteration speed**: Code changes rebuild in ~30 sec (vs 10+ min)
   - Critical for smoke test debugging
   - Edit code → rebuild → test cycle is fast

4. **CoreWeave recommended**: Their documentation emphasizes Docker workflow

5. **Build caching**: Docker BuildKit caches layers intelligently
   - Only rebuild what changed
   - System packages never reinstall

### Tradeoffs

1. **Initial setup complexity**: Need to create Dockerfile, pyproject.toml, .dockerignore
2. **Requires Docker + DockerHub**: Must have Docker installed locally and DockerHub account
3. **Image management**: Must track versions, push to registry, update Job YAMLs with new tags
4. **Storage overhead**: Images consume DockerHub storage (free tier: unlimited public images)

### When to Use Each Approach

| Scenario | Recommended Approach | Reason |
|----------|---------------------|---------|
| Quick one-off test | Inline script | No setup needed |
| Smoke test iterations | Docker | Fast rebuild cycle |
| 3-day production run | Docker | Better reproducibility |
| Debugging environment issues | Inline script | Can modify inline |
| Multiple runs with code changes | Docker | BuildKit caching wins |

---

## Implementation Plan

### Phase 1: Create Required Files

#### 1.1 Create `pyproject.toml`

This file defines Python dependencies for `uv` (fast pip alternative).

**Location:** `/Users/alexanderhuth/samsung-to-kaggle/pyproject.toml`

```toml
[project]
name = "trm-arc2-kaggle"
version = "0.1.0"
description = "TRM training pipeline for ARC Prize 2025"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    # Core PyTorch (uv auto-detects CUDA version from base image)
    "torch>=2.4.0",
    "torchvision>=0.19.0",
    "torchaudio>=2.4.0",

    # TRM dependencies
    "einops>=0.8.0",
    "tqdm>=4.66.0",
    "coolname>=2.2.0",
    "pydantic>=2.0.0",
    "argdantic>=1.0.0",
    "omegaconf>=2.3.0",
    "hydra-core>=1.3.0",
    "packaging>=23.0",
    "numba>=0.59.0",
    "triton>=2.1.0",

    # Optional: adam-atan2 (may fail, fallback to Adam is OK)
    # "adam-atan2>=0.1.0",  # Comment out if build issues
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "black>=24.0.0",
    "ruff>=0.3.0",
]

[build-system]
requires = ["setuptools>=65.0", "wheel"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["trm_repo", "kaggle_trm_code"]
```

**Notes:**
- `uv` automatically installs CUDA-compatible PyTorch based on base image
- `adam-atan2` may fail to build; code falls back to Adam automatically
- `setuptools<70.0.0` constraint not needed with `uv` (cleaner dep resolution)

#### 1.2 Create `Dockerfile`

**Location:** `/Users/alexanderhuth/samsung-to-kaggle/Dockerfile`

```dockerfile
# Use CUDA 12.1 base (matches existing inline script)
# Alternative: nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 (CUDA 12.8)
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

# Layer 1: System packages (slow to change)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive \
    apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libssl-dev \
    tmux \
    ripgrep \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Layer 2: Install uv (Python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv ~/.local/bin/uv /usr/local/bin/uv

# Layer 3: Python dependencies (moderate change frequency)
WORKDIR /workspace/trm
COPY pyproject.toml .

# Use uv to install dependencies (fast, links to system Python)
ENV UV_LINK_MODE=copy
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r pyproject.toml

# Attempt to build adam-atan2 with H200/H100 arch (SM90)
# Fallback to Adam if build fails (already handled in code)
ENV TORCH_CUDA_ARCH_LIST="9.0"
ENV FORCE_CUDA=1
RUN uv pip install --system --no-cache-dir --no-build-isolation adam-atan2 || \
    echo "adam-atan2 build failed, will use fallback Adam optimizer"

# Layer 4: Application code (fast to change)
COPY . .

# Install package in editable mode (no-deps since already installed)
RUN uv pip install --system --no-deps -e .

# Set environment defaults
ENV PYTHONUNBUFFERED=1
ENV WANDB_MODE=disabled
ENV WANDB_DISABLED=true

# Default command (overridden by Job YAML)
CMD ["bash"]
```

**Build optimization notes:**
- `--mount=type=cache` for uv cache speeds up rebuilds
- `uv` is 10-100x faster than pip for dependency resolution
- Layer ordering: slow-changing deps first, code last
- `rm -rf /var/lib/apt/lists/*` reduces image size

#### 1.3 Create `.dockerignore`

**Location:** `/Users/alexanderhuth/samsung-to-kaggle/.dockerignore`

```
# Git
.git/
.gitignore

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
ENV/
env/

# IDE
.vscode/
.idea/
*.swp
*.swo
.DS_Store

# Jupyter
.ipynb_checkpoints/

# Data (exclude to reduce image size)
data/
checkpoints/
out/
*.pt
*.safetensors

# Logs
*.log
wandb/

# Documentation (not needed in runtime image)
docs/
*.md
!README.md

# Jobs (Kubernetes YAMLs not needed in image)
jobs/

# Scripts (not needed in image, but could include if useful)
scripts/auto_kill_instance.sh
scripts/launch_prime_intellect.py
```

**Important:** Excluding `data/` and `checkpoints/` keeps image small. Dataset is built inside Job, not baked into image.

---

## Build & Push Workflow

### Prerequisites

1. **Docker installed:** `docker --version` (must support BuildKit)
2. **DockerHub account:** Create free account at https://hub.docker.com
3. **Login to DockerHub:**
   ```bash
   docker login
   # Enter username and password
   ```

### Build Command

From repository root:

```bash
cd /Users/alexanderhuth/samsung-to-kaggle

# Build with BuildKit caching (fast)
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t <your-dockerhub-username>/trm-arc2:v1 \
  --push \
  .
```

**Replace:** `<your-dockerhub-username>` with your DockerHub username

**Example:**
```bash
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t seconds0/trm-arc2:v1 \
  --push \
  .
```

**Build flags explained:**
- `--platform linux/amd64`: Ensure compatibility with CoreWeave x86_64 nodes
- `-t seconds0/trm-arc2:v1`: Tag with version (increment for each release)
- `--push`: Push to DockerHub immediately after build
- `.`: Build context (current directory)

### Version Tagging Strategy

**CRITICAL:** CoreWeave caches Docker images aggressively. **Never use `:latest` tag.**

Recommended strategy:

```bash
# v1: Initial implementation
docker build -t seconds0/trm-arc2:v1 --push .

# v2: Fix adam-atan2 build
docker build -t seconds0/trm-arc2:v2 --push .

# v3: Update to Hydra 1.4
docker build -t seconds0/trm-arc2:v3 --push .

# Or use date-based tags
docker build -t seconds0/trm-arc2:2025-10-08 --push .

# Or git commit SHA
GIT_SHA=$(git rev-parse --short HEAD)
docker build -t seconds0/trm-arc2:$GIT_SHA --push .
```

**Update Job YAML image field to match:**
```yaml
containers:
  - name: trainer
    image: seconds0/trm-arc2:v2  # <-- Change this when you push new image
    imagePullPolicy: Always
```

### Rebuild After Code Changes

```bash
# Edit code
vim trm_repo/pretrain.py

# Rebuild (only Layer 4 rebuilds, ~30 sec)
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t seconds0/trm-arc2:v2 \
  --push \
  .

# Update Job YAML to use v2
sed -i 's/trm-arc2:v1/trm-arc2:v2/' jobs/trm-h200-smoke-docker.yaml

# Apply updated job
kubectl apply -f jobs/trm-h200-smoke-docker.yaml
```

---

## Job Configuration

### Create Docker-Based Job YAML

**File:** `jobs/trm-h200-smoke-docker.yaml`

```yaml
# CoreWeave H200 Smoke Test Job (Docker-based)
# Purpose: Validate TRM training pipeline with pre-built Docker image
# Startup time: ~1-2 min (vs ~10-15 min for inline script)
#
# Usage: kubectl apply -f jobs/trm-h200-smoke-docker.yaml && kubectl logs -f job/trm-arc2-h200-smoke-docker

apiVersion: batch/v1
kind: Job
metadata:
  name: trm-arc2-h200-smoke-docker
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 3600        # 1 hour
  ttlSecondsAfterFinished: 3600      # Auto-cleanup after 1hr
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB
      containers:
      - name: trainer
        image: seconds0/trm-arc2:v1   # <-- UPDATE THIS when you rebuild
        imagePullPolicy: Always        # Always pull to avoid stale cache
        command: ["bash", "-c"]
        args:
          - |
            set -euo pipefail

            # Dataset already exists in image? No, build it fresh
            cd /workspace/trm/trm_repo
            python -m dataset.build_arc_dataset \
              --input-file-prefix kaggle/combined/arc-agi \
              --output-dir /workspace/data/arc2concept-aug-100 \
              --subsets training2 evaluation2 concept \
              --test-set-name evaluation2 \
              --num-aug 100 \
              --max-puzzles 100

            # Verify dataset (CRITICAL: must be 2 files for TRM)
            FILE_COUNT=$(find /workspace/data/arc2concept-aug-100/ -name dataset.json | wc -l)
            if [ "$FILE_COUNT" != "2" ]; then
              echo "❌ Dataset verification failed! Found $FILE_COUNT files, expected 2"
              exit 1
            fi
            echo "✅ Dataset verified: 2 files (train, test)"

            # Launch training (4×H200, single node, 1 epoch)
            cd /workspace/trm
            DISABLE_COMPILE=1 \
            torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
              trm_repo/pretrain.py \
              arch=trm \
              data_paths="[/workspace/data/arc2concept-aug-100]" \
              epochs=1 \
              eval_interval=1 \
              arch.L_layers=2 \
              arch.H_cycles=3 \
              arch.L_cycles=4 \
              arch.forward_dtype=bfloat16 \
              evaluators='[{name: arc@ARC}]' \
              +run_name=smoke_h200_docker \
              +checkpoint_path=/workspace/checkpoints/smoke_h200_docker
        resources:
          limits:
            nvidia.com/gpu: 4
            cpu: "16"
            memory: 128Gi
```

**Key differences from inline script:**
1. `image: seconds0/trm-arc2:v1` (custom image, not base pytorch image)
2. `imagePullPolicy: Always` (force pull to avoid CoreWeave caching)
3. No `apt-get` or `pip install` (already in image)
4. No `git clone` (code already in image at `/workspace/trm`)
5. Script goes straight to dataset building + training

### Full Training Job (Docker-based)

**File:** `jobs/trm-h200-full-docker.yaml`

```yaml
# CoreWeave H200 Full Training Job (Docker-based)
# Purpose: 3-day production training run with Docker image
# Cost: ~$4,953 (72 hours @ $68.80/hr for 4×H200)
#
# Usage: kubectl apply -f jobs/trm-h200-full-docker.yaml

apiVersion: batch/v1
kind: Job
metadata:
  name: trm-arc2-h200-full-docker
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 259200     # 3 days
  ttlSecondsAfterFinished: 3600
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB
      containers:
      - name: trainer
        image: seconds0/trm-arc2:v1   # <-- UPDATE THIS
        imagePullPolicy: Always
        command: ["bash", "-c"]
        args:
          - |
            set -euo pipefail

            # Build full dataset (1000 augmentations)
            cd /workspace/trm/trm_repo
            python -m dataset.build_arc_dataset \
              --input-file-prefix kaggle/combined/arc-agi \
              --output-dir /workspace/data/arc2concept-aug-1000 \
              --subsets training2 evaluation2 concept \
              --test-set-name evaluation2

            # Verify (must be 2 files)
            test "$(find /workspace/data/arc2concept-aug-1000/ -name dataset.json | wc -l)" = 2

            # Launch training (full run)
            cd /workspace/trm
            DISABLE_COMPILE=1 \
            torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 \
              trm_repo/pretrain.py \
              arch=trm \
              data_paths="[/workspace/data/arc2concept-aug-1000]" \
              arch.L_layers=2 \
              arch.H_cycles=3 \
              arch.L_cycles=4 \
              global_batch_size=768 \
              +run_name=full_h200_docker \
              ema=True \
              +checkpoint_path=/workspace/checkpoints/trm_h200_run1
        resources:
          limits:
            nvidia.com/gpu: 4
            cpu: "32"
            memory: 256Gi
        # Uncomment to use PVC for persistent checkpoints
        # volumeMounts:
        # - name: trm-workspace
        #   mountPath: /workspace/checkpoints
      # volumes:
      # - name: trm-workspace
      #   persistentVolumeClaim:
      #     claimName: trm-workspace-pvc
```

---

## Testing Strategy

### Phase 1: Local Build Test (5 min)

Verify Docker image builds successfully:

```bash
cd /Users/alexanderhuth/samsung-to-kaggle

# Build locally (don't push yet)
DOCKER_BUILDKIT=1 docker build -t trm-arc2:test .

# Verify image exists
docker images | grep trm-arc2

# Test image locally (optional, requires local GPU)
docker run --rm --gpus all trm-arc2:test nvidia-smi
docker run --rm trm-arc2:test python -c "import torch; print(torch.cuda.is_available())"
```

**Expected:** Build completes in ~5-10 minutes, image size ~8-12 GB.

### Phase 2: Push to DockerHub (2 min)

```bash
# Tag with your DockerHub username
docker tag trm-arc2:test seconds0/trm-arc2:v1

# Push to DockerHub
docker push seconds0/trm-arc2:v1
```

**Expected:** Upload completes, image visible at https://hub.docker.com/r/seconds0/trm-arc2

### Phase 3: CoreWeave Smoke Test (10 min)

```bash
# Update Job YAML with your image
sed -i 's|image:.*|image: seconds0/trm-arc2:v1|' jobs/trm-h200-smoke-docker.yaml

# Apply job
kubectl apply -f jobs/trm-h200-smoke-docker.yaml

# Follow logs
kubectl logs -f job/trm-arc2-h200-smoke-docker
```

**Expected output:**
1. Pod starts in ~30 sec (fast image pull)
2. Dataset builds in ~2-3 min (100 samples)
3. Dataset verification passes (2 files)
4. Training runs 1 epoch (~3-5 min)
5. Checkpoint + submission.json created

**Success criteria:**
- ✅ Job status: Succeeded
- ✅ No dependency errors (torch, hydra, adam-atan2 fallback OK)
- ✅ Training completes without OOM or NCCL errors
- ✅ Checkpoint directory exists: `/workspace/checkpoints/smoke_h200_docker/step_*`
- ✅ Evaluator output: `/workspace/checkpoints/smoke_h200_docker/evaluator_ARC_step_*/submission.json`

### Phase 4: Code Change Iteration Test (1 min)

Test fast rebuild cycle:

```bash
# Make trivial code change
echo "# Test change" >> trm_repo/pretrain.py

# Rebuild (only Layer 4, ~30 sec)
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t seconds0/trm-arc2:v2 \
  --push \
  .

# Update Job YAML
sed -i 's/trm-arc2:v1/trm-arc2:v2/' jobs/trm-h200-smoke-docker.yaml

# Rerun smoke test
kubectl delete job trm-arc2-h200-smoke-docker
kubectl apply -f jobs/trm-h200-smoke-docker.yaml
```

**Expected:** Rebuild takes ~30 sec (vs 10+ min for inline script).

---

## Pre-CoreWeave Validation Plan

### Overview

This section provides a complete validation workflow for testing your Docker image **before** running on CoreWeave. The goal is to catch build and environment issues early, without spending on GPU time.

### Testing Philosophy

**Local tests answer:**
- ✅ Does the Docker image build successfully?
- ✅ Are all Python dependencies installed correctly?
- ✅ Do TRM modules import without errors?
- ✅ Does Hydra config parsing work?

**Local tests cannot answer:**
- ❌ Will multi-GPU distributed training work? (requires 4×H100/H200)
- ❌ Are there NCCL/CUDA runtime issues? (requires Linux + NVIDIA GPUs)
- ❌ Does the model actually train? (requires GPUs + time)

**Therefore:** Local tests are necessary but not sufficient. You **must** run a GPU smoke test (either CoreWeave or intermediate platform like RunPod).

---

### Step 1: Create Docker Buildx Builder (One-Time Setup)

Before building multi-platform images, create a buildx builder:

```bash
# Check if builder already exists
docker buildx ls

# Create new builder if needed
docker buildx create --name trm-builder --use || true

# Verify builder is active
docker buildx ls | grep trm-builder
```

**Expected output:**
```
trm-builder *  docker-container
  trm-builder0  unix:///var/run/docker.sock  running  v0.11.6
```

---

### Step 2: Build Docker Image (Local Test)

Build for CoreWeave's `linux/amd64` architecture:

```bash
cd /Users/alexanderhuth/samsung-to-kaggle

# Build for amd64 without pushing (local test)
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  --load \
  -t alexthuth/trm-arc2:v1-local \
  .
```

**What to watch for:**
- ✅ All layers complete without errors
- ✅ `uv pip install` succeeds for all dependencies
- ✅ adam-atan2 build may fail (this is OK, code falls back to Adam)
- ✅ Final image size ~8-12 GB

**Common issues:**
- **BuildKit not available:** Update Docker Desktop to latest version
- **Platform not supported:** Use `--load` flag (builds for single platform)
- **Out of disk space:** Clean up old images with `docker system prune`

**Time:** 5-15 minutes (first build), ~30 seconds (subsequent builds with cache)

---

### Step 3: Verify Python Environment

Test that all imports work and versions are correct:

```bash
docker run --rm alexthuth/trm-arc2:v1-local bash -c "
  echo '=== Python version ==='
  python --version

  echo ''
  echo '=== PyTorch version ==='
  python -c 'import torch; print(f\"PyTorch: {torch.__version__}\")'

  echo ''
  echo '=== CUDA available (CPU-only on Mac is OK) ==='
  python -c 'import torch; print(f\"CUDA: {torch.cuda.is_available()}\")'

  echo ''
  echo '=== Core dependencies ==='
  python -c '
import einops
import tqdm
import hydra
import omegaconf
import numba
import wandb
print(\"✅ All core imports successful\")
'

  echo ''
  echo '=== TRM imports ==='
  python -c 'from trm_repo.models import trm; print(\"✅ TRM model imports OK\")'
  python -c 'from trm_repo import pretrain; print(\"✅ pretrain module imports OK\")'
"
```

**Expected output:**
```
=== Python version ===
Python 3.10.14

=== PyTorch version ===
PyTorch: 2.5.1+cu121

=== CUDA available ===
CUDA: False  # OK on Mac, will be True on CoreWeave

=== Core dependencies ===
✅ All core imports successful

=== TRM imports ===
✅ TRM model imports OK
✅ pretrain module imports OK
```

**Success criteria:** No import errors, all ✅ messages appear

---

### Step 4: Test Hydra Config Parsing

Verify that Hydra can load and parse the training configuration:

```bash
docker run --rm alexthuth/trm-arc2:v1-local bash -c "
  cd /workspace/trm
  python -c '
import sys
sys.path.insert(0, \"/workspace/trm/trm_repo\")
from hydra import compose, initialize
from omegaconf import OmegaConf

with initialize(config_path=\"trm_repo/conf\", version_base=\"1.3\"):
    cfg = compose(config_name=\"pretrain\", overrides=[\"arch=trm\"])
    print(\"✅ Config loaded successfully\")
    print(\"\")
    print(\"=== TRM Architecture Config ===\")
    print(OmegaConf.to_yaml(cfg.arch))
'
"
```

**Expected output:**
```
✅ Config loaded successfully

=== TRM Architecture Config ===
L_layers: 2
H_cycles: 3
L_cycles: 4
hidden_size: 512
num_heads: 8
...
```

**Success criteria:** Config loads without errors, YAML output shows expected hyperparameters

---

### Step 5: Verify Docker Hub Readiness

Check that you're logged into Docker Hub and can push images:

```bash
# Check current login status
docker info | grep Username

# Login if needed (safe method, no token in history)
export DOCKERHUB_TOKEN='your-token-here'
printf "%s" "$DOCKERHUB_TOKEN" | docker login -u alexthuth --password-stdin
unset DOCKERHUB_TOKEN

# Verify login
docker info | grep Username
```

**Expected output:**
```
Username: alexthuth
```

---

### Decision Point: RunPod vs Direct to CoreWeave

After local tests pass, you have two options:

#### Option A: Go Direct to CoreWeave (Recommended)

**When to choose:**
- Local tests all pass ✅
- You're confident in the Dockerfile
- You have CoreWeave access ready
- You want to minimize overhead

**Next steps:**
1. Push image to Docker Hub (Step 6)
2. Apply smoke test job on CoreWeave
3. Monitor for 20-30 minutes
4. Debug any GPU-specific issues

**Cost:** ~$7-10 for smoke test (30 min on 4×H200)

---

#### Option B: Test on RunPod First

**When to choose:**
- First time using Docker workflow
- Uncertain about CUDA/NCCL setup
- Want cheaper iteration before CoreWeave
- Don't have CoreWeave access yet

**Platform details:**
- **Service:** RunPod.io (container-based GPU cloud)
- **Cost:** ~$1.29/hr for A100 80GB, ~$2.89/hr for H100
- **Workflow:** Upload Docker image → create Pod → SSH and test

**Next steps:**
1. Push image to Docker Hub
2. Create RunPod account
3. Deploy pod with custom Docker image `alexthuth/trm-arc2:v1`
4. SSH into pod and run training command manually
5. Verify one epoch completes successfully
6. Once validated, proceed to CoreWeave

**Cost:** ~$1-2 for 30-min RunPod test, then ~$7-10 for CoreWeave smoke test

**RunPod quickstart:**
```bash
# 1. Push to Docker Hub (same as CoreWeave workflow)
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t alexthuth/trm-arc2:v1 \
  --push \
  .

# 2. Go to RunPod.io → Pods → Deploy
# 3. Select "Custom Docker Image"
# 4. Enter: alexthuth/trm-arc2:v1
# 5. Choose GPU: 1×H100 or 1×A100
# 6. Add volume (optional): 50GB for dataset
# 7. Start Pod → SSH or Web Terminal

# 8. Inside pod, run smoke test:
cd /workspace/trm/trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /tmp/dataset-test \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2 \
  --num-aug 100 \
  --max-puzzles 50

# Single-GPU smoke (no torchrun needed for 1 GPU)
cd /workspace/trm
python trm_repo/pretrain.py \
  arch=trm \
  data_paths="[/tmp/dataset-test]" \
  epochs=1 \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
  +run_name=runpod_smoke

# Verify checkpoint created
ls /workspace/checkpoints/
```

---

### Step 6: Push to Docker Hub

Once local tests pass and you've decided on next steps, push the image:

```bash
cd /Users/alexanderhuth/samsung-to-kaggle

# Build and push for production
DOCKER_BUILDKIT=1 docker buildx build \
  --platform linux/amd64 \
  -t alexthuth/trm-arc2:v1 \
  --push \
  .

# Verify push succeeded
docker manifest inspect alexthuth/trm-arc2:v1
```

**Success criteria:**
- ✅ Image appears at https://hub.docker.com/r/alexthuth/trm-arc2/tags
- ✅ Tag shows `v1`
- ✅ Platform shows `linux/amd64`

---

### Summary: Complete Validation Checklist

**Local (Required):**
- [ ] Docker buildx builder exists
- [ ] Image builds successfully for linux/amd64
- [ ] Python environment test passes (all imports OK)
- [ ] Hydra config parsing test passes
- [ ] Docker Hub login works
- [ ] Image pushed to Docker Hub

**Remote GPU Test (Required - choose one):**
- [ ] **Option A:** CoreWeave smoke test completes (4×H200, 30 min)
- [ ] **Option B:** RunPod smoke test completes first (1×H100, 30 min), then CoreWeave

**Success Definition:**
- ✅ Local tests: No import errors, config parses correctly
- ✅ GPU smoke test: Dataset builds, 1 epoch completes, checkpoint saved

---

### Troubleshooting Local Tests

#### Build fails with "setuptools" error

**Not an issue with this workflow.** The Dockerfile uses `uv` which has better dependency resolution than pip. The `setuptools<70.0.0` constraint is not needed.

#### "CUDA: False" on Mac

**This is expected.** Mac doesn't have NVIDIA GPUs. The value will be `True` when running on CoreWeave/RunPod.

#### Import errors for `trm_repo`

**Check:** Did the `COPY . .` step complete in Dockerfile? Verify with:
```bash
docker run --rm alexthuth/trm-arc2:v1-local ls -la /workspace/trm/trm_repo
```

#### adam-atan2 build fails

**This is OK.** The code automatically falls back to standard Adam optimizer. Performance difference is negligible for smoke tests.

---

### Next Steps After Validation

**If local + RunPod tests pass:**
1. Update `jobs/trm-h200-smoke-docker.yaml` with your image tag
2. Apply to CoreWeave: `kubectl apply -f jobs/trm-h200-smoke-docker.yaml`
3. Monitor logs: `kubectl logs -f job/trm-arc2-h200-smoke-docker`
4. Verify success, then run full 3-day training

**If local tests pass, skipping RunPod:**
1. Same as above - go straight to CoreWeave
2. Be prepared to iterate if GPU-specific issues arise
3. Budget extra time for potential debugging (~1-2 hours)

---

## Migration Guide

### Converting Existing Jobs to Docker

**Before (inline script):**
```yaml
containers:
- name: trainer
  image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
  command: ["bash", "-lc"]
  args:
    - |
      apt-get update && apt-get install -y git ...
      git clone https://github.com/...
      pip install einops tqdm ...
      python -m dataset.build_arc_dataset ...
      torchrun ... pretrain.py ...
```

**After (Docker-based):**
```yaml
containers:
- name: trainer
  image: seconds0/trm-arc2:v1
  imagePullPolicy: Always
  command: ["bash", "-c"]
  args:
    - |
      cd /workspace/trm/trm_repo
      python -m dataset.build_arc_dataset ...
      torchrun ... pretrain.py ...
```

### What to Keep in Job Script

Even with Docker, you still need to:
1. **Build dataset** (not baked into image, too large)
2. **Verify dataset** (MANDATORY step)
3. **Launch training** (with specific hyperparameters)

### What to Remove from Job Script

No longer needed:
- ❌ `apt-get install`
- ❌ `git clone`
- ❌ `pip install`
- ❌ `TORCH_CUDA_ARCH_LIST` / `FORCE_CUDA` exports (set in Dockerfile)
- ❌ `WANDB_MODE` exports (set in Dockerfile as ENV)

---

## Troubleshooting

### Problem 1: Image Pull Fails

**Symptom:**
```
Failed to pull image "seconds0/trm-arc2:v1": rpc error: code = NotFound
```

**Solution:**
1. Verify image exists on DockerHub: https://hub.docker.com/r/seconds0/trm-arc2
2. Check image name matches exactly (case-sensitive)
3. Ensure image is public (not private)
4. Check CoreWeave can reach DockerHub (should work by default)

### Problem 2: Old Image Cached

**Symptom:** Job runs old code even after rebuilding image with same tag

**Root cause:** CoreWeave caches images aggressively

**Solution:**
1. Use unique tags (v1, v2, v3, not `:latest`)
2. Always set `imagePullPolicy: Always` in Job YAML
3. Increment version on every push

### Problem 3: adam-atan2 Build Fails in Dockerfile

**Symptom:**
```
ERROR: Failed building wheel for adam-atan2
```

**Solution:**
1. This is expected on some systems
2. Dockerfile already has `|| echo "fallback to Adam"`
3. Code will use standard Adam optimizer (slight quality loss, acceptable)
4. To fix: ensure base image has CUDA devel tools + correct TORCH_CUDA_ARCH_LIST

### Problem 4: Large Image Size

**Symptom:** Image is >20 GB, slow to pull

**Solution:**
1. Verify `.dockerignore` excludes `data/`, `checkpoints/`, `*.pt`
2. Add `rm -rf /var/lib/apt/lists/*` after apt-get
3. Use multi-stage build (advanced, not covered here)

### Problem 5: Build Takes Forever

**Symptom:** Docker build takes 10+ minutes even with BuildKit

**Root cause:** Not using layer caching, rebuilding everything

**Solution:**
1. Ensure `DOCKER_BUILDKIT=1` is set
2. Check layer order: slow-changing deps first (apt, uv), code last (COPY .)
3. Use `--mount=type=cache` for uv cache
4. Don't change `pyproject.toml` frequently

### Problem 6: Permission Errors in Container

**Symptom:**
```
PermissionError: [Errno 13] Permission denied: '/workspace/data'
```

**Solution:**
1. In Dockerfile, create directories with correct permissions:
   ```dockerfile
   RUN mkdir -p /workspace/data /workspace/checkpoints && \
       chmod -R 777 /workspace
   ```
2. Or in Job script:
   ```bash
   mkdir -p /workspace/data /workspace/checkpoints
   ```

---

## Comparison Table

| Feature | Inline Script | Docker |
|---------|---------------|--------|
| **Setup time** | 10-15 min | 1-2 min |
| **Initial complexity** | Low (just YAML) | Medium (Dockerfile + pyproject) |
| **Rebuild time** | 10-15 min | 30 sec (code changes) |
| **Reproducibility** | Moderate (apt/pip can vary) | High (locked in image) |
| **Debugging** | Easy (edit inline) | Medium (rebuild required) |
| **Iteration speed** | Slow | Fast |
| **Recommended for** | One-off tests | Production, smoke tests |
| **CoreWeave guidance** | OK | Recommended |
| **Cost savings (smoke)** | Baseline | ~$1.26 savings |
| **Cost savings (3-day)** | Baseline | ~$1.26 (negligible) |

---

## Next Steps

1. **Create files** (Phase 1):
   - `pyproject.toml`
   - `Dockerfile`
   - `.dockerignore`

2. **Test locally** (Phase 2):
   - `docker build -t trm-arc2:test .`
   - Verify image size reasonable (~8-12 GB)

3. **Push to DockerHub** (Phase 3):
   - `docker tag trm-arc2:test <username>/trm-arc2:v1`
   - `docker push <username>/trm-arc2:v1`

4. **Create Docker Job YAMLs** (Phase 4):
   - `jobs/trm-h200-smoke-docker.yaml`
   - `jobs/trm-h200-full-docker.yaml`

5. **Run smoke test on CoreWeave** (Phase 5):
   - `kubectl apply -f jobs/trm-h200-smoke-docker.yaml`
   - Verify faster startup and training works

6. **Iterate** (Phase 6):
   - Edit code
   - Rebuild (fast)
   - Test
   - Repeat

---

## References

- CoreWeave Kubernetes docs: https://docs.coreweave.com/
- Docker BuildKit: https://docs.docker.com/build/buildkit/
- uv documentation: https://github.com/astral-sh/uv
- Existing inline Jobs: `jobs/trm-h200-smoke.yaml`, `jobs/trm-h200-full.yaml`
- Full training guide: `docs/full-training-guide.md`
- CLI guide: `docs/coreweave-cli-guide.md`

---

**Questions?** See `docs/full-training-guide.md` for environment setup details or `docs/coreweave-cli-guide.md` for kubectl/k9s commands.
