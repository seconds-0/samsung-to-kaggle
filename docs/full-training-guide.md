# TRM Full Training Run Guide (ARC‑AGI‑2)

This guide covers end‑to‑end training of Tiny Recursive Models (TRM) for ARC‑AGI‑2 on a multi‑GPU cloud instance, including hardware selection, environment setup, data building, training commands, checkpointing/resume, robustness, verification, and Kaggle packaging.

> Tip: Keep Weights & Biases (W&B) disabled unless you need dashboards; Kaggle runs are offline.

---

## 1) Hardware & Pricing

Recommended GPU: 4×H100 (80GB). Alternatives: 4×A100‑80G, 4×L40S (48GB).

Typical price ranges (subject to market):
- H100: $1.5–$3.5/GPU‑hr
- A100‑80G: $1.0–$2.5/GPU‑hr
- L40S: $0.4–$1.2/GPU‑hr

### Vast.ai (CLI)
- Install CLI: `pipx install vastai` or `pip3 install vastai`
- Auth: `vastai set api_key <VAST_API_KEY>`
- Search examples (sorted by dollars per hour `dph`):
  - H100 (4+ gpus, verified, reliable network):
    ```bash
    vastai search offers 'verified=true num_gpus>=4 gpu_name=H100 reliability>0.98 inet_down>200 inet_up>100' -o dph -raw
    ```
  - A100‑80G:
    ```bash
    vastai search offers 'verified=true num_gpus>=4 gpu_name=A100 reliability>0.98' -o dph -raw
    ```
  - L40S:
    ```bash
    vastai search offers 'verified=true num_gpus>=4 gpu_name=L40S reliability>0.98' -o dph -raw
    ```
- Launch example:
  ```bash
  vastai create instance <OFFER_ID> \
    --image pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel \
    --disk 200 \
    --onstart-cmd "sleep infinity"
  vastai ssh <INSTANCE_ID>
  ```

### Prime Intellect (API)
- Set token: `export PI_TOKEN='<YOUR_PI_TOKEN>'`
- Query GPUs/prices (example pattern):
  ```bash
  curl -H "Authorization: Bearer $PI_TOKEN" \
       'https://api.primeintellect.ai/v1/gpus?gpu=H100&min_gpus=4'
  ```
- Choose best $/hr in a nearby region to reduce latency.

---

## 2) Container Image

Use a devel image with CUDA toolkit + nvcc (needed to build `adam-atan2`):
- Recommended: `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel`
- Alternative: `pytorch/pytorch:2.5.0-cuda12.4-cudnn9-devel` (ensure matching Torch CUDA wheels)

---

## 3) Instance Setup

Run these on the provisioned host (inside the container):

```bash
apt-get update && apt-get install -y git tmux build-essential libssl-dev
python3 -m pip install --upgrade pip wheel setuptools
```

Clone your workspace (this repo) to `/workspace`:

```bash
mkdir -p /workspace && cd /workspace
# If you have your patched repo in a remote, use it; otherwise:
git clone https://github.com/your-org-or-local/samsung-to-kaggle.git trm
cd /workspace/trm
```

Python deps:

```bash
pip install einops tqdm coolname pydantic argdantic omegaconf hydra-core packaging numba triton
# Torch (if not present in image)
pip install --pre --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Install `adam-atan2` (CUDA build):

```bash
# Set SM arch list per GPU type (choose one):
# H100 (SM90):
export TORCH_CUDA_ARCH_LIST="9.0"
# A100 (SM80):
# export TORCH_CUDA_ARCH_LIST="8.0"
# L40S (Ada, SM89):
# export TORCH_CUDA_ARCH_LIST="8.9"

export FORCE_CUDA=1
pip install --no-cache-dir --no-build-isolation adam-atan2
```

Disable W&B by default (optional):

```bash
export WANDB_MODE=disabled
export WANDB_DISABLED=true
```

---

## 4) Build ARC‑AGI‑2 Data

Use the bundled JSONs (`trm_repo/kaggle/combined`) and produce a training dataset:

```bash
cd /workspace/trm/trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
```

Notes:
- Do not mix ARC‑AGI‑1 eval with ARC‑AGI‑2 training.
- Output directory will contain arrays + `dataset.json` per split.

---

## 5) Training Parameters & Launch (4×H100)

Baseline TRM settings:
- `arch=trm`, `arch.L_layers=2`, `arch.H_cycles=3`, `arch.L_cycles=4` (or 6)
- `global_batch_size`: start from 768 and adjust to VRAM
- Optimizer: AdamATan2 (installed above)
- Precision: `arch.forward_dtype=bfloat16`
- EMA: `ema=True`

Launch (single node, 4 GPUs):

```bash
cd /workspace/trm/trm_repo
DISABLE_COMPILE=1 \
WANDB_MODE=disabled WANDB_DISABLED=true \
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
  arch=trm \
  data_paths="[/workspace/data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
  +run_name=pretrain_att_arc2concept \
  ema=True \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

Tips:
- If stable, try enabling `torch.compile` by removing `DISABLE_COMPILE=1` for extra performance.
- If `adam-atan2` fails to build, the code falls back to Adam automatically (slight quality impact).

---

## 6) Checkpointing & Resume

- Checkpoints are saved under `+checkpoint_path` at each eval cycle:
  - `/workspace/checkpoints/trm_arc2_run1/step_<N>`
- Resume example:
  ```bash
  torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
    arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
    load_checkpoint=/workspace/checkpoints/trm_arc2_run1/step_<N> \
    +checkpoint_path=/workspace/checkpoints/trm_arc2_run1_resume
  ```
- Puzzle embeddings are reshaped automatically if identifier counts differ.

---

## 7) Robustness & Monitoring

- Logs: stdout shows progress; evaluation prints “Completed inference in X steps”.
- Precision: keep `bfloat16`; if instability occurs, try `arch.forward_dtype=float32`.
- NCCL: single‑node defaults usually work. For multi‑node, configure rendezvous and open ports.
- Dataloader: already optimized for compute‑bound training (`num_workers=1`).

---

## 8) Verification (Evaluation & Submission Artifact)

Enable the ARC evaluator to write Kaggle‑style `submission.json` per checkpoint:

```bash
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
  arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
  evaluators='[{name: arc@ARC}]' \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

This produces:
- `/workspace/checkpoints/trm_arc2_run1/evaluator_ARC_step_<N>/submission.json`

Use it for local validation and as a baseline Kaggle submission prototype.

---

## 9) Packaging for Kaggle

Two datasets are needed:

1) Code dataset (offline inference): our `kaggle_trm_code/` as `seconds0/trm-arc2-code-v2`, containing:
   - `infer_trm_arc.py`: TRM inference; falls back to baseline if weights absent.
   - `trm_vendor/`: minimal TRM vendor modules (pure PyTorch + tiny einops shim)
   - `dataset-metadata.json`, `README.md`, `LICENSE`

2) Weights dataset: e.g. `seconds0/trm-arc2-weights-v1` with:
   - `weights/model.pt`: the trained checkpoint (from `/workspace/checkpoints/.../step_<N>`)
   - `weights/config.json`: exact model config used (hidden_size, num_heads, L/H cycles, seq_len=900, vocab_size=12, halt_max_steps, forward_dtype, puzzle_emb_ndim/len)
   - `dataset-metadata.json`

Kernel: attach both datasets, enable GPU, disable internet, source competition `arc-prize-2025`. Our kernel script `kaggle_kernel_trm/trm_arc2_infer.py` loads v2 code and weights automatically.

---

## 10) Budgeting

- Target runtime: ~3 days on 4×H100 for baseline config (per upstream README).
- Rough cost ranges (query current offers before booking):
  - H100: 4×$2.2/GPU‑hr × 72hr ≈ $630 (range $400–$1k)
  - A100‑80G: 4×$1.6/GPU‑hr × 72hr ≈ $460
  - L40S: 4×$0.8/GPU‑hr × 72hr ≈ $230 (may require longer training or tuning)

---

## 11) Quick Repro Scripts

Build data:
```bash
python -m trm_repo.dataset.build_arc_dataset \
  --input-file-prefix trm_repo/kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
```

Train (4×H100):
```bash
DISABLE_COMPILE=1 WANDB_MODE=disabled WANDB_DISABLED=true TORCH_CUDA_ARCH_LIST=9.0 FORCE_CUDA=1 \
  torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 trm_repo/pretrain.py \
  arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
  +run_name=pretrain_att_arc2concept ema=True \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

Evaluate (ARC evaluator enabled):
```bash
torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 trm_repo/pretrain.py \
  arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
  evaluators='[{name: arc@ARC}]' \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

---

## 12) Common Pitfalls & Fixes

- `adam-atan2` build fails:
  - Use a CUDA devel image; set `FORCE_CUDA=1` and `TORCH_CUDA_ARCH_LIST` appropriately; retry install.
  - Fallback to Adam is automatic, but may slightly affect quality.
- BF16/precision issues: temporarily switch to `arch.forward_dtype=float32` to isolate.
- Torch compile instability: start with `DISABLE_COMPILE=1`; re‑enable once stable.
- NCCL: for multi‑node, configure rendezvous/ports; for single node, defaults typically work.

---

## 13) Optional: One‑Click Vast.ai On‑Start Bootstrap

You can pass an on‑start script to Vast.ai to fully bootstrap:

```bash
#!/usr/bin/env bash
set -euo pipefail
apt-get update && apt-get install -y git tmux build-essential libssl-dev
python3 -m pip install --upgrade pip wheel setuptools
mkdir -p /workspace && cd /workspace
# TODO: replace with your repo URL
git clone https://github.com/your-org-or-local/samsung-to-kaggle.git trm
cd /workspace/trm
pip install einops tqdm coolname pydantic argdantic omegaconf hydra-core packaging numba triton
pip install --pre --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
export TORCH_CUDA_ARCH_LIST=9.0
export FORCE_CUDA=1
pip install --no-cache-dir --no-build-isolation adam-atan2 || true
export WANDB_MODE=disabled
export WANDB_DISABLED=true
cd /workspace/trm/trm_repo
python -m dataset.build_arc_dataset \
  --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept \
  --test-set-name evaluation2
DISABLE_COMPILE=1 torchrun --nproc-per-node 4 --rdzv_backend=c10d --rdzv_endpoint=localhost:0 pretrain.py \
  arch=trm data_paths="[/workspace/data/arc2concept-aug-1000]" \
  arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
  +run_name=pretrain_att_arc2concept ema=True \
  +checkpoint_path=/workspace/checkpoints/trm_arc2_run1
```

> Replace repo URL, tune batch size and cycles for your GPUs, and consider adding `tmux` to detach the training.

---

## 14) After Training: Package for Kaggle

- Copy the best checkpoint to `kaggle_trm_weights/weights/model.pt`.
- Write `kaggle_trm_weights/weights/config.json` to match training config (hidden_size/heads/L/H cycles/seq_len/vocab/precision/etc.).
- Publish `kaggle_trm_code/` as `seconds0/trm-arc2-code-v2` and `kaggle_trm_weights/` as `seconds0/trm-arc2-weights-v1`.
- Attach both to the kernel and run.

---

If you want a tailored command bundle for a specific provider/region or a different GPU count, let me know your constraints and I’ll adapt the hyperparameters and provisioning steps.
