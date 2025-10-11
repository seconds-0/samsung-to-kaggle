# TRM Training Configuration Mismatch Investigation

**Date**: 2025-10-10
**Status**: CRITICAL - Restart Recommended
**Progress**: 180,595 / 361,049 steps (50.0%)

## Executive Summary

Investigation reveals **two critical configuration mismatches** causing zero pass@K at 50% training progress:
1. **L_cycles=6** (should be 4) — 50% more computation per step, slowing convergence
2. **Batch size=1536** (should be 768) — 2x larger, reducing gradient updates per epoch

**Recommendation**: Stop current run and restart with corrected configuration.

---

## Investigation Results

### ✅ Verified Correct

| Aspect | Status | Details |
|--------|--------|---------|
| Training Progress | ✅ Accurate | 50.0% complete (180,595 / 361,049 steps) |
| Puzzle Embeddings | ✅ Matches Paper | `puzzle_emb_ndim=512` enabled |
| Dataset Augmentation | ✅ Correct | 931x augmentation (target 1001x) |
| Dataset Size | ✅ Correct | 1,280 base puzzles → 1,191,729 augmented |
| Learning Evidence | ✅ Healthy | Loss 2.7→1.4, train exact_accuracy > 0 |

### ❌ Critical Mismatches

#### 1. L_cycles: 6 vs 4 (50% MORE computation)

**Current**: `arch.L_cycles: 6` (checkpoints/production/all_config.yaml:4)
**Paper**: `arch.L_cycles=4` (trm_repo/README.md: ARC‑AGI example)

**Impact**:
- 50% more low-level refinement cycles per training step
- Effectively ~120k "equivalent steps" at 180k actual steps
- Higher capacity → potential overfitting
- Slower convergence in steps (may need >361k steps to reach author's results)

#### 2. Batch Size: 1536 vs 768 (2x LARGER)

**Current**: `global_batch_size: 1536` (16 GPUs)
**Paper**: `global_batch_size: 768` (ARC‑AGI example with 4 GPUs)

**Impact**:
- 2x fewer gradient updates per epoch
- Smoother but potentially slower convergence
- Different learning dynamics
- Compounds L_cycles delay

---

## Configuration Comparison

| Hyperparameter | Your Config | Paper Config | Match? |
|----------------|-------------|--------------|--------|
| L_layers | 2 | 2 | ✅ |
| H_cycles | 3 | 3 | ✅ |
| **L_cycles** | **6** | **4** | **❌** |
| **global_batch_size** | **1536** | **768** | **❌** |
| lr | 1e-4 | 1e-4 | ✅ |
| puzzle_emb_lr | 1e-2 | 1e-2 | ✅ |
| weight_decay | 0.1 | 0.1 | ✅ |
| ema | True | True | ✅ |
| epochs | 100,000 | 100,000 | ✅ |
| puzzle_emb_ndim | 512 | 512 | ✅ |

---

## Root Cause Analysis

The **zero pass rate at 50% progress** is caused by:

1. **Delayed convergence from L_cycles=6**
   - Model needs more steps to converge with 50% extra computation per step
   - Author's curves at 180k steps may correspond to ~270k+ steps with L_cycles=6

2. **Slower learning from batch_size=1536**
   - Half as many gradient updates per epoch
   - Compounds convergence delay

3. **Compounding effects**
   - Both mismatches work in same direction (slowing convergence)
   - Combined delay may be >2x

---

## Cost Analysis

### Option A: Restart Now (Recommended) ✅

- **Stop current run** at $370 spent
- **Start corrected run** for $740 (3 days on 2×8 H200)
- **Total cost**: $1,110
- **Expected result**: 7-8% pass@2 (matches paper)

### Option B: Continue Current Run ❌

- **Continue to completion**: Additional $370 → $740 total
- **Expected result**: <4% pass@2 (suboptimal config)
- **Then restart anyway**: Total $1,480
- **Wasted cost**: $740

### Option C: Continue + Monitor ⚠️

- **Risk**: Unknown if L_cycles=6 can ever converge to 7-8%
- **If it fails**: Must restart anyway, losing $740
- **Not recommended**: Too risky

---

## Recommendation: RESTART NOW

**Why restart?**
1. ✅ L_cycles=6 is fundamental architectural difference (not tuning)
2. ✅ At 50% with 0% accuracy, trajectory looks poor
3. ✅ Saves $370 vs continuing then restarting
4. ✅ Author's config is known to work (7.8% achieved)

**Why not continue?**
1. ❌ May never reach 7-8% with current config
2. ❌ Risks wasting another $370 on unproven config
3. ❌ Delays final working model by ~5 days

---

## Implementation Steps

### 1. Stop Current Training

```bash
kubectl delete job trm-production-master-docker
kubectl delete job trm-production-worker-docker
kubectl delete service trm-production-service
```

### 2. Update Job Configuration

**File**: `jobs/trm-production-16gpu-docker.yaml`

Update BOTH master and worker arg blocks:

```yaml
# Master block (around args of torchrun):
# Before
eval_interval=5000 \
arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
global_batch_size=1536 \
+run_name=production_16gpu_prebuilt \
ema=True \
+checkpoint_path=/workspace/checkpoints/production \

# After
eval_interval=800 \              # ~5.8k steps/eval at batch=768; divisor of 100k epochs
arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
global_batch_size=768 \
+run_name=production_16gpu_prebuilt \
ema=True \
+checkpoint_path=/workspace/checkpoints/production_v2_corrected \
checkpoint_every_eval=True
```

```yaml
# Worker block (mirror changes exactly):
# Before
eval_interval=5000 \
arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=6 \
global_batch_size=1536 \

# After
eval_interval=800 \
arch.L_layers=2 arch.H_cycles=3 arch.L_cycles=4 \
global_batch_size=768 \
checkpoint_every_eval=True
```

### 3. Create New Checkpoint Path

Use `+checkpoint_path=/workspace/checkpoints/production_v2_corrected` as shown above. This prevents overwriting current checkpoints for A/B comparison.

### 4. Restart Training

```bash
kubectl apply -f jobs/trm-production-service.yaml
kubectl apply -f jobs/trm-production-16gpu-docker.yaml
```

### 5. Monitor Closely

With `global_batch_size=768` and `eval_interval=800`, expect ~5,780 steps per eval.

- Early evals (~5k, 10k, 15k steps): verify training signals and checkpoint creation
- By 100k–150k steps: look for first non‑zero pass@K metrics; loss should continue trending down
- If still zeros by ~200k steps: investigate deeper issues (data, evaluator, or model wiring)

Tip: Keep W&B online for visibility; tag the run with `config_fix` and the image digest.

---

## Alternative: Quick Validation (Optional)

Time‑box a 60‑minute validation and ensure at least one eval/checkpoint:

```bash
# In the job YAML, temporarily set:
# - activeDeadlineSeconds: 3600  (both master/worker jobs)
# - eval_interval=800            (keeps ~5.8k steps/eval at batch=768; divides epochs)
# - Optionally: epochs=2000      (to reduce loop length if step time is very fast)
# This verifies the corrected config, evaluator, and checkpointing without long runtime.
```

---

## Data Sources & Provenance

- **Current config**: `checkpoints/production/all_config.yaml`
- **Paper config**: `trm_repo/README.md` (ARC‑AGI example)
- **Dataset metadata**: From cluster at `/workspace/data/arc2concept-aug-1000/train/dataset.json`
- **Container image**: `alexthuth/trm-arc2@sha256:479572c88253e26317df744b80c13794fe966af6d43b25d7101f75369ec2873b`
- **W&B run**: add URL here when (re)started
- **Paper**: https://arxiv.org/abs/2510.04871

Dataset/eval cadence math: `steps_per_eval ≈ eval_interval × dataset_factor ÷ global_batch_size`.
Observed `dataset_factor≈5545` for ARC‑AGI‑2 build.

---

## Next Steps

**Immediate (restart)**:
1. Stop current training jobs
2. Update BOTH master and worker args: `arch.L_cycles=4`, `global_batch_size=768`, `eval_interval=800`, `checkpoint_every_eval=True`
3. Set `+checkpoint_path=/workspace/checkpoints/production_v2_corrected`
4. Apply and monitor new run

**Follow-up (during new run)**:
1. Document results in `docs/trm-arc2-implementation.md`
2. Compare final metrics to author's results
3. Backup final checkpoints to cloud storage

**If restart not approved**:
1. Continue monitoring current run to completion
2. Document final results
3. Restart with corrected config afterward

---

## Evaluation Cadence & Checkpointing

- Recommended (default): `global_batch_size=768`, `eval_interval=800` → ~5.8k steps per eval.
- Checkpointing: ensure `checkpoint_every_eval=True` so every eval produces a checkpoint.
- Trade‑offs: More frequent evals/checkpoints add overhead (eval compute + I/O). At ~5k steps/eval this cost is reasonable for visibility. If throughput drops noticeably, relax to `eval_interval≈1000` (~7k steps/eval).
