# Ablation Test Guide: puzzle_emb_ndim=0

**Created**: 2025-10-11
**Purpose**: Test if puzzle embeddings (`puzzle_emb_ndim=512`) are causing training failure
**Cost**: ~$9 (1 hour, 16×H200 GPUs)

## Background

The production_v2_corrected run showed 0% ARC performance with training collapse after ~$500 spent. Key configuration included `puzzle_emb_ndim=512` (puzzle embeddings enabled).

This ablation test removes puzzle embeddings to isolate whether they are causing the optimization failure.

## Configuration Changes

### Production V2 (Failed)
```yaml
arch:
  puzzle_emb_ndim: 512  # Enabled
  puzzle_emb_len: 16
  L_cycles: 4
  H_cycles: 3
global_batch_size: 768
```

### Ablation Test
```yaml
arch:
  puzzle_emb_ndim: 0    # ← DISABLED
  puzzle_emb_len: 0     # ← DISABLED
  L_cycles: 4           # Same
  H_cycles: 3           # Same
global_batch_size: 768  # Same
eval_interval: 200      # More frequent for smoke test
```

## Expected Outcomes

### If puzzle embeddings are the problem:
- ✅ train/exact_accuracy should remain >0% (not collapse)
- ✅ ARC pass@K should show >0% at some eval (even 0.01% is progress)
- ✅ Halting steps should vary (not always 16)

### If broader config issue:
- ❌ Still 0% ARC performance
- ❌ Training collapse may still occur
- ➡️ Eliminates puzzle embeddings as root cause, need to investigate other factors

## Running the Ablation Test

### 1. Deploy to Cluster

```bash
# Apply the ablation test job
kubectl apply -f jobs/trm-ablation-no-puzzle-emb.yaml

# Verify jobs are created
kubectl get jobs -l app=trm-ablation
# Expected: trm-ablation-master, trm-ablation-worker

# Check service
kubectl get svc trm-ablation-master
```

### 2. Monitor Training

```bash
# Watch master pod logs (real-time)
kubectl logs -f job/trm-ablation-master

# Watch worker pod logs
kubectl logs -f job/trm-ablation-worker

# Check pod status
kubectl get pods -l app=trm-ablation

# Alternative: Use k9s for interactive monitoring
k9s
# Press :jobs then select trm-ablation-master and press 'l' for logs
```

### 3. Check W&B Dashboard

After training starts (~15 minutes for setup + dataset build):

1. Look for run at https://wandb.ai/your-username/trm-ablation-no-puzzle-emb
2. Key metrics to watch:
   - `train/exact_accuracy`: Should stay >0%, not collapse
   - `ARC/pass@1` through `ARC/pass@100`: Looking for any >0%
   - `train/lm_loss`: Should decrease steadily
   - `train/q_halt_accuracy`: Should be ~0.9-1.0

### 4. Evaluate Results (After 1 Hour)

```bash
# Get final logs from master
kubectl logs job/trm-ablation-master | tail -200 > ablation_results.log

# Look for ARC metrics
grep "ARC/pass" ablation_results.log

# Check if checkpoints were saved
kubectl exec $(kubectl get pods -l app=trm-ablation,role=master -o name | head -1) -- \
  ls -lh /workspace/checkpoints/ablation_no_puzzle_emb/
```

### 5. Cleanup (After Test Completes)

```bash
# Jobs auto-delete after 1 hour (ttlSecondsAfterFinished)
# To manually delete:
kubectl delete job trm-ablation-master trm-ablation-worker
kubectl delete svc trm-ablation-master

# Checkpoints remain on PVC for later analysis
```

## Interpreting Results

### Success Indicators
- Any non-zero ARC pass@K (even 0.01%)
- train/exact_accuracy stays above 10-20%
- Halting steps vary (not stuck at 16)
- Loss decreases smoothly

### Failure Indicators
- All ARC pass@K remain 0%
- train/exact_accuracy collapses to near 0%
- All inferences hit max 16 halt steps
- Loss plateaus or diverges

## Next Steps Based on Results

### If Ablation Shows Improvement (>0% ARC):
1. ✅ Puzzle embeddings confirmed as problem
2. Start full 3-day run with puzzle_emb_ndim=0
3. Expected cost: ~$750 (vs $500 wasted on failed run)
4. Modify production YAML: `jobs/trm-production-16gpu-docker.yaml`

### If Ablation Still Shows 0%:
1. ❌ Puzzle embeddings not the root cause
2. Contact paper authors for guidance (high priority)
3. Review other hypotheses:
   - Batch size too large (try 384)
   - Halting mechanism issues
   - L_cycles=4 may need different warmup
   - Dataset issues (though verified correct)
4. Consider trying paper's exact configuration

### If Training Crashes/Fails:
1. Check logs for OOM errors
2. Verify dataset built correctly (2 files)
3. Check NCCL/distributed issues
4. May need to reduce batch_size or eval_interval

## Cost Analysis

### Ablation Test
- Duration: 1 hour (hard limit via activeDeadlineSeconds)
- Cost: ~$9 (16×H200 @ $68/hr ÷ 8 = $8.50/hr)
- Information gain: High (60% chance of identifying root cause)
- Expected value: +$100 (cheap validation)

### If Successful, Full Run
- Duration: ~3 days
- Cost: ~$750
- Success probability: 70% (assuming ablation confirms hypothesis)
- Expected value: +$225 (vs -$237 for continuing failed run)

### If Unsuccessful, Next Steps
- Cost: $0 (contact authors, analyze logs)
- Probability of useful guidance: 70%
- Saves potential $750 on another failed run

## Files

- Job YAML: `jobs/trm-ablation-no-puzzle-emb.yaml`
- Investigation doc: `docs/arc-passk-investigation.md`
- This guide: `docs/ablation-test-guide.md`
- Production config: `/workspace/checkpoints/production_v2_corrected/all_config.yaml`

## Troubleshooting

### Dataset Build Fails
```bash
# Check if dataset already exists on PVC
kubectl exec $(kubectl get pods -l app=trm-ablation,role=master -o name | head -1) -- \
  ls -lh /workspace/data/arc2concept-aug-1000/

# Manually trigger rebuild if needed
kubectl exec -it $(kubectl get pods -l app=trm-ablation,role=master -o name | head -1) -- bash
cd /workspace/trm/trm_repo
python -m dataset.build_arc_dataset --input-file-prefix kaggle/combined/arc-agi \
  --output-dir /workspace/data/arc2concept-aug-1000 \
  --subsets training2 evaluation2 concept --test-set-name evaluation2
```

### Worker Can't Connect to Master
```bash
# Check if service is routing correctly
kubectl get svc trm-ablation-master
kubectl get endpoints trm-ablation-master

# Test connectivity from worker pod
kubectl exec $(kubectl get pods -l app=trm-ablation,role=worker -o name | head -1) -- \
  nc -zv trm-ablation-master 29500
```

### Jobs Stuck in Pending
```bash
# Check if H200 nodes are available
kubectl get nodes -l gpu.nvidia.com/class=H200

# Check resource requests
kubectl describe job trm-ablation-master | grep -A 10 "Resource Requests"

# View pod events
kubectl describe pod $(kubectl get pods -l app=trm-ablation -o name | head -1)
```

## References

- Investigation: `docs/arc-passk-investigation.md`
- Full training guide: `docs/full-training-guide.md`
- Production config: `/workspace/checkpoints/production_v2_corrected/all_config.yaml`
- TRM paper: https://arxiv.org/abs/2510.04871
- TRM repo: https://github.com/SamsungSAILMontreal/TinyRecursiveModels
