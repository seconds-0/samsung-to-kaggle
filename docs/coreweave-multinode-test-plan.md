# Multi-Node TRM on CoreWeave: Test Plan (2×8 H200 = 16 GPUs)

This plan validates the 2-node, 16-GPU (8 per node) setup using Jobs + Service rendezvous (torchrun with `c10d`). It covers a spin-up NCCL test, a 30‑minute smoke training, and preparation for a multi‑day production run.

## Prerequisites

- kubectl access to the CoreWeave cluster; current context set.
- Two nodes available with `nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB`.
- Manifests in this repo:
  - `jobs/test-nccl-16gpu.yaml` (Service + master/worker Jobs)
  - `jobs/trm-smoke-test-coreweave.yaml` (Service + master/worker Jobs)
  - `jobs/trm-production-16gpu.yaml` (Service + master/worker Jobs)
  - `jobs/trm-pvc.yaml` (PVC for persistence)
- Container image: `pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel`.
- W&B access (`WANDB_API_KEY` provided to pods). Worker pods set `WANDB_DISABLED=true` so only global rank 0 (master) logs.

Notes:

- Rendezvous endpoint is provided by a ClusterIP Service; master pod listens on `:29500`.
- Checkpoints persist on the master only (PVC mounted at `/workspace`).
- Dataset is small; both pods build it locally at `/workspace/data/arc2concept-aug-1000`.
- Robust NCCL defaults: `NCCL_ASYNC_ERROR_HANDLING=1` enabled; `NCCL_DEBUG` set to `INFO` for tests and `WARN` during training.

---

## 1) Spin-Up Test (NCCL 16-GPU)

Goal: Verify 2×8 GPU multi-node rendezvous and NCCL across 16 ranks.

Apply manifests:

```bash
kubectl apply -f jobs/test-nccl-16gpu.yaml
```

Verify scheduling and node spread:

```bash
kubectl get pods -l app=nccl-16gpu -o wide
kubectl get pods -l app=nccl-16gpu -w
```

Check logs:

```bash
kubectl logs -f job/test-nccl-16gpu-master
kubectl logs -f job/test-nccl-16gpu-worker
```

Validate rendezvous and NCCL:

- Logs show torchrun with `--nnodes=2 --nproc-per-node=8`, world size `16`.
- All-reduce sums match expected; logs print `✅ PASS`.
- No NCCL WARN/ERROR lines.

Cleanup (optional):

```bash
kubectl delete job test-nccl-16gpu-master test-nccl-16gpu-worker
```

Acceptance criteria:

- Both pods scheduled (one per node), each detects 8 GPUs.
- 16 ranks initialized; all-reduce passes on all ranks.

---

## 2) 30‑Minute Smoke Test (Training + Checkpointing + Monitoring)

Goal: Validate end-to-end training config, W&B logging, Grafana metrics, and checkpointing to PVC within ~30 minutes.

Create PVC (once):

```bash
kubectl apply -f jobs/trm-pvc.yaml
```

Apply smoke manifests:

```bash
kubectl apply -f jobs/trm-smoke-test-coreweave.yaml
```

Watch scheduling and readiness:

```bash
kubectl get pods -l app=trm-smoke -o wide -w
```

Confirm dataset build (both pods):

```bash
kubectl logs -f job/trm-smoke-master | rg "dataset.json|Building ARC-AGI-2"
kubectl logs -f job/trm-smoke-worker | rg "dataset.json|Building ARC-AGI-2"
```

Confirm torchrun config and rendezvous:

- Logs include `--nnodes=2 --nproc-per-node=8 --rdzv_backend=c10d` and `rdzv_endpoint=trm-smoke-master:29500`.
- Both pods join; no timeouts or hangs.

Training progress checks:

- Master logs show early loss and decreasing trend within first few hundred steps.
- Worker logs run steadily (no OOM, no repeated retries).

W&B logging:

- Project: `trm-arc2-smoke-coreweave`.
- Validate a single primary run (rank 0). Worker pods export `WANDB_DISABLED=true` to prevent accidental logging from non‑zero ranks.

Grafana monitoring:

- GPU utilization near 90–100% on both nodes.
- Stable VRAM usage; no memory throttling.
- Network/interconnect metrics healthy.

Checkpointing validation:

```bash
# Expect at least one step_* file by ~T+30m
kubectl exec -it job/trm-smoke-master -- ls -lh /workspace/checkpoints/smoke_test/
```

If no checkpoint by ~T+20m, rerun smoke with earlier eval:

- Add Hydra overrides to both master/worker commands:
  - `checkpoint_every_eval=True eval_interval=200`

Abort criteria (fail fast):

- NCCL errors or rendezvous timeouts.
- OOM or repeated restarts.
- Either node showing near-zero GPU utilization by T+10m.

Cleanup (optional):

```bash
kubectl delete job trm-smoke-master trm-smoke-worker
```

Acceptance criteria:

- Dataset present on both pods (`train/test/dataset.json`).
- W&B logs visible; metrics consistent from rank 0.
- At least one checkpoint file under `/workspace/checkpoints/smoke_test` on the PVC.

---

## 3) Prepare for Long Run (72h Production)

Pre-flight checks:

- PVC capacity: Ensure `trm-workspace-pvc` has enough space (estimate: checkpoint size × save frequency × 72h).
- RDZV uniqueness: Keep distinct `RDZV_ID` (e.g., `trm-production-16gpu`).
- Dataset: Present at `/workspace/data/arc2concept-aug-1000` on both pods.
- Image stability: Prefer a prebuilt image with deps baked in for multi-day runs.

Resume validation (optional but recommended):

- Use a smoke checkpoint to test resume before the 72h run:

  ```bash
  # Add to both master/worker torchrun args
  +load_checkpoint=/workspace/checkpoints/smoke_test/step_<N>
  ```

- Logs should show: `Loading checkpoint ...` and training proceeds.

Checkpoint cadence:

- Ensure periodic saving for fault tolerance:
  - Add `checkpoint_every_eval=True` and set `eval_interval` so a checkpoint is written every 30–60 minutes.

Start production:

```bash
kubectl apply -f jobs/trm-production-16gpu.yaml
kubectl get pods -l app=trm-production -w
```

Monitor and gates:

- Logs: world size 16, W&B project `trm-arc2-production`, periodic checkpoints.
- Grafana: sustained GPU utilization (~100%), stable memory.
- Files: checkpoints accruing under `/workspace/checkpoints/production/` (PVC).

Rollback/fallback:

- Stop multi-node run:

  ```bash
  kubectl delete job trm-production-master trm-production-worker
  ```

- Remove Services if idle (Jobs TTL doesn’t delete Services):

  ```bash
  kubectl delete svc trm-smoke-master trm-production-master nccl-16gpu-master
  ```

- Single-node fallback to regain velocity:

  ```bash
  kubectl apply -f jobs/test-nccl-8gpu.yaml
  kubectl apply -f jobs/trm-h200-smoke.yaml   # or trm-h200-full.yaml
  ```

Acceptance criteria:

- Stable 72h run with regular checkpoints and W&B metrics.
- Grafana shows both nodes fully utilized; no recurring errors.

---

## Reference

- `jobs/test-nccl-16gpu.yaml`: Multi-node NCCL validation.
- `jobs/trm-smoke-test-coreweave.yaml`: 1‑hour smoke (Service + master/worker).
- `jobs/trm-production-16gpu.yaml`: 72‑hour production (Service + master/worker).
- `jobs/trm-pvc.yaml`: PVC for persistence (mounted on master at `/workspace`).
