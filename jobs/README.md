# Kubernetes Job YAML files

Store training job definitions here for CoreWeave H200 cluster.

## Available Job Templates

- `trm-smoke-1gpu.yaml` – single-GPU smoke (inline setup)
- `trm-smoke-1gpu-docker.yaml` – single-GPU smoke (prebuilt image)
- `trm-smoke-test.yaml` – single-node smoke (inline setup; 4 GPUs)
- `trm-smoke-test-docker.yaml` – single-node smoke (prebuilt image; 4 GPUs)
- `trm-smoke-test-coreweave.yaml` – multi-node smoke (inline setup; 2×8 GPUs)
- `trm-smoke-test-coreweave-docker.yaml` – multi-node smoke (prebuilt image; 2×8 GPUs)
- `trm-production-16gpu.yaml` – multi-node production (inline setup; 2×8 GPUs)
- `trm-production-16gpu-docker.yaml` – multi-node production (prebuilt image; 2×8 GPUs)
- `trm-pvc.yaml` – PVC for long-running jobs

## Before Using

1. **Prebuilt image (recommended)**
   - GitHub Actions workflow `.github/workflows/build-image.yml` builds and pushes `ghcr.io/<org>/trm-train` for linux/amd64.
   - Set the image in Docker job files to your tag/digest:
     ```yaml
     image: ghcr.io/<org>/trm-train:sha-<shortsha>
     # or pin by digest:
     # image: ghcr.io/<org>/trm-train@sha256:<digest>
     ```
   - These jobs skip apt/pip installs and repo clones.

2. **Inline setup (fallback)**
   - If the cluster cannot pull from your registry, use the non-docker variants. They perform dependency installation and clone at runtime (longer startup).

3. **Verify H200 node selector** matches your cluster:
   ```bash
   kubectl get nodes --show-labels | grep -i h200
   ```
   Update if needed:
   ```yaml
   nodeSelector:
     nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB
   ```

4. **For long runs:** Create PVC first, then uncomment volumes section in long-run job files

## Monitoring

```bash
# Watch jobs
kubectl get jobs -w

# Follow logs
kubectl logs -f job/<job-name>

# Interactive UI
k9s

# Check pod status
kubectl describe pod <pod-name>
```

See docs/coreweave-cli-guide.md for complete CLI reference.
