# CoreWeave Web Console Deployment Guide

## Problem: kubectl Access Limited

The provided kubeconfig has restricted RBAC permissions that prevent:
- Deploying jobs via `kubectl apply`
- Viewing pod logs via `kubectl logs`
- Accessing most Kubernetes API resources

**Solution**: Use the CoreWeave Cloud Console web interface instead.

## Accessing CoreWeave Services

### 1. CoreWeave Cloud Console
- **URL**: https://console.coreweave.com/
- **Login**: Use your CoreWeave account credentials
- **Features**: Deploy resources, manage node pools, view job status

### 2. Grafana Monitoring
- **URL**: https://cks-grafana.coreweave.com/
- **Training Jobs Dashboard**: https://cks-grafana.coreweave.com/d/k8s-training-jobs/kubernetes-training-jobs
- **Access**: Must be in `admin`, `metrics`, or `write` groups
- **Login**: Click "Grafana" in the left menu of Cloud Console

## Deploying Training Jobs via Web Console

### Method 1: Upload YAML Files

1. **Navigate to Console**: https://console.coreweave.com/
2. **Access Kubernetes Resources**: Look for "Workloads" or "Jobs" section
3. **Create Job**:
   - Click "Create" or "Upload YAML"
   - Paste contents of your job YAML (e.g., `jobs/test-nccl-8gpu.yaml`)
   - Click "Submit" or "Deploy"

### Method 2: kubectl with Different Credentials

If you have access to a more permissive kubeconfig:
1. Request elevated RBAC permissions from CoreWeave support
2. Or use the CoreWeave CLI tools (if available)

## Monitoring Training Jobs

### Grafana Metrics Available

Navigate to the Training Jobs dashboard to view:

**GPU Metrics:**
- Active GPUs
- GPU core utilization (%)
- GPU temperatures
- VRAM usage
- Tensor Core utilization
- GPU power consumption

**Performance Metrics:**
- Job efficiency
- Current FP8 FLOPS
- InfiniBand network bandwidth
- Storage I/O (local and NFS)
- Node and pod readiness

### Weights & Biases (W&B)

Our training jobs include W&B integration for experiment tracking:
- **Project**: `trm-arc2-smoke-coreweave` (smoke test) or `trm-arc2-coreweave` (full run)
- **Dashboard**: https://wandb.ai/ (login with your W&B account)
- **Metrics**: Loss curves, learning rate, checkpoint saves, training speed

## Job Files Ready to Deploy

All job YAML files are in `/Users/alexanderhuth/samsung-to-kaggle/jobs/`:

1. **`test-gpu-basic.yaml`** - ✅ Completed (7 seconds, 1-GPU)
   - Basic GPU detection test
   - Status: Successfully verified cluster has GPU access

2. **`test-nccl-8gpu.yaml`** - Ready to deploy
   - 8-GPU NCCL distributed communication test
   - Verifies multi-GPU training works
   - Resources: 8 GPUs, 32 CPU, 256GB RAM
   - Duration: ~5-10 minutes

3. **`trm-smoke-test.yaml`** - Ready to deploy
   - 4-GPU smoke test (30-min training)
   - Full pipeline: dependencies → dataset build → training
   - Resources: 4 GPUs, 32 CPU, 256GB RAM
   - Duration: ~1 hour total (includes setup)
   - Auto-cleanup after 1 hour completion

## Next Steps

1. **Access Grafana**: Log into https://console.coreweave.com/ and click "Grafana"
2. **Deploy 8-GPU Test**: Upload `test-nccl-8gpu.yaml` via web console
3. **Monitor in Grafana**: Watch GPU metrics at the Training Jobs dashboard
4. **Verify Test Success**: Check job completion status in console
5. **Deploy Smoke Test**: If 8-GPU test succeeds, deploy `trm-smoke-test.yaml`
6. **Monitor W&B**: Watch training progress at https://wandb.ai/

## Troubleshooting

### Can't deploy jobs via kubectl
- **Solution**: Use web console instead (see Method 1 above)
- **Root cause**: Token has limited RBAC permissions

### Can't view pod logs via kubectl
- **Solution**: Use Grafana for metrics and W&B for training logs
- **Alternative**: Check logs in web console (if available)

### Can't access Grafana
- **Check**: You must be in `admin`, `metrics`, or `write` groups
- **Contact**: CoreWeave support to request access

## Reference

- CoreWeave Managed Grafana: https://docs.coreweave.com/docs/observability/managed-grafana
- Training Jobs Dashboard: https://docs.coreweave.com/docs/observability/managed-grafana/kubernetes/training-jobs
- Cloud Console: https://console.coreweave.com/
