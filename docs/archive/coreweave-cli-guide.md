# CoreWeave CLI Management Guide

This guide covers command-line tools and workflows for managing TRM training jobs on CoreWeave.

## Tools Installed

### kubectl (v1.32.2)
Primary CLI for Kubernetes cluster management.

**Install (already installed):**
```bash
brew install kubectl
```

**Verify:**
```bash
kubectl version --client
```

### k9s (v0.50.15)
Terminal UI for Kubernetes - makes monitoring jobs much easier.

**Install (already installed):**
```bash
brew install derailed/k9s/k9s
```

**Verify:**
```bash
k9s version
```

---

## Initial Setup

### 1. Get CoreWeave Access

Once you receive CoreWeave cluster access, they will provide a kubeconfig file.

**Set up kubeconfig:**
```bash
# Option 1: Replace default config
cp ~/Downloads/coreweave-kubeconfig.yaml ~/.kube/config

# Option 2: Merge with existing config
export KUBECONFIG=~/.kube/config:~/Downloads/coreweave-kubeconfig.yaml
kubectl config view --merge --flatten > ~/.kube/config_merged
mv ~/.kube/config_merged ~/.kube/config
chmod 600 ~/.kube/config

# Option 3: Use separate config (recommended for multi-cluster)
export KUBECONFIG=~/.kube/coreweave-config
```

**Add to shell profile** (for persistent config):
```bash
# Add to ~/.zshrc or ~/.bashrc
export KUBECONFIG=~/.kube/coreweave-config
```

### 2. Verify Cluster Access

```bash
# Check cluster info
kubectl cluster-info

# List nodes
kubectl get nodes

# Check current context
kubectl config current-context

# List all contexts
kubectl config get-contexts
```

### 3. Discover H200 Nodes

```bash
# Find H200 nodes
kubectl get nodes --show-labels | grep -i h200

# Get detailed node info
kubectl get nodes -o wide

# Check GPU labels
kubectl get nodes -o json | jq '.items[].metadata.labels | select(. | has("nvidia.com/gpu.product"))'
```

Expected label: `nvidia.com/gpu.product=NVIDIA-H200-SXM5-141GB`

---

## Managing Training Jobs

### Creating a Job

**1. Prepare Job YAML:**
```bash
# Use template from docs/full-training-guide.md Section 3b or 5c
# Save as: jobs/trm-h200-smoke.yaml
```

**2. Apply Job:**
```bash
kubectl apply -f jobs/trm-h200-smoke.yaml
```

**3. Verify Job Created:**
```bash
kubectl get jobs
kubectl describe job trm-arc2-h200-smoke
```

### Monitoring Jobs

**List all jobs:**
```bash
kubectl get jobs
kubectl get jobs -o wide
```

**Check job status:**
```bash
kubectl describe job <job-name>
```

**Watch job progress:**
```bash
kubectl get jobs -w  # Watch mode (Ctrl+C to exit)
```

**Get pod status:**
```bash
# Find pods for a job
kubectl get pods --selector=job-name=<job-name>

# Describe pod
kubectl describe pod <pod-name>
```

### Viewing Logs

**Stream logs (follow):**
```bash
kubectl logs -f job/<job-name>

# Or target specific pod
kubectl logs -f <pod-name>
```

**Get recent logs:**
```bash
kubectl logs --tail=100 job/<job-name>
```

**Get logs since a time:**
```bash
kubectl logs --since=1h job/<job-name>
```

**Get logs from previous run (if crashed):**
```bash
kubectl logs --previous <pod-name>
```

### Job Lifecycle Management

**Delete a job:**
```bash
kubectl delete job <job-name>

# Delete and wait for completion
kubectl delete job <job-name> --wait=true
```

**Delete all jobs in namespace:**
```bash
kubectl delete jobs --all
```

**Stop a running job:**
```bash
# Delete the job (will terminate pod)
kubectl delete job <job-name>

# Force delete if stuck
kubectl delete job <job-name> --grace-period=0 --force
```

---

## Using k9s (Terminal UI)

k9s provides an interactive terminal UI for Kubernetes - much easier than kubectl for monitoring.

### Launch k9s

```bash
k9s
```

### Navigation

| Key | Action |
|-----|--------|
| `:jobs` | View all jobs |
| `:pods` | View all pods |
| `:nodes` | View cluster nodes |
| `:` | Command mode (type resource name) |
| `/` | Filter/search |
| `?` | Help menu |
| `l` | View logs (when pod selected) |
| `d` | Describe resource |
| `e` | Edit resource |
| `ctrl+d` | Delete resource |
| `q` | Quit/go back |

### Common Workflows in k9s

**Monitor training job:**
1. Launch `k9s`
2. Type `:jobs` and press Enter
3. Navigate to your job with arrow keys
4. Press `l` to view logs
5. Press `Shift+F` to follow logs

**Check pod resource usage:**
1. Type `:pods`
2. Navigate to pod
3. Press `d` to describe (shows resource usage)

**Delete stuck job:**
1. Type `:jobs`
2. Navigate to job
3. Press `Ctrl+D` to delete
4. Confirm with `y`

---

## Common Tasks

### Smoke Test Workflow

**1. Create job directory:**
```bash
mkdir -p jobs
```

**2. Create smoke test job:**
```bash
cat > jobs/trm-h200-smoke.yaml << 'EOF'
# Copy YAML from docs/full-training-guide.md Section 5c (CoreWeave H200 Smoke)
EOF
```

**3. Apply and monitor:**
```bash
# Apply job
kubectl apply -f jobs/trm-h200-smoke.yaml

# Watch in real-time with k9s
k9s

# Or follow logs with kubectl
kubectl logs -f job/trm-arc2-h200-smoke
```

**4. Check results:**
```bash
# Get job status
kubectl get job trm-arc2-h200-smoke

# Check if completed successfully
kubectl get job trm-arc2-h200-smoke -o jsonpath='{.status.succeeded}'

# Get completion time
kubectl get job trm-arc2-h200-smoke -o jsonpath='{.status.completionTime}'
```

**5. Cleanup:**
```bash
kubectl delete job trm-arc2-h200-smoke
```

### Full Training Run Workflow

**1. Create production job:**
```bash
cat > jobs/trm-h200-full.yaml << 'EOF'
# Copy YAML from docs/full-training-guide.md Section 3b
# Adjust:
# - activeDeadlineSeconds: 259200  # 3 days
# - Remove --num-aug 100 (use default 1000)
# - Set appropriate checkpoint path
EOF
```

**2. Apply job:**
```bash
kubectl apply -f jobs/trm-h200-full.yaml
```

**3. Monitor progress:**
```bash
# Launch k9s for interactive monitoring
k9s

# Or periodically check logs
kubectl logs --tail=50 job/trm-h200-full

# Check resource usage
kubectl top pod -l job-name=trm-h200-full  # Requires metrics-server
```

**4. Download checkpoints** (while job is running):
```bash
# Get pod name
POD=$(kubectl get pods -l job-name=trm-h200-full -o jsonpath='{.items[0].metadata.name}')

# Copy checkpoint from pod to local
kubectl cp $POD:/workspace/checkpoints/trm_h200_run1/step_10000 ./checkpoints/step_10000
```

### Troubleshooting

**Job won't start (Pending):**
```bash
# Check events
kubectl describe job <job-name>

# Check pod events
kubectl get pods -l job-name=<job-name>
kubectl describe pod <pod-name>

# Common issues:
# - Node selector mismatch (wrong GPU label)
# - Insufficient resources
# - Image pull errors
```

**Job failed:**
```bash
# Get failure reason
kubectl get job <job-name> -o jsonpath='{.status.conditions[?(@.type=="Failed")].message}'

# Check pod logs
kubectl logs <pod-name> --previous  # If pod restarted

# Get pod failure reason
kubectl get pod <pod-name> -o jsonpath='{.status.containerStatuses[0].state.terminated.reason}'
```

**Out of memory:**
```bash
# Check pod status
kubectl describe pod <pod-name> | grep -A 10 "Last State"

# Look for: Reason: OOMKilled

# Solution: Increase memory limits in Job spec
resources:
  limits:
    memory: 256Gi  # Increase from 128Gi
```

**Dataset build failed:**
```bash
# Check logs for dataset build phase
kubectl logs <pod-name> | grep -A 20 "Building ARC-AGI-2 dataset"

# Look for permission errors or missing files
# Solution: Verify /workspace permissions in Job spec
```

---

## Cost Monitoring

### Track Job Runtime

```bash
# Get job start time
kubectl get job <job-name> -o jsonpath='{.status.startTime}'

# Get current time
date -u +"%Y-%m-%dT%H:%M:%SZ"

# Calculate cost manually:
# Duration = current_time - start_time
# Cost = duration_hours * hourly_rate

# For H200: hourly_rate ≈ $68.80 / 8 GPUs (if using 4 GPUs: ~$34.40/hr)
```

### Auto-Cleanup Configuration

Jobs with `ttlSecondsAfterFinished` auto-delete after completion:

```yaml
spec:
  ttlSecondsAfterFinished: 3600  # Delete 1hr after completion
  activeDeadlineSeconds: 259200  # Force terminate after 3 days
```

**Check job age:**
```bash
kubectl get jobs -o custom-columns=NAME:.metadata.name,AGE:.metadata.creationTimestamp
```

---

## Quick Reference

### Essential Commands

```bash
# Cluster access
kubectl cluster-info
kubectl get nodes

# Jobs
kubectl get jobs
kubectl apply -f <job.yaml>
kubectl delete job <name>
kubectl logs -f job/<name>

# Pods
kubectl get pods
kubectl describe pod <name>
kubectl logs <pod-name>
kubectl exec -it <pod-name> -- bash

# Monitoring
k9s                          # Interactive UI
kubectl top nodes            # Node resource usage
kubectl top pods             # Pod resource usage

# Cleanup
kubectl delete job <name>
kubectl delete jobs --all
```

### Job YAML Template

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: trm-h200-training
spec:
  activeDeadlineSeconds: 259200  # 3 days
  ttlSecondsAfterFinished: 3600   # Auto-cleanup
  backoffLimit: 0                 # Don't retry on failure
  template:
    spec:
      restartPolicy: Never
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB
      containers:
      - name: trainer
        image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
        command: ["bash", "-lc"]
        args:
          - |
            # Setup and training commands here
        resources:
          limits:
            nvidia.com/gpu: 4
            cpu: "16"
            memory: 128Gi
```

---

## Next Steps

1. **Wait for CoreWeave kubeconfig** from your contact
2. **Set up kubectl context** (see Initial Setup section)
3. **Verify cluster access** with `kubectl get nodes`
4. **Run smoke test** (see Smoke Test Workflow section)
5. **Launch full training** once smoke test passes

---

## Resources

- kubectl cheat sheet: https://kubernetes.io/docs/reference/kubectl/cheatsheet/
- k9s documentation: https://k9scli.io/
- CoreWeave docs: https://docs.coreweave.com/
- Full training guide: `docs/full-training-guide.md`
