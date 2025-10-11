# CoreWeave Multi-Node Distributed Training: Troubleshooting Report

**Date**: 2025-10-08
**Test**: 16-GPU (2×8 H200) NCCL validation with PyTorch torchrun
**Status (initial attempt)**: ❌ FAILED - Rendezvous hangs, worker ranks never join

> Important update and simplifications
>
> - The recommended approach is: Jobs + ClusterIP Service, rendezvous via `--rdzv_backend=c10d` and `--rdzv_endpoint=<service>:29500`, with `--nnodes=2 --nproc-per-node=8 --node_rank={0,1}`.
> - Headless Service and pod IP plumbing are not required. A normal ClusterIP Service is sufficient and simpler.
> - Worker pods should set `WANDB_DISABLED=true` so only rank 0 (master) logs to W&B.
> - Use minimal NCCL env: `NCCL_ASYNC_ERROR_HANDLING=1` and `NCCL_DEBUG=INFO|WARN`.
> - Verify node GPU labels with `kubectl get nodes --show-labels`; on this cluster `nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB` is correct.
>
> See `jobs/test-nccl-16gpu.yaml`, `jobs/trm-smoke-test-coreweave.yaml`, and `jobs/trm-production-16gpu.yaml` for the simplified, robust configuration.

---

## Executive Summary

**Bottom line (for the initial failing attempt)**: TCP connectivity between nodes works and DNS resolution is correct, but the specific headless-Service + pod-IP binding path used here failed to establish a working process group.

**Symptoms**:
- Master pod: 7 out of 8 ranks initialize (ranks 1-7 join, rank 0 missing)
- Worker pod: 0 out of 8 ranks join (stuck with IPv6 DNS warnings)
- Test hangs indefinitely (6+ minutes with no progress)
- No errors in logs (just warnings about deprecated env vars and IPv6)

**What works**: ✅ Single-node 8-GPU NCCL test passes (confirmed working baseline)
**What fails**: ❌ Multi-node 16-GPU NCCL test (2 nodes, 8 GPUs each)

---

## Investigation Timeline

### Attempt 1: Initial Deployment with ClusterIP Service (Re-assessed)

**Config**:
```yaml
apiVersion: v1
kind: Service
metadata:
  name: nccl-16gpu-master
spec:
  clusterIP: <assigned-by-k8s>  # e.g., 10.16.0.87
  selector:
    app: nccl-16gpu
    role: master
  ports:
    - port: 29500
```

**Master torchrun args**:
```bash
--rdzv_endpoint=nccl-16gpu-master:29500
```

**Result (re-assessment)**: Using a ClusterIP Service is valid for c10d rendezvous. Rank 0 will bind to the port; other ranks connect via the Service DNS. Binding specifically to the Service IP is not required. Failures here likely stemmed from other issues (see hypotheses and fixes below).

### Attempt 2: Master Binds to 0.0.0.0 (Note)

**Config**: Changed master to `--rdzv_endpoint=0.0.0.0:29500`

**Result**: ❌ FAILED
**Note**: `0.0.0.0` is only valid for binding, not for connecting. Prefer a Service DNS name for both master and worker `--rdzv_endpoint`.

### Attempt 3: Headless Service + Pod IPs (Not necessary)

**Config**:
```yaml
apiVersion: v1
kind: Service
metadata:
  name: nccl-16gpu-master
spec:
  clusterIP: None  # Headless - DNS returns pod IP directly
  selector:
    app: nccl-16gpu
    role: master
```

**Master script**:
```bash
POD_IP=$(hostname -i)  # Get own pod IP
torchrun --rdzv_endpoint=${POD_IP}:29500 ...
```

**Worker script**:
```bash
MASTER_ADDR=$(getent hosts nccl-16gpu-master | awk '{print $1}')  # Resolve Service DNS
torchrun --rdzv_endpoint=${MASTER_ADDR}:29500 ...
```

**DNS resolution verification**:
```
Master pod IP: 10.0.1.99 (on node gd956ec)
Worker resolves: 10.0.1.99 ✅
Both connect to: 10.0.1.99:29500 ✅
```

**TCP connectivity verification**:
```bash
# From worker pod to master IP:29500
kubectl exec job/test-nccl-16gpu-worker -- python -c \
  "import socket; s = socket.socket(); s.connect(('10.0.1.99', 29500)); print('✅ TCP connection successful')"
# Output: ✅ TCP connection successful
```

**Result**: ❌ FAILED (for this attempt)
**Symptoms**:
- Master: Ranks 1-7 initialize successfully (rank 0 never appears)
- Worker: Stuck in rendezvous loop, spamming IPv6 warnings, no ranks join
- No actual errors in logs (just deprecation warnings and IPv6 lookup failures)

---

## Detailed Logs Analysis

### Master Pod Logs (test-nccl-16gpu-master-rx9gm)

```
=== 16-GPU Multi-Node NCCL Test (MASTER: rank 0) ===
GPU count: 8
Hostname: test-nccl-16gpu-master-rx9gm
IP Address: 10.0.1.99

=== Starting torchrun (master at 10.0.1.99:29500) ===
[Rank 1/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 1 | Device: NVIDIA H200
[Rank 2/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 2 | Device: NVIDIA H200
[Rank 3/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 3 | Device: NVIDIA H200
[Rank 4/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 4 | Device: NVIDIA H200
[Rank 5/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 5 | Device: NVIDIA H200
[Rank 6/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 6 | Device: NVIDIA H200
[Rank 7/16] Host: test-nccl-16gpu-master-rx9gm | Local rank: 7 | Device: NVIDIA H200
```

**Observations**:
- ✅ 7 ranks (1-7) successfully initialized
- ❌ Rank 0 never printed its initialization message
- No further progress after this point

### Worker Pod Logs (test-nccl-16gpu-worker-gchxh)

```
=== 16-GPU Multi-Node NCCL Test (WORKER: rank 1) ===
GPU count: 8
=== Starting torchrun (worker connects to 10.0.1.99:29500) ===

[W1008 22:07:00.106219009 socket.cpp:697] [c10d] The IPv6 network addresses of (test-nccl-16gpu-master-rx9gm, 39127) cannot be retrieved (gai error: -2 - Name or service not known).
[W1008 22:07:00.107746664 socket.cpp:697] [c10d] The IPv6 network addresses of (test-nccl-16gpu-master-rx9gm, 39127) cannot be retrieved (gai error: -2 - Name or service not known).
[... repeats every second ...]
```

**Observations**:
- ✅ Worker resolves master IP correctly (10.0.1.99)
- ❌ No ranks ever initialize on worker
- ⚠️ IPv6 warnings are expected (CoreWeave doesn't support IPv6) and harmless
- ⚠️ Port 39127 suggests c10d opened a different port for peer communication (not 29500)
- Process hung for 6+ minutes with no progress

---

## Root Cause Analysis (What to keep vs. discard)

### What We Know

1. **Network layer works**:
   - DNS resolution: ✅ Headless Service correctly returns master pod IP
   - TCP connectivity: ✅ Worker can connect to master on port 29500
   - Inter-node communication: ✅ Pods on different nodes can reach each other

2. **PyTorch distributed layer fails**:
   - Master ranks 1-7 join, but rank 0 missing (odd - rank 0 should be first)
   - Worker ranks 8-15 never join rendezvous
   - No timeout error (default c10d timeout is 30 minutes, we only waited 6)

### Hypotheses

#### Hypothesis 1: Missing Rank 0 is the Key Issue

**Evidence**:
- torchrun assigns ranks 0-7 to master node (local ranks 0-7 → global ranks 0-7)
- torchrun assigns ranks 8-15 to worker node (local ranks 0-7 → global ranks 8-15)
- Only ranks 1-7 show up on master (rank 0 missing!)

**Implication**: If rank 0 is the rendezvous coordinator and it never starts, other nodes may be unable to join.

**Why might rank 0 fail to start?**
- Port conflict on 29500 (rank 0 binds first?)
- Permission issue with binding to pod IP
- Race condition in torchrun launch sequence

#### Hypothesis 2: c10d Rendezvous Backend Incompatibility

**Evidence**:
- Worker logs show connection attempts to port 39127 (not 29500)
- Suggests c10d spawned additional ports for peer-to-peer communication
- These ports may not be reachable across pods (Kubernetes NetworkPolicy? Firewall?)

**Action**: Check if there are restrictive NetworkPolicies. If present, allow traffic between pods with `app: nccl-16gpu` (see NetPol snippet below). Otherwise, c10d with a ClusterIP Service is a known-good approach.

#### Hypothesis 3: Kubernetes Pod-to-Pod Communication Issues

**Evidence**:
- TCP connection to 29500 works when manually tested
- But torchrun's internal c10d connections may use different ports
- CoreWeave may have network policies or CNI restrictions we're unaware of

#### Hypothesis 4: torchrun/c10d State Machine Bug

**Evidence**:
- Single-node 8-GPU test works perfectly (same torchrun, same c10d backend)
- Multi-node fails with minimal config change (just `--nnodes=2` and second pod)
- Logs show no errors, just silent hang

**Implication**: Potential bug in how c10d handles multi-node rendezvous in Kubernetes environments

---

## Attempted Fixes (Chronological)

### Fix 1: Verify Node Labels ✅

Always verify actual node labels first:

```bash
kubectl get nodes --show-labels | rg -n "gpu|nvidia|H200"
```

On this cluster, `nvidia.com/gpu.product: NVIDIA-H200-SXM5-141GB` is valid. Use what your cluster exposes rather than hard-coding a different key.

### Fix 2: Fixed Init Container Python Syntax ✅

**Issue**: Malformed Python one-liner with extra newlines
**Fix**: Cleaned up to single line in YAML
**Result**: ✅ Init container now works

### Fix 3: Prefer ClusterIP Service ✅

Headless Services are not necessary and add complexity. A standard ClusterIP Service with `selector: {app: nccl-16gpu, role: master}` and port 29500 is sufficient.

### Fix 4: Delete Stale Jobs After Service Change ✅

**Issue**: Jobs retained old Kubernetes env vars (`NCCL_16GPU_MASTER_SERVICE_HOST=10.16.0.87`)
**Fix**: Delete and recreate Jobs to get fresh DNS resolution
**Result**: ✅ Both pods now use correct IP (10.0.1.99)

### Fix 5: ??? (Still Needed)

**Status**: ❌ Test still fails with correct DNS, TCP, and configuration

---

## Next Steps to Try (Simplified and ordered)

### Option 1: Use non-elastic (static) addressing

If needed, run without elastic rendezvous by specifying a concrete master address:

```bash
# Master and worker use the same values
torchrun --nnodes=2 --nproc-per-node=8 --node_rank=<0|1> \
  --master_addr=<MASTER_SERVICE_DNS_OR_IP> --master_port=29500 \
  /tmp/test_dist.py
```

This avoids the c10d rendezvous layer. Trade‑off: less flexibility (requires known address at launch).

### Option 2: Do NOT expose additional ports

No extra Service ports are required for rendezvous. Keep only 29500 for the TCPStore. NCCL peer channels do not traverse the Service.

### Option 3: Use HostNetwork Mode (last resort)

**Rationale**: Bypass Kubernetes networking entirely, use host network stack

**Approach**: Add `hostNetwork: true` to pod spec

**Example**:
```yaml
spec:
  hostNetwork: true
  dnsPolicy: ClusterFirstWithHostNet
  containers:
    - name: nccl-test
      # ... rest of config
```

**Trade-off**:
- ✅ Should fix any pod-to-pod networking issues
- ❌ Pods now compete for node ports (can't run multiple pods per node)
- ❌ Less Kubernetes-native (loses some isolation benefits)

### Option 4: etcd Rendezvous Backend (if organizationally acceptable)

**Rationale**: c10d might have Kubernetes-specific bugs; etcd is battle-tested for distributed coordination

**Approach**: Deploy etcd sidecar and use `--rdzv-backend=etcd`

**Example**:
```bash
torchrun --nnodes=2 --nproc-per-node=8 \
  --rdzv-backend=etcd \
  --rdzv-endpoint=localhost:2379 \
  /tmp/test_dist.py
```

**Trade-off**: More complex setup (etcd StatefulSet + Service)

### Option 5: Check CoreWeave NetworkPolicy

**Rationale**: CoreWeave may have default NetworkPolicies blocking pod-to-pod traffic

**Approach**:
```bash
kubectl get networkpolicies --all-namespaces
kubectl describe networkpolicy <policy-name>
```

If restrictive policies found, create allow rule:
```yaml
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: allow-nccl-pods
spec:
  podSelector:
    matchLabels:
      app: nccl-16gpu
  policyTypes:
  - Ingress
  - Egress
  ingress:
  - from:
    - podSelector:
        matchLabels:
          app: nccl-16gpu
  egress:
  - to:
    - podSelector:
        matchLabels:
          app: nccl-16gpu
```

### Option 6: Turn on detailed debug, shorten timeouts

**Rationale**: Current logs show warnings but no actual NCCL initialization. More verbose logging might reveal the issue.

**Approach**:
- Set `NCCL_DEBUG=INFO` (tests) or `WARN` (training), and also `TORCH_DISTRIBUTED_DEBUG=DETAIL` temporarily.
- Consider reducing rendezvous timeout to fail fast (e.g., `--rdzv_timeout=300` if available in your torchrun version).

**What to look for**:
- `NCCL INFO Bootstrap`
- `NCCL INFO Channel`
- Any NCCL errors about network interfaces or IB/RoCE

### Option 7: Fall Back to Single-Node Training

**Rationale**: Single-node 8-GPU works, so use that for smoke test and production

**Approach**: Update test plan to use 1×8 GPU instead of 2×8

**Trade-off**:
- ✅ Known working configuration
- ❌ Half the training throughput
- ❌ Can't test 16-GPU setup before production run

---

## Recommended Action Plan (Updated)

**Immediate (T+0 hours)**:
1. Prefer standard c10d rendezvous with a ClusterIP Service (`--rdzv_endpoint=<service>:29500`) as in the updated manifests.
2. If issues persist, enable detailed debug (`TORCH_DISTRIBUTED_DEBUG=DETAIL`) and verify no NetworkPolicies block pod‑to‑pod traffic.
3. If needed, try non‑elastic (static) addressing via `--master_addr/--master_port`.
4. As a last resort, test `hostNetwork: true` on both pods.

**Short-term (T+24 hours)**:
3. Contact CoreWeave support with this report and ask about:
   - Known issues with PyTorch distributed on their K8s clusters
   - NetworkPolicy restrictions
   - Recommended multi-node setup

**Medium-term (T+1 week)**:
4. If multi-node still doesn't work, fall back to **Option 7 (single-node)** for production training
5. File issue with PyTorch distributed team if root cause is torchrun/c10d bug

---

## Appendix: Full Configuration Files

### jobs/test-nccl-16gpu.yaml

<details>
<summary>Click to expand current (failing) config</summary>

```yaml
---
apiVersion: v1
kind: Service
metadata:
  name: nccl-16gpu-master
  namespace: default
  labels:
    app: nccl-16gpu
spec:
  clusterIP: None  # Headless service - DNS returns pod IP
  selector:
    app: nccl-16gpu
    role: master
  ports:
    - name: rendezvous
      port: 29500
      targetPort: 29500
---
apiVersion: batch/v1
kind: Job
metadata:
  name: test-nccl-16gpu-master
  namespace: default
  labels:
    app: nccl-16gpu
    role: master
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 600
  template:
    metadata:
      labels:
        app: nccl-16gpu
        role: master
    spec:
      restartPolicy: Never
      nodeSelector:
        gpu.nvidia.com/class: H200
      containers:
      - name: nccl-test
        image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
        ports:
          - containerPort: 29500
            name: rendezvous
        env:
          - name: NCCL_ASYNC_ERROR_HANDLING
            value: "1"
          - name: NCCL_DEBUG
            value: INFO
          - name: RDZV_ID
            value: nccl-16gpu
        command: ["bash", "-c"]
        args:
          - |
            set -e
            echo "=== 16-GPU Multi-Node NCCL Test (MASTER: rank 0) ==="
            echo "Date: $(date)"
            nvidia-smi --list-gpus
            echo "GPU count: $(nvidia-smi --list-gpus | wc -l)"
            echo "Hostname: $(hostname)"

            cat > /tmp/test_dist.py << 'EOF'
            import torch
            import torch.distributed as dist
            import os, socket
            def test_distributed():
                dist.init_process_group(backend='nccl')
                rank = dist.get_rank()
                world_size = dist.get_world_size()
                local_rank = int(os.environ.get('LOCAL_RANK', 0))
                device = torch.device(f'cuda:{local_rank}')
                hostname = socket.gethostname()
                print(f"[Rank {rank}/{world_size}] Host: {hostname} | Local rank: {local_rank} | Device: {torch.cuda.get_device_name(device)}")
                tensor = torch.ones(1000, 1000, device=device) * rank
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                expected = sum(range(world_size)) * tensor.numel()
                actual = float(tensor.sum().item())
                print(f"[Rank {rank}] After all-reduce: tensor.sum() = {actual:.0f} (expected {expected:.0f})")
                ok = abs(actual - expected) < 1e-3
                print(f"[Rank {rank}] {'✅ PASS' if ok else '❌ FAIL'}")
                dist.destroy_process_group()
            if __name__ == '__main__':
                test_distributed()
            EOF

            POD_IP=$(hostname -i)
            echo "=== Starting torchrun (master at $POD_IP:29500) ==="
            torchrun \
              --nnodes=2 \
              --nproc-per-node=8 \
              --node_rank=0 \
              --rdzv_backend=c10d \
              --rdzv_endpoint=${POD_IP}:29500 \
              --rdzv_id=${RDZV_ID} \
              /tmp/test_dist.py
            echo "=== NCCL 16-GPU Test Complete (MASTER) ==="
        resources:
          requests:
            nvidia.com/gpu: 8
            cpu: "32"
            memory: 256Gi
          limits:
            nvidia.com/gpu: 8
            cpu: "32"
            memory: 256Gi
---
apiVersion: batch/v1
kind: Job
metadata:
  name: test-nccl-16gpu-worker
  namespace: default
  labels:
    app: nccl-16gpu
    role: worker
spec:
  backoffLimit: 0
  ttlSecondsAfterFinished: 600
  template:
    metadata:
      labels:
        app: nccl-16gpu
        role: worker
    spec:
      restartPolicy: Never
      nodeSelector:
        gpu.nvidia.com/class: H200
      initContainers:
      - name: wait-for-master
        image: python:3.11-slim
        command: ["python", "-c", "import socket,time,sys; host='nccl-16gpu-master'; port=29500; print(f'Waiting for {host}:{port}...');\nfor i in range(600):\n    try:\n        s=socket.create_connection((host, port), timeout=2); s.close(); print('Master reachable'); sys.exit(0)\n    except Exception:\n        time.sleep(1)\nprint('Timeout waiting for master'); sys.exit(1)"]
      containers:
      - name: nccl-test
        image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
        env:
          - name: NCCL_ASYNC_ERROR_HANDLING
            value: "1"
          - name: NCCL_DEBUG
            value: INFO
          - name: RDZV_ID
            value: nccl-16gpu
        command: ["bash", "-c"]
        args:
          - |
            set -e
            echo "=== 16-GPU Multi-Node NCCL Test (WORKER: rank 1) ==="
            nvidia-smi --list-gpus
            echo "GPU count: $(nvidia-smi --list-gpus | wc -l)"

            cat > /tmp/test_dist.py << 'EOF'
            import torch
            import torch.distributed as dist
            import os, socket
            def test_distributed():
                dist.init_process_group(backend='nccl')
                rank = dist.get_rank(); ws = dist.get_world_size()
                local_rank = int(os.environ.get('LOCAL_RANK', 0))
                device = torch.device(f'cuda:{local_rank}')
                hostname = socket.gethostname()
                print(f"[Rank {rank}/{ws}] Host: {hostname} | Local rank: {local_rank} | Device: {torch.cuda.get_device_name(device)}")
                tensor = torch.ones(1000, 1000, device=device) * rank
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                expected = sum(range(ws)) * tensor.numel()
                actual = float(tensor.sum().item())
                print(f"[Rank {rank}] After all-reduce: tensor.sum() = {actual:.0f} (expected {expected:.0f})")
                ok = abs(actual - expected) < 1e-3
                print(f"[Rank {rank}] {'✅ PASS' if ok else '❌ FAIL'}")
                dist.destroy_process_group()
            if __name__ == '__main__':
                test_distributed()
            EOF

            MASTER_ADDR=$(getent hosts nccl-16gpu-master | awk '{print $1}')
            echo "=== Starting torchrun (worker connects to $MASTER_ADDR:29500) ==="
            torchrun \
              --nnodes=2 \
              --nproc-per-node=8 \
              --node_rank=1 \
              --rdzv_backend=c10d \
              --rdzv_endpoint=${MASTER_ADDR}:29500 \
              --rdzv_id=${RDZV_ID} \
              /tmp/test_dist.py
            echo "=== NCCL 16-GPU Test Complete (WORKER) ==="
        resources:
          requests:
            nvidia.com/gpu: 8
            cpu: "32"
            memory: 256Gi
          limits:
            nvidia.com/gpu: 8
            cpu: "32"
            memory: 256Gi
```

</details>

---

## Contact Information

**CoreWeave Support**: support@coreweave.com
**PyTorch Distributed**: https://github.com/pytorch/pytorch/issues
**NCCL Issues**: https://github.com/NVIDIA/nccl/issues
