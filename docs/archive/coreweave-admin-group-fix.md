# CoreWeave kubectl Access Fix (Admin Group)

## Root Cause Identified

**The Issue**: Organization admin ≠ kubectl admin group membership

CoreWeave uses a managed RBAC system with **4 permission groups**:

1. **`admin`** → Kubernetes `cluster-admin` role ✅ **Full kubectl access**
2. **`write`** → Kubernetes `edit` role (limited kubectl)
3. **`metrics`** → Grafana access only
4. **`read`** → Read-only access

**Your API tokens inherit permissions from your group membership.**

## Solution

Since you're confirmed to be in the `admin` group, you need to **create a new token** - it will automatically get `cluster-admin` permissions.

### Step 1: Delete Old Token (Optional)

In the CoreWeave console Tokens page, you can delete your old token if you want to clean up.

### Step 2: Create New Admin Token

1. Go to **Tokens** in CoreWeave console
2. Click **Create Token**
3. Settings:
   - **Name**: `kubectl-admin-2025` (or any name)
   - **Duration**: Maximum available (probably 365 days)
   - **Note**: "kubectl cluster-admin access"
4. Click **Create**
5. **Download the kubeconfig file** (not just the token secret)

### Step 3: Replace Local Kubeconfig

```bash
# Backup current config
cp ~/.kube/coreweave-config ~/.kube/coreweave-config.backup

# Replace with new downloaded kubeconfig
mv ~/Downloads/kubeconfig ~/.kube/coreweave-config
# Or if it has a different name:
# mv ~/Downloads/kubectl-admin-2025.yaml ~/.kube/coreweave-config

# Make sure only you can read it
chmod 600 ~/.kube/coreweave-config
```

### Step 4: Test kubectl Access

```bash
export KUBECONFIG=~/.kube/coreweave-config

# These should ALL work now without errors:
kubectl get nodes
kubectl get namespaces
kubectl get pods --all-namespaces
kubectl get jobs
```

Expected output for `kubectl get nodes`:
```
NAME      STATUS   ROLES    AGE   VERSION
gd90782   Ready    <none>   20m   v1.x.x
gd92da8   Ready    <none>   20m   v1.x.x
```

### Step 5: Deploy Your First Job

```bash
# Deploy the 8-GPU NCCL test
kubectl apply -f jobs/test-nccl-8gpu.yaml

# Watch job status
kubectl get jobs -w

# When it completes, check logs (this should work now!)
kubectl logs job/test-nccl-8gpu
```

## Verification Checklist

After creating new token with admin group:

- [ ] `kubectl get nodes` returns 2 nodes (gd90782, gd92da8)
- [ ] `kubectl get pods --all-namespaces` shows system pods
- [ ] `kubectl apply -f jobs/test-nccl-8gpu.yaml` succeeds
- [ ] `kubectl get jobs` shows the deployed job
- [ ] `kubectl logs job/test-nccl-8gpu` shows job output (after completion)

## If kubectl Still Doesn't Work

1. **Verify group membership**: In console, check IAM → Users → Your User → Groups
2. **Contact support**: Use Help button in console or email support@coreweave.com
3. **Request**: "Please confirm my account is in the 'admin' group with cluster-admin permissions for kubectl"

## Understanding CoreWeave RBAC

### Group → Kubernetes Role Mapping

| CoreWeave Group | Kubernetes Role | kubectl Permissions |
|-----------------|-----------------|---------------------|
| `admin` | `cluster-admin` | Full access (create jobs, view logs, everything) |
| `write` | `edit` | Can create resources, limited view |
| `metrics` | (custom) | Grafana only, no kubectl |
| `read` | `view` | Read-only kubectl |

### What Changed

**Before** (limited token):
- Token created without admin group membership
- Got `write` or `read` group permissions
- Couldn't access many Kubernetes API resources
- Error: `"the server could not find the requested resource"`

**After** (admin token):
- Token created while in `admin` group
- Gets `cluster-admin` role
- Full kubectl access to deploy jobs, view logs, manage cluster
- All kubectl commands work ✅

## Next Steps

Once kubectl works:

1. ✅ Deploy 8-GPU NCCL test → verify multi-GPU communication
2. ✅ Set up Grafana monitoring → https://cks-grafana.coreweave.com/
3. ✅ Deploy smoke test (4-GPU, 30-min training)
4. ✅ Monitor with W&B and Grafana
5. ✅ Deploy full 8-GPU or 16-GPU training run

## Reference

- **CoreWeave Permissions Docs**: https://docs.coreweave.com/docs/products/cks/auth-access/managed-auth/permissions
- **Token Management**: https://docs.coreweave.com/docs/products/cks/auth-access/manage-api-access-tokens
- **Grafana Dashboard**: https://cks-grafana.coreweave.com/d/k8s-training-jobs/kubernetes-training-jobs
