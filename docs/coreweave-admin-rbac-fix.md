# Fixing CoreWeave kubectl RBAC Permissions (Admin)

## Current Problem

Your kubeconfig token has very limited RBAC permissions:
- ❌ Cannot deploy jobs (`kubectl apply`)
- ❌ Cannot view pods (`kubectl get pods`)
- ❌ Cannot view logs (`kubectl logs`)
- ❌ Cannot access most API resources

Error message: `"the server could not find the requested resource"`

## Solution 1: Create New Service Account with Full Permissions (Recommended)

Since you're an admin, create a new service account with cluster-admin role:

### Via Web Console (Easiest)

1. **Log into CoreWeave Console**: https://console.coreweave.com/
2. **Navigate to Kubernetes > Service Accounts**
3. **Create Service Account**:
   - Name: `trm-training-admin`
   - Namespace: `default`
4. **Grant Cluster Role**:
   - Role: `cluster-admin` (or create custom role with job/pod/log permissions)
5. **Generate Token**:
   - Click on the service account
   - Generate new token (save this!)
6. **Download kubeconfig** with the new token

### Via kubectl (If you have any working admin access)

```bash
# Create service account
kubectl create serviceaccount trm-training-admin -n default

# Grant cluster-admin role
kubectl create clusterrolebinding trm-training-admin-binding \
  --clusterrole=cluster-admin \
  --serviceaccount=default:trm-training-admin

# Get the token
kubectl create token trm-training-admin -n default --duration=720h
```

Then update your kubeconfig with the new token.

## Solution 2: Grant Permissions to Existing Token

If you want to keep your current token (`cwtoken-uuwW4zMGDv2EtM27y7YnN-SAIL-test1`):

### Via Web Console

1. **Log into Console**: https://console.coreweave.com/
2. **Navigate to IAM/RBAC Settings**
3. **Find your user/token**: `cwtoken-uuwW4zMGDv2EtM27y7YnN-SAIL-test1`
4. **Grant additional permissions**:
   - Jobs: create, get, list, watch, delete
   - Pods: get, list, watch, logs
   - Namespaces: get, list

### Via kubectl (Create RoleBinding)

If you have admin kubectl access elsewhere:

```bash
# Grant job permissions
kubectl create rolebinding trm-job-access \
  --clusterrole=edit \
  --user=cwtoken-uuwW4zMGDv2EtM27y7YnN-SAIL-test1 \
  -n default

# Or grant cluster-admin (full access)
kubectl create clusterrolebinding trm-full-access \
  --clusterrole=cluster-admin \
  --user=cwtoken-uuwW4zMGDv2EtM27y7YnN-SAIL-test1
```

## Solution 3: Use CoreWeave Web Console API

CoreWeave provides a web-based kubectl terminal in the console:

1. **Log into Console**: https://console.coreweave.com/
2. **Open Cloud Shell** (look for terminal icon in top nav)
3. **Run kubectl commands directly** in the browser:
   ```bash
   kubectl apply -f <(cat <<EOF
   <paste your job YAML here>
   EOF
   )

   kubectl get jobs
   kubectl logs job/test-nccl-8gpu
   ```

## Solution 4: Download New Admin Kubeconfig

CoreWeave likely allows admins to download a kubeconfig with full permissions:

1. **Log into Console**: https://console.coreweave.com/
2. **Navigate to Kubernetes Settings or Profile**
3. **Look for "Download Kubeconfig" or "Generate Cluster Credentials"**
4. **Select permissions**: Choose "Admin" or "Full Access"
5. **Download** and replace `~/.kube/coreweave-config`

## Recommended Next Steps

1. **Use Web Console Cloud Shell** (Solution 3) for immediate access
   - This works right now without any changes
   - Deploy jobs directly from browser terminal

2. **Then fix RBAC for long-term** (Solution 1 or 4)
   - Create new service account with proper permissions
   - Or download new admin kubeconfig

3. **Test kubectl access**:
   ```bash
   kubectl get nodes
   kubectl get pods --all-namespaces
   kubectl apply -f jobs/test-nccl-8gpu.yaml
   ```

## Quick Test After Fixing

```bash
# Should work without errors:
kubectl get nodes
kubectl get jobs
kubectl apply -f jobs/test-gpu-basic.yaml
kubectl logs job/test-gpu-basic
```

## Contact CoreWeave Support

If the above doesn't work, contact CoreWeave support as an admin:
- **Support**: support@coreweave.com
- **Request**: "Need kubectl access with job/pod/log permissions for training workloads"
- **Mention**: You're an admin and need to deploy Kubernetes Jobs for ML training

## What to Try First (Fastest Path)

1. **Web Console Cloud Shell** - works immediately, no setup
2. **Download new kubeconfig** - if option exists in console
3. **Create service account** - if you have partial kubectl access
4. **Contact support** - if stuck

Once you have working kubectl access, you can:
- Deploy jobs with `kubectl apply`
- Monitor with `kubectl get jobs`
- View logs with `kubectl logs`
- Use Grafana for GPU metrics
- Use W&B for training metrics
