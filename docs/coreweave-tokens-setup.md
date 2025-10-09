# CoreWeave Tokens Setup (Step-by-Step)

## You're looking at the CoreWeave Console

Current page: Node Pools for cluster "open-collab1"

## Step 1: Click "Tokens" in Left Sidebar

1. In the left sidebar, click **"Tokens"**
2. This will show your existing tokens and let you create new ones

## Step 2: Create New Token

Once on the Tokens page:

1. Look for **"Create Token"** or **"+ New Token"** button
2. Click it

## Step 3: Configure Token

Fill in the form:

- **Name**: `trm-kubectl-admin` (or similar descriptive name)
- **Permissions/Scope**: Look for options like:
  - "Kubernetes Access" or "kubectl Access"
  - "Cluster Admin" or "Full Access"
  - Select the **highest permission level** available
- **Cluster**: Select `open-collab1` (your cluster)
- **Namespace**: `default` (or leave as "all namespaces" if available)
- **Expiration**: 1 year or maximum available

## Step 4: Generate and Save Token

1. Click **"Create"** or **"Generate"**
2. **IMPORTANT**: Copy the token immediately - it may only be shown once
3. Save it somewhere secure

## Step 5: Update Your Local Kubeconfig

Run this on your local machine:

```bash
# Backup existing config
cp ~/.kube/coreweave-config ~/.kube/coreweave-config.backup

# Edit the config
nano ~/.kube/coreweave-config
```

Update the file to look like this:

```yaml
apiVersion: v1
kind: Config
clusters:
  - cluster:
      server: https://d034f6-dc8743d9.k8s.us-west-04a.coreweave.com
      insecure-skip-tls-verify: true
    name: coreweave-cluster
contexts:
  - context:
      cluster: coreweave-cluster
      namespace: default
      user: trm-kubectl-admin
    name: coreweave
current-context: coreweave
users:
  - name: trm-kubectl-admin
    user:
      token: <PASTE YOUR NEW TOKEN HERE>
```

**Replace** the entire `token:` value with your new token from Step 4.

Save and exit (Ctrl+X, Y, Enter if using nano).

## Step 6: Test kubectl Access

```bash
export KUBECONFIG=~/.kube/coreweave-config

# Should work now:
kubectl get nodes
kubectl get namespaces
kubectl apply -f jobs/test-nccl-8gpu.yaml
kubectl get jobs
```

## Alternative: If Tokens Page Doesn't Help

If the Tokens page doesn't have Kubernetes/kubectl options:

1. **Try IAM section**: Click "IAM" in the left sidebar (it has a dropdown)
   - Look for "Service Accounts" or "Access Keys"
   - Create a service account with cluster-admin role

2. **Contact Support**: Use the Help button (bottom-right of console)
   - Request: "Need admin kubectl token for cluster open-collab1"

## What to Look For

On the Tokens page, you might see:
- Existing tokens (including your current one)
- "Create Token" button
- Token types: API, Kubernetes, CLI, etc.
- Permission scopes

**Take a screenshot of the Tokens page** and I can guide you further if needed.

## Next Steps After Token Works

1. Deploy 8-GPU NCCL test
2. Monitor in Grafana (you already have Grafana link in sidebar)
3. Deploy smoke test
4. Deploy full training run
