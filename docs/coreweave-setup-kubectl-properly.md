# CoreWeave kubectl Setup (Sustainable Solution)

## Goal
Create a service account with proper permissions and configure local kubectl to use it permanently.

## Step 1: Access CoreWeave Cloud Shell

1. Go to https://console.coreweave.com/
2. Look for **Cloud Shell** or **Terminal** icon (usually top-right)
3. Click to open an in-browser terminal with kubectl already configured

## Step 2: Create Service Account (in Cloud Shell)

```bash
# Create namespace if needed (or use 'default')
kubectl create namespace trm-training || echo "Namespace exists"

# Create service account
kubectl create serviceaccount trm-admin -n default

# Grant cluster-admin permissions (full access)
# Use this for training workloads where you need full control
kubectl create clusterrolebinding trm-admin-binding \
  --clusterrole=cluster-admin \
  --serviceaccount=default:trm-admin

# Verify service account was created
kubectl get serviceaccount trm-admin -n default
```

## Step 3: Generate Long-Lived Token

```bash
# Create a long-lived token (720h = 30 days, adjust as needed)
# For permanent access, consider 8760h = 1 year
kubectl create token trm-admin -n default --duration=8760h > /tmp/trm-token.txt

# Display the token (you'll need to copy this)
cat /tmp/trm-token.txt
```

**Save this token securely!** You'll use it in the next step.

## Step 4: Get Cluster Connection Info

Still in Cloud Shell:

```bash
# Get the cluster server URL
kubectl cluster-info | grep "Kubernetes control plane"

# Get the cluster CA certificate (if needed)
kubectl config view --raw -o jsonpath='{.clusters[0].cluster.certificate-authority-data}' | base64 -d
```

Save:
- **Server URL**: Something like `https://d034f6-dc8743d9.k8s.us-west-04a.coreweave.com`
- **CA cert** (optional if using insecure-skip-tls-verify)

## Step 5: Update Local Kubeconfig

On your **local machine**, update `~/.kube/coreweave-config`:

```bash
# Back up existing config first
cp ~/.kube/coreweave-config ~/.kube/coreweave-config.backup

# Edit the config
nano ~/.kube/coreweave-config  # or use your preferred editor
```

Replace the `users` section with your new token:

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
      user: trm-admin
    name: coreweave
current-context: coreweave
users:
  - name: trm-admin
    user:
      token: <PASTE YOUR TOKEN FROM STEP 3>
```

## Step 6: Test Local kubectl

```bash
export KUBECONFIG=~/.kube/coreweave-config

# Should work without errors now:
kubectl get nodes
kubectl get namespaces
kubectl get pods --all-namespaces

# Test creating a job
kubectl apply -f jobs/test-gpu-basic.yaml
kubectl get jobs
```

## Step 7: Make It Permanent

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
# CoreWeave kubectl config
export KUBECONFIG=~/.kube/coreweave-config
```

Then reload:
```bash
source ~/.bashrc  # or ~/.zshrc
```

## Alternative: Use Custom RBAC (More Secure)

If you don't want full cluster-admin access, create a custom role:

```bash
# Create custom role with only necessary permissions
cat <<EOF | kubectl apply -f -
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: trm-training-role
rules:
  # Job permissions
  - apiGroups: ["batch"]
    resources: ["jobs"]
    verbs: ["get", "list", "watch", "create", "update", "patch", "delete"]
  # Pod permissions (for logs and monitoring)
  - apiGroups: [""]
    resources: ["pods", "pods/log"]
    verbs: ["get", "list", "watch"]
  # Node info (read-only)
  - apiGroups: [""]
    resources: ["nodes"]
    verbs: ["get", "list"]
  # Namespace access
  - apiGroups: [""]
    resources: ["namespaces"]
    verbs: ["get", "list"]
  # Events (for debugging)
  - apiGroups: [""]
    resources: ["events"]
    verbs: ["get", "list", "watch"]
EOF

# Bind this role to your service account
kubectl create clusterrolebinding trm-training-binding \
  --clusterrole=trm-training-role \
  --serviceaccount=default:trm-admin
```

## Automated Script (Run in Cloud Shell)

For convenience, here's a complete script:

```bash
#!/bin/bash
set -e

echo "Creating TRM training service account..."

# Create service account
kubectl create serviceaccount trm-admin -n default 2>/dev/null || echo "Service account exists"

# Grant permissions
kubectl create clusterrolebinding trm-admin-binding \
  --clusterrole=cluster-admin \
  --serviceaccount=default:trm-admin \
  2>/dev/null || echo "Role binding exists"

# Generate token (1 year validity)
TOKEN=$(kubectl create token trm-admin -n default --duration=8760h)

# Get cluster info
SERVER=$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')

echo ""
echo "========================================="
echo "✅ Service account created successfully!"
echo "========================================="
echo ""
echo "Add this to your local ~/.kube/coreweave-config:"
echo ""
cat <<EOF
apiVersion: v1
kind: Config
clusters:
  - cluster:
      server: $SERVER
      insecure-skip-tls-verify: true
    name: coreweave-cluster
contexts:
  - context:
      cluster: coreweave-cluster
      namespace: default
      user: trm-admin
    name: coreweave
current-context: coreweave
users:
  - name: trm-admin
    user:
      token: $TOKEN
EOF
echo ""
echo "========================================="
```

## Troubleshooting

### Token expires
Tokens created with `kubectl create token` expire. For permanent access:

1. **Option A**: Create a Secret with a token (Kubernetes 1.24+):
```bash
cat <<EOF | kubectl apply -f -
apiVersion: v1
kind: Secret
metadata:
  name: trm-admin-token
  namespace: default
  annotations:
    kubernetes.io/service-account.name: trm-admin
type: kubernetes.io/service-account-token
EOF

# Get the permanent token
kubectl get secret trm-admin-token -n default -o jsonpath='{.data.token}' | base64 -d
```

2. **Option B**: Download kubeconfig from CoreWeave console (if available)

### Still getting API errors
- Verify token is correct (no extra spaces/newlines)
- Check cluster URL is accessible
- Verify service account has correct permissions:
  ```bash
  kubectl auth can-i --list --as=system:serviceaccount:default:trm-admin
  ```

## Next Steps

Once kubectl is working:
1. Deploy test jobs: `kubectl apply -f jobs/test-nccl-8gpu.yaml`
2. Monitor jobs: `kubectl get jobs -w`
3. View logs: `kubectl logs job/test-nccl-8gpu`
4. Access Grafana: https://cks-grafana.coreweave.com/
5. Deploy smoke test, then full training run
