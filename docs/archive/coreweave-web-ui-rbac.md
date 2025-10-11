# CoreWeave RBAC Setup via Web Console (No Cloud Shell Needed)

## Step 1: Log into CoreWeave Console

1. Go to https://console.coreweave.com/
2. Log in with your admin credentials

## Step 2: Look for Kubeconfig Download

Most cloud Kubernetes providers offer a "Download Kubeconfig" option for admins. Look for:

### Option A: Cluster Settings
1. **Navigate to your cluster**:
   - Look for "Clusters" or "Kubernetes" in left sidebar
   - Find your cluster (open-collab1 or similar)
   - Click on it

2. **Download kubeconfig**:
   - Look for "Access" or "Connect" tab
   - Look for "Download Kubeconfig" or "Generate Credentials" button
   - **Important**: Select "Admin" or "Full Access" permissions
   - Download the file

3. **Replace your local config**:
   ```bash
   # Backup existing
   cp ~/.kube/coreweave-config ~/.kube/coreweave-config.backup

   # Replace with downloaded file
   mv ~/Downloads/kubeconfig ~/.kube/coreweave-config

   # Test
   kubectl get nodes
   ```

### Option B: Service Accounts UI

If there's a Service Accounts section:

1. **Navigate to Service Accounts**:
   - Look for "IAM", "RBAC", "Access Control", or "Service Accounts" in sidebar
   - Or search for "service account" in the console

2. **Create new service account**:
   - Click "Create" or "+ New Service Account"
   - Name: `trm-admin`
   - Namespace: `default`

3. **Assign permissions**:
   - Look for "Roles" or "Permissions" section
   - Grant "Cluster Admin" or "Full Access" role
   - Save

4. **Generate token**:
   - Click on your new service account
   - Look for "Tokens" or "Generate Token" button
   - Duration: 1 year (or maximum available)
   - Copy the token

5. **Update local kubeconfig manually**:
   ```bash
   nano ~/.kube/coreweave-config
   ```

   Replace the `token:` line under `users:` with your new token.

### Option C: Contact CoreWeave Support

If you can't find these options in the UI:

**Email**: support@coreweave.com

**Subject**: Admin needs kubectl access for training workloads

**Message**:
```
Hi CoreWeave Support,

I'm an admin on account [YOUR ACCOUNT NAME] and need kubectl access
to deploy ML training jobs on our cluster (open-collab1).

Current issue: My kubeconfig token has limited RBAC permissions and
cannot deploy jobs, view pods, or access logs.

Could you please either:
1. Provide a kubeconfig with cluster-admin permissions, or
2. Guide me to where I can create/download admin credentials in the console?

I need to deploy Kubernetes Jobs for multi-GPU training workloads.

Thank you!
```

## Step 3: Alternative - Check for API Access

Some providers offer API-based token generation. Look for:

1. **API Keys** or **Access Tokens** section in the console
2. Create new API key with Kubernetes permissions
3. Use it to generate a kubeconfig

## Step 4: Verify What You Have Access To

Since you're an admin, explore the console thoroughly:

- **Dashboard/Overview**: Main landing page
- **Compute/Workloads**: Might show running jobs/pods
- **Kubernetes**: Cluster management
- **IAM/Access**: User and service account management
- **Settings**: Account-level configuration
- **Billing**: (won't help here, but confirms admin access)

**Screenshot helpful areas** and I can guide you to the right place.

## Step 5: Test After Fixing

Once you have a new kubeconfig or token:

```bash
export KUBECONFIG=~/.kube/coreweave-config

# Should all work now:
kubectl get nodes
kubectl get namespaces
kubectl get pods --all-namespaces
kubectl apply -f jobs/test-gpu-basic.yaml
kubectl get jobs
```

## What to Look For in Console

Common UI patterns for downloading kubeconfig:
- "Connect to Cluster" button
- "Download Credentials" link
- "Kubeconfig" tab or section
- "CLI Access" documentation
- "Access Information" panel

Usually found in:
- Cluster details page
- Cluster overview/dashboard
- Kubernetes settings
- Account settings

## Temporary Workaround: Deploy Jobs via UI

While fixing kubectl access, you can deploy jobs through the web console:

1. **Look for "Workloads" or "Jobs" section**
2. **Click "Create" or "+ New"**
3. **Look for "Upload YAML" or "YAML Editor"**
4. **Paste contents of** `jobs/test-nccl-8gpu.yaml`
5. **Click "Deploy" or "Submit"**

This lets you start testing while we fix kubectl access.

## Next Steps

1. Explore the console and look for kubeconfig download
2. If not found, check for Service Accounts UI
3. If still stuck, contact support (they're usually fast)
4. Meanwhile, try deploying via web UI to unblock testing

Let me know what sections/options you see in the console!
