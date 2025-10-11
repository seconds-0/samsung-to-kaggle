# Checkpoint Backup Guide: Cloud Storage Options

**Updated**: 2025-10-10

This guide compares cloud storage options for automatically backing up TRM training checkpoints from CoreWeave Kubernetes cluster.

## TL;DR Recommendation

**For immediate use**: **Backblaze B2 Overdrive** with rclone automation

- **Cost**: $15/TB/month (unlimited egress)
- **Expected**: $0.75-$1.50/month for 50-100GB checkpoints
- **Setup time**: 15 minutes
- **Automation**: CronJob with rclone

## Requirements

- **Storage needed**: ~50GB final (20 checkpoints × 2.3GB + evaluator outputs)
- **Current usage**: 12GB (5 checkpoints downloaded so far)
- **Write pattern**: Every ~18k steps (~2.5 hours), write 2.3GB + 500KB
- **Read pattern**: Infrequent (only on training failure or final inference)
- **Retention**: Indefinite (until project complete)

## Cloud Storage Options Comparison

### Option 1: CoreWeave AI Object Storage (RECOMMENDED FOR PRODUCTION)

**✅ Pros:**
- Native integration with CoreWeave Kubernetes
- S3-compatible API (works with all S3 tools)
- **Up to 2GB/s per GPU** - purpose-built for AI checkpoints
- No egress fees within CoreWeave network
- Versioning support for checkpoint history
- Fastest setup (already in same data center)

**❌ Cons:**
- Pricing not publicly listed (contact CoreWeave)
- Tied to CoreWeave ecosystem
- May be more expensive for small storage (<100GB)

**Best for**: Production runs, multiple concurrent training jobs, high-frequency checkpointing

**Setup**: Request access via CoreWeave support, use S3 SDK with provided credentials

**Reference**: https://docs.coreweave.com/docs/products/storage/object-storage

---

### Option 2: Backblaze B2 Overdrive (RECOMMENDED FOR COST + EGRESS)

> **⚠️ Pricing Verification**: Backblaze B2 Overdrive pricing and terms shown are as of October 2025.
> Verify current pricing at https://www.backblaze.com/cloud-storage/pricing before committing.
> Prices may vary by region and plan changes.

**Pricing (2025)**:
- **Storage**: $15/TB/month = $0.75/month for 50GB
- **Egress**: **UNLIMITED** (included!)
- **API calls**: Very low cost (~$0.004 per 1,000 operations)

**✅ Pros:**
- **Lowest cost with unlimited egress** - no surprise bills
- S3-compatible (works with rclone, aws-cli, boto3)
- Purpose-built for AI/ML workloads (launched 2025)
- Free daily backups (10GB/day free tier on Standard B2)
- Simple pricing (no per-region, per-operation surprises)
- No vendor lock-in

**❌ Cons:**
- Slightly higher latency than CoreWeave native storage
- Requires external internet egress from CoreWeave

**Best for**: Cost-conscious users, final checkpoint archival, multi-cloud portability

**Monthly Cost Estimate**:
- 50GB: $0.75/month
- 100GB (final): $1.50/month
- **Total project cost**: ~$3-5 for 3-month retention

**Setup**: See "Quick Start: Backblaze B2" section below

---

### Option 3: AWS S3 Standard

**Pricing (2025)**:
- **Storage**: $0.023/GB/month = $1.15/month for 50GB
- **Egress**: $0.09/GB = **$4.50 per 50GB download** 😱
- **API calls**: $0.005 per 1,000 PUT operations

**✅ Pros:**
- Industry standard, maximum compatibility
- Excellent tooling (aws-cli, boto3, terraform)
- Tight AWS ecosystem integration

**❌ Cons:**
- **Egress fees are expensive** ($9 to download 100GB checkpoints!)
- More complex pricing (storage class, region, request types)
- Overkill for simple backup use case

**Best for**: Already on AWS, using AWS SageMaker, need AWS-native features

**Monthly Cost Estimate** (pessimistic):
- 50GB storage: $1.15/month
- 1 full download: **$4.50 one-time**
- **Total**: $1.15/month + surprise egress bills

---

### Option 4: Google Cloud Storage (Standard)

**Pricing (2025)**:
- **Storage**: $0.026/GB/month = $1.30/month for 50GB
- **Egress**: $0.02-$0.09/GB depending on region
- **API calls**: $0.10 per 10,000 operations

**✅ Pros:**
- Excellent for GCP users
- Good ML/AI integration (Vertex AI, TPUs)
- Nearline/Coldline options for cheaper archival

**❌ Cons:**
- Egress fees (though lower than AWS)
- More expensive than B2
- Requires GCP account setup

**Best for**: GCP-native workflows, using Google Colab/Vertex AI

**Monthly Cost Estimate**:
- 50GB storage: $1.30/month
- 1 full download: ~$1-4.50

---

## Cost Comparison Table (50GB Storage)

| Provider | Storage/mo | Egress (50GB) | Total Month 1 | Best For |
|----------|-----------|---------------|---------------|----------|
| **Backblaze B2 Overdrive** | $0.75 | **$0** | **$0.75** | ✅ Cost + egress |
| Backblaze B2 Standard | $0.30 | $0-0.50* | $0.30-0.80 | Cost-only |
| CoreWeave Object Storage | TBD | $0** | TBD | ✅ Performance |
| AWS S3 Standard | $1.15 | $4.50 | $5.65 | AWS ecosystem |
| Google Cloud Storage | $1.30 | $1-4.50 | $2.30-5.80 | GCP ecosystem |

*Free up to 3× monthly storage (150GB free egress with 50GB stored)
**Within CoreWeave network only

## Recommendation by Use Case

| Your Situation | Recommended Option |
|----------------|-------------------|
| **First time, cost-conscious** | Backblaze B2 Overdrive |
| **Multiple training runs, CoreWeave-native** | CoreWeave Object Storage |
| **Already using AWS/GCP** | S3 or GCS (respectively) |
| **Archive-only (no egress expected)** | Backblaze B2 Standard |
| **Maximum performance** | CoreWeave Object Storage |

---

## Quick Start: Backblaze B2 with rclone

### 1. Create Backblaze B2 Account

1. Sign up at https://www.backblaze.com/b2/sign-up.html
2. Navigate to **App Keys** → Create new application key
3. Note down:
   - `keyID` (e.g., `004abc123def...`)
   - `applicationKey` (secret, shown once)
   - `Endpoint` (e.g., `s3.us-west-004.backblazeb2.com`)

### 2. Create B2 Bucket

```bash
# Using Backblaze web UI:
# - Navigate to "Buckets" → "Create a Bucket"
# - Name: trm-arc2-checkpoints
# - Files: Private
# - Encryption: Enabled
# - Object Lock: Disabled (not needed for checkpoints)
```

### 3. Install rclone on Local Machine

```bash
# macOS
brew install rclone

# Linux
curl https://rclone.org/install.sh | sudo bash

# Verify
rclone version
```

### 4. Configure rclone

```bash
rclone config

# Follow prompts:
# n) New remote
# name> b2
# Storage> backblaze
# account> <keyID from step 1>
# key> <applicationKey from step 1>
# endpoint> <leave blank for auto-detect, or use your endpoint>
# y) Yes this is OK

# Test connection
rclone lsd b2:
# Should list your buckets including trm-arc2-checkpoints
```

### 5. Manual Backup Test

```bash
# Copy local checkpoints to B2 (safe, no deletions)
rclone copy checkpoints/production b2:trm-arc2-checkpoints/production \
  --update \
  --checksum \
  --progress \
  --transfers 4 \
  --checkers 8

# Verify upload
rclone ls b2:trm-arc2-checkpoints/production
```

### ⚠️ Understanding `copy` vs `sync`

**IMPORTANT**: This guide uses `rclone copy` (not `sync`) to prevent accidental deletions.

| Command | Behavior | Use Case |
|---------|----------|----------|
| `rclone copy src dest` | Copies files that don't exist or are newer at dest | ✅ **Backups** (safe, additive) |
| `rclone sync src dest` | Makes dest exactly match src (deletes extra files) | ⚠️ **Mirrors** (destructive) |

**Before any backup operation**, test with `--dry-run`:

```bash
# See what would happen (no actual changes)
rclone copy checkpoints/production b2:trm-arc2-checkpoints/production \
  --dry-run \
  --update \
  --checksum \
  --progress
```

**Only use `sync`** if you explicitly want to delete remote files that don't exist locally. For checkpoint backups, **always use `copy`** to avoid data loss.

---

### 6. Automate with Cron (Local Machine)

**Two-stage approach**: Download from cluster → Backup to cloud

```bash
# Create log directory first
mkdir -p /Users/alexanderhuth/samsung-to-kaggle/logs

# Edit crontab
crontab -e

# Add these lines:

# Stage 1: Download latest checkpoint from cluster (every 6 hours at :00)
0 */6 * * * cd /Users/alexanderhuth/samsung-to-kaggle && ./scripts/download_checkpoints.sh latest >> logs/download.log 2>&1

# Stage 2: Backup to cloud (every 6 hours at :05, after download)
5 */6 * * * $(command -v rclone || echo /opt/homebrew/bin/rclone) copy /Users/alexanderhuth/samsung-to-kaggle/checkpoints/production b2:trm-arc2-checkpoints/production --log-file=/Users/alexanderhuth/samsung-to-kaggle/logs/rclone-backup.log --update --checksum --retries 3 --bwlimit 10M
```

**New features**:
- ✅ Auto-detect rclone path (handles `/usr/local/bin` and `/opt/homebrew/bin`)
- ✅ Two separate cron entries (download cluster → backup cloud)
- ✅ `--retries 3` for resilience
- ✅ `--bwlimit 10M` to be a good neighbor
- ✅ Separate log files for debugging

Tip: If your training pod runs in a non-default Kubernetes namespace, export `KUBE_NAMESPACE=<namespace>` so `./scripts/download_checkpoints.sh` uses the correct namespace. You can also override auto-detection with `POD_NAME=<pod>` if needed.

---

## Advanced: Automate from Kubernetes (Direct Upload)

For automatic backup directly from the CoreWeave cluster (no local machine required):

### Option A: CronJob with rclone

```yaml
# k8s-checkpoint-backup-cronjob.yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: trm-checkpoint-backup
spec:
  schedule: "0 */3 * * *"  # Every 3 hours
  jobTemplate:
    spec:
      template:
        spec:
          restartPolicy: OnFailure
          containers:
          - name: rclone-backup
            image: rclone/rclone:latest
            command:
              - /bin/sh
              - -c
              - |
                rclone copy /workspace/checkpoints/production \
                  b2:trm-arc2-checkpoints/production \
                  --config /config/rclone.conf \
                  --log-file /tmp/rclone.log \
                  --log-level INFO \
                  --update \
                  --checksum \
                  --retries 3

                # Print summary
                echo "=== Backup Summary ==="
                tail -20 /tmp/rclone.log
            volumeMounts:
            - name: trm-shared
              mountPath: /workspace/checkpoints
              subPath: checkpoints
              readOnly: true
            - name: rclone-config
              mountPath: /config
              readOnly: true
          volumes:
          - name: trm-shared
            persistentVolumeClaim:
              claimName: trm-shared-pvc
          - name: rclone-config
            secret:
              secretName: rclone-b2-config
```

**Create Secret**:

```bash
# First, create rclone.conf locally (from step 4 above)
# Find config file
rclone config file
# Copy contents

# Create Kubernetes secret
kubectl create secret generic rclone-b2-config \
  --from-file=rclone.conf=/path/to/rclone.conf
```

**Deploy CronJob**:

```bash
kubectl apply -f k8s-checkpoint-backup-cronjob.yaml

# Monitor cronjobs
kubectl get cronjobs

# View logs from latest backup job
JOB=$(kubectl get jobs -l cronjob-name=trm-checkpoint-backup --sort-by=.metadata.creationTimestamp -o jsonpath='{.items[-1].metadata.name}' 2>/dev/null)
kubectl logs job/$JOB
```

### Option B: KSCB Sidecar (Continuous Sync)

Use the open-source KSCB (Kubernetes Sidecar Container Backup):

https://github.com/dkruyt/kscb

**Benefits**:
- Runs alongside training pod
- Continuous sync (not batch)
- Read-only mount (zero training impact)
- Built-in retry logic

**Drawback**: Requires modifying training pod spec (not viable for already-running jobs)

---

## Restore Procedures

### From Backblaze B2

```bash
# List available checkpoints
rclone ls b2:trm-arc2-checkpoints/production

# Download specific checkpoint
rclone copy b2:trm-arc2-checkpoints/production/step_90595 \
  checkpoints/production/step_90595 \
  --progress

# Verify restore integrity (optional but recommended)
rclone check b2:trm-arc2-checkpoints/production/step_90595 \
  checkpoints/production/step_90595 \
  --one-way

# Download all checkpoints (sync is OK here - intentional overwrite)
rclone sync b2:trm-arc2-checkpoints/production \
  checkpoints/production \
  --progress
```

### Resume Training from Checkpoint

```bash
# In training command, add:
load_checkpoint=/workspace/checkpoints/production/step_90595

# Or copy to cluster first
kubectl cp checkpoints/production/step_90595 \
  trm-production-master-docker-kdvbt:/workspace/checkpoints/production/step_90595
```

---

## Monitoring and Maintenance

### Check B2 Storage Usage

```bash
rclone size b2:trm-arc2-checkpoints
```

### Verify Backup Integrity

```bash
# Compare local vs remote checksums
rclone check checkpoints/production b2:trm-arc2-checkpoints/production
```

### Clean Up Old Checkpoints (After Training Completes)

```bash
# Keep only final and best checkpoints
rclone delete b2:trm-arc2-checkpoints/production/step_18119
rclone delete b2:trm-arc2-checkpoints/production/step_36238
# ... etc
```

---

## Next Steps

1. ✅ **Immediate**: Set up Backblaze B2 account + rclone config (15 min)
2. ✅ **Today**: Test manual backup with existing checkpoint (5 min)
3. ✅ **This week**: Set up local cron job for periodic sync (5 min)
4. ⏳ **Optional**: Deploy Kubernetes CronJob for direct cluster backup (30 min)
5. ⏳ **After training**: Download all checkpoints, clean up PVC, archive to B2

---

## Cost Projections

### Full Training Run (361k steps, 20 checkpoints)

| Scenario | Storage | Egress | Total Project Cost |
|----------|---------|--------|-------------------|
| **B2 Overdrive** | 100GB × 3mo × $0.015/GB | **$0** | **$4.50** |
| B2 Standard | 100GB × 3mo × $0.006/GB | ~$0.50 | $2.30 |
| AWS S3 | 100GB × 3mo × $0.023/GB | $9 (1 download) | $15.90 |
| GCS | 100GB × 3mo × $0.026/GB | $4-9 | $11.80-16.80 |

**Verdict**: Backblaze B2 Overdrive saves **$11-12** vs AWS S3 for this project.

---

## References

- CoreWeave Object Storage: https://docs.coreweave.com/docs/products/storage/object-storage
- Backblaze B2 Overdrive: https://www.backblaze.com/cloud-storage
- Backblaze Pricing: https://www.backblaze.com/cloud-storage/pricing
- rclone Documentation: https://rclone.org/docs/
- KSCB (Kubernetes Sidecar Backup): https://github.com/dkruyt/kscb
- AWS S3 Checkpoint Best Practices: https://aws.amazon.com/blogs/storage/architecting-scalable-checkpoint-storage-for-large-scale-ml-training-on-aws/
