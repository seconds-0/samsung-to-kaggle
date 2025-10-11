#!/bin/bash
# Automated checkpoint backup script for production_v2_corrected run
# Downloads latest checkpoint from cluster and uploads to Backblaze B2

set -euo pipefail

# Navigate to project root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Create logs directory if it doesn't exist
mkdir -p logs

# Configuration
POD_NAME="trm-production-master-docker-vsnxg"
REMOTE_CHECKPOINT_DIR="/workspace/checkpoints/production_v2_corrected"
LOCAL_CHECKPOINT_DIR="checkpoints/production_v2_corrected"
B2_BUCKET="b2:trm-arc2-checkpoints/production_v2_corrected"

echo "[$(date)] Starting checkpoint backup for v2 run..."

# Step 1: Download latest checkpoint from cluster
echo "[$(date)] Downloading latest checkpoint from cluster..."

# Create local directory if it doesn't exist
mkdir -p "$LOCAL_CHECKPOINT_DIR"

# Get list of checkpoints on cluster
CHECKPOINTS=$(kubectl exec "$POD_NAME" -- ls -1 "$REMOTE_CHECKPOINT_DIR" | grep "^step_" | sort -V || true)

if [ -z "$CHECKPOINTS" ]; then
    echo "[$(date)] ✗ No checkpoints found in $REMOTE_CHECKPOINT_DIR"
    exit 1
fi

# Get the latest checkpoint (highest step number)
LATEST_CHECKPOINT=$(echo "$CHECKPOINTS" | tail -1)

echo "[$(date)] Latest checkpoint: $LATEST_CHECKPOINT"

# Check if we already have this checkpoint locally
if [ -f "$LOCAL_CHECKPOINT_DIR/$LATEST_CHECKPOINT" ]; then
    echo "[$(date)] ℹ Checkpoint $LATEST_CHECKPOINT already exists locally, skipping download"
else
    echo "[$(date)] Downloading checkpoint: $LATEST_CHECKPOINT"

    # Download checkpoint file (kubectl cp may output errors to stderr even on success)
    kubectl cp "$POD_NAME:$REMOTE_CHECKPOINT_DIR/$LATEST_CHECKPOINT" \
        "$LOCAL_CHECKPOINT_DIR/$LATEST_CHECKPOINT" 2>&1 | tee -a logs/download_v2.log || true

    # Verify checkpoint was downloaded by checking file size
    if [ ! -f "$LOCAL_CHECKPOINT_DIR/$LATEST_CHECKPOINT" ] || [ ! -s "$LOCAL_CHECKPOINT_DIR/$LATEST_CHECKPOINT" ]; then
        echo "[$(date)] ✗ Checkpoint download failed - file missing or empty"
        exit 1
    fi

    echo "[$(date)] ✓ Checkpoint downloaded successfully ($(du -h "$LOCAL_CHECKPOINT_DIR/$LATEST_CHECKPOINT" | cut -f1))"

    # Download evaluator output if it exists
    EVALUATOR_DIR="evaluator_ARC_$LATEST_CHECKPOINT"
    if kubectl exec "$POD_NAME" -- test -d "$REMOTE_CHECKPOINT_DIR/$EVALUATOR_DIR" 2>/dev/null; then
        echo "[$(date)] Downloading evaluator output: $EVALUATOR_DIR"
        kubectl cp "$POD_NAME:$REMOTE_CHECKPOINT_DIR/$EVALUATOR_DIR" \
            "$LOCAL_CHECKPOINT_DIR/$EVALUATOR_DIR" 2>&1 | tee -a logs/download_v2.log || true
    fi

    # Download config files if not already present
    for file in all_config.yaml losses.py trm.py; do
        if [ ! -f "$LOCAL_CHECKPOINT_DIR/$file" ]; then
            echo "[$(date)] Downloading $file"
            kubectl cp "$POD_NAME:$REMOTE_CHECKPOINT_DIR/$file" \
                "$LOCAL_CHECKPOINT_DIR/$file" 2>&1 | tee -a logs/download_v2.log || true
        fi
    done

    echo "[$(date)] ✓ Download successful"
fi

# Step 2: Upload to Backblaze B2
echo "[$(date)] Uploading checkpoints to Backblaze B2..."
if /opt/homebrew/bin/rclone copy "$LOCAL_CHECKPOINT_DIR" "$B2_BUCKET" \
    --log-file=logs/rclone-backup-v2.log \
    --update \
    --checksum \
    --retries 3 \
    --transfers 4 2>&1 | tee -a logs/backup_v2.log; then
    echo "[$(date)] ✓ Upload successful"
else
    echo "[$(date)] ✗ Upload failed - check logs/rclone-backup-v2.log"
    exit 1
fi

echo "[$(date)] Checkpoint backup complete!"

# Show current status
echo ""
echo "Local storage:"
du -sh "$LOCAL_CHECKPOINT_DIR"

echo ""
echo "Cloud storage:"
/opt/homebrew/bin/rclone size "$B2_BUCKET"

echo ""
echo "Latest checkpoint backed up: $LATEST_CHECKPOINT"
