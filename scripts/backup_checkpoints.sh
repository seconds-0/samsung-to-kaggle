#!/bin/bash
# Automated checkpoint backup script
# Downloads latest checkpoint from cluster and uploads to Backblaze B2

set -euo pipefail

# Navigate to project root
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Create logs directory if it doesn't exist
mkdir -p logs

echo "[$(date)] Starting checkpoint backup..."

# Step 1: Download latest checkpoint from cluster
echo "[$(date)] Downloading latest checkpoint from cluster..."
if ./scripts/download_checkpoints.sh latest >> logs/download.log 2>&1; then
    echo "[$(date)] ✓ Download successful"
else
    echo "[$(date)] ✗ Download failed - check logs/download.log"
    exit 1
fi

# Step 2: Upload to Backblaze B2
echo "[$(date)] Uploading checkpoints to Backblaze B2..."
if /opt/homebrew/bin/rclone copy checkpoints/production b2:trm-arc2-checkpoints/production \
    --log-file=logs/rclone-backup.log \
    --update \
    --checksum \
    --retries 3 \
    --transfers 4 >> logs/backup.log 2>&1; then
    echo "[$(date)] ✓ Upload successful"
else
    echo "[$(date)] ✗ Upload failed - check logs/rclone-backup.log"
    exit 1
fi

echo "[$(date)] Checkpoint backup complete!"

# Show current status
echo ""
echo "Local storage:"
du -sh checkpoints/production

echo ""
echo "Cloud storage:"
/opt/homebrew/bin/rclone size b2:trm-arc2-checkpoints/production
