# Automated Checkpoint Backup System - Production V2 Run

**Created**: 2025-10-10 15:57 PDT
**Status**: ✅ ACTIVE
**Schedule**: Every 6 hours (12:30am, 6:30am, 12:30pm, 6:30pm)

## Summary

Automatic backup system is now operational for the new production_v2_corrected training run. Checkpoints are automatically downloaded from the cluster and uploaded to Backblaze B2 cloud storage every 6 hours.

## System Configuration

### Training Run Details
- **Pod**: `trm-production-master-docker-vsnxg`
- **Checkpoint Directory**: `/workspace/checkpoints/production_v2_corrected/`
- **Configuration**:
  - L_cycles: 4 (corrected from 6)
  - H_cycles: 3
  - global_batch_size: 768 (corrected from 1536)
  - eval_interval: 800 steps
- **Expected Completion**: ~3 days (361,049 total steps)

### Backup Locations

**Local Storage**:
- Path: `/Users/alexanderhuth/samsung-to-kaggle/checkpoints/production_v2_corrected/`
- Current: step_11582 (2.2GB)
- Expected Final: ~23GB (10 checkpoints)

**Cloud Storage (Backblaze B2)**:
- Bucket: `b2:trm-arc2-checkpoints/production_v2_corrected`
- Current: step_11582 (2.2GB)
- Cost: $0.03/month (current), $0.35/month (at completion)

### Automation Details

**Cron Job**:
```cron
30 */6 * * * cd /Users/alexanderhuth/samsung-to-kaggle && ./scripts/backup_checkpoints_v2.sh >> logs/backup-cron-v2.log 2>&1
```

**Backup Script**: `scripts/backup_checkpoints_v2.sh`
- Detects latest checkpoint on cluster
- Downloads if not already present locally
- Verifies download success (file size check)
- Uploads to B2 with checksum verification
- Logs all activity

## Current Status

### First Backup Completed ✅
- **Timestamp**: 2025-10-10 15:57 PDT
- **Checkpoint**: step_11582
- **Size**: 2.2GB
- **Local**: ✅ Downloaded
- **Cloud**: ✅ Uploaded to B2

### Next Scheduled Backup
The cron job will run at the next 6-hour interval:
- 00:30 (12:30am)
- 06:30 (6:30am)
- 12:30 (12:30pm)
- 18:30 (6:30pm)

## Manual Operations

### Run Backup Manually
```bash
cd /Users/alexanderhuth/samsung-to-kaggle
./scripts/backup_checkpoints_v2.sh
```

### Check Backup Status
```bash
# View local checkpoints
ls -lh checkpoints/production_v2_corrected/

# View cloud backups
rclone ls b2:trm-arc2-checkpoints/production_v2_corrected

# Check cloud storage size
rclone size b2:trm-arc2-checkpoints/production_v2_corrected

# View cron log
tail -50 logs/backup-cron-v2.log

# View backup script log
tail -50 logs/backup_v2.log
```

### Verify Cron Job
```bash
# List installed cron jobs
crontab -l

# Check if cron daemon is running (macOS)
sudo launchctl list | grep cron
```

### Download Specific Checkpoint
```bash
# Using the old download script (specify pod and directory)
POD_NAME=trm-production-master-docker-vsnxg \
  ./scripts/download_checkpoints.sh step_5791
```

### Restore from Cloud
```bash
# Download specific checkpoint from B2
rclone copy b2:trm-arc2-checkpoints/production_v2_corrected/step_11582 \
  checkpoints/production_v2_corrected/ --progress

# Download all checkpoints
rclone sync b2:trm-arc2-checkpoints/production_v2_corrected \
  checkpoints/production_v2_corrected/ --progress
```

## Monitoring

### Expected Behavior

**Every 6 hours**, the backup script will:
1. Connect to pod `trm-production-master-docker-vsnxg`
2. List checkpoints in `/workspace/checkpoints/production_v2_corrected/`
3. Identify latest checkpoint (highest step number)
4. Download if not already present locally
5. Upload to B2 with checksum verification
6. Log results to `logs/backup-cron-v2.log`

**Checkpoints created approximately every**:
- 800 steps × ~11 seconds/step = ~8,800 seconds = 2.4 hours
- So new checkpoints appear roughly every 2-3 hours
- Backup every 6 hours will capture 2-3 checkpoints per run

### Health Checks

**Daily**:
```bash
# Check last cron run
tail -5 logs/backup-cron-v2.log

# Verify latest checkpoint is backed up
LATEST=$(ls -1 checkpoints/production_v2_corrected/ | grep step_ | sort -V | tail -1)
rclone ls b2:trm-arc2-checkpoints/production_v2_corrected | grep $LATEST
```

**Weekly**:
```bash
# Compare local vs cloud
du -sh checkpoints/production_v2_corrected
rclone size b2:trm-arc2-checkpoints/production_v2_corrected

# Check B2 monthly cost
rclone size b2:trm-arc2-checkpoints/production_v2_corrected --json | \
  python3 -c "import sys,json; size_gb=json.load(sys.stdin)['bytes']/1024**3; print(f'Cost: ${size_gb*0.015:.2f}/month')"
```

## Troubleshooting

### Backup Failed - Check Logs
```bash
# View last 50 lines of cron log
tail -50 logs/backup-cron-v2.log

# View full backup script log
cat logs/backup_v2.log

# View rclone log
tail -100 logs/rclone-backup-v2.log
```

### kubectl cp Errors
The backup script handles kubectl cp stderr noise gracefully. Even if you see error messages like:
```
error: error reading from error stream: read message: %!w(<nil>)
```

The script verifies file size after download. If the file exists and has content, the download succeeded.

### Cron Not Running
```bash
# On macOS, cron requires Full Disk Access permission
# System Preferences → Security & Privacy → Privacy → Full Disk Access
# Add /usr/sbin/cron

# Restart cron service (may require reboot)
sudo launchctl stop com.vix.cron
sudo launchctl start com.vix.cron
```

### B2 Upload Failures
```bash
# Check network connectivity
ping -c 3 api.backblazeb2.com

# Verify rclone config
rclone config show b2

# Test B2 connection
rclone lsd b2:

# Manual retry
./scripts/backup_checkpoints_v2.sh
```

### Disk Space Issues
```bash
# Check available space
df -h /Users/alexanderhuth/samsung-to-kaggle

# Remove old checkpoints (CAREFUL!)
# Only remove if confirmed backed up to B2
rm checkpoints/production_v2_corrected/step_5791
```

## Files Created

- `scripts/backup_checkpoints_v2.sh` - Main backup script (new)
- `/tmp/trm_v2_crontab.txt` - Cron job definition (new)
- `logs/backup-cron-v2.log` - Cron execution log (auto-created)
- `logs/backup_v2.log` - Backup script log (auto-created)
- `logs/download_v2.log` - Download details log (auto-created)
- `logs/rclone-backup-v2.log` - Rclone upload log (auto-created)

## Cost Breakdown

### Current (1 checkpoint)
- **Storage**: 2.2GB × $0.015/GB/month = **$0.03/month**
- **Egress**: Unlimited (included)
- **API calls**: ~$0.001/month
- **Total**: ~**$0.03/month**

### At Completion (10 checkpoints)
- **Storage**: ~23GB × $0.015/GB/month = **$0.35/month**
- **Egress**: Unlimited (included)
- **API calls**: ~$0.01/month
- **Total**: ~**$0.36/month**

## Related Documentation

- Main backup guide: `docs/checkpoint-backup-guide.md`
- Backup status: `docs/checkpoint-backup-status.md`
- Old run backup: `checkpoints/production/` (step_181190)
- Training guide: `docs/full-training-guide.md`

## Next Steps

1. **Monitor training progress**
   - Check W&B dashboard regularly
   - Watch for loss convergence and pass@K improvements

2. **Wait for completion** (~3 days)
   - Final checkpoint: step_361049
   - Automatic backups will continue every 6 hours

3. **After training completes**:
   - Identify best checkpoint (highest pass@K)
   - Package for Kaggle: `./scripts/package_kaggle_weights.sh checkpoints/production_v2_corrected/step_XXXXX kaggle_trm_weights`
   - Upload to Kaggle and submit

## Notes

- **Old run checkpoints** remain in `checkpoints/production/` (step_181190) and `b2:trm-arc2-checkpoints/production` for reference
- **Cron jobs run in user context** - if you log out, backups may not run. Consider using `launchd` for persistent background jobs on macOS.
- **kubectl authentication** must remain valid for automated backups to work
- **Network connectivity** required for both kubectl (cluster access) and rclone (B2 upload)
