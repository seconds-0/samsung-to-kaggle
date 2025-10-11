# Docker Hub Migration Plan

## Overview
Migrating from GitHub Container Registry (GHCR) to Docker Hub to avoid layer size limits and disk space issues.

## Steps Completed
- ✅ Created Docker Hub workflow (`.github/workflows/build-dockerhub.yml`)
- ✅ Created simplified Dockerfile for Docker Hub (`Dockerfile.dockerhub`)
- ✅ Updated Kaggle kernel metadata

## Steps Remaining

### 1. Set up Docker Hub Account
- Create account at https://hub.docker.com
- Create repository: `domusmagna/trm-arc2-kaggle`

### 2. Add GitHub Secrets
Add these secrets to your GitHub repository:
- `DOCKERHUB_USERNAME`: Your Docker Hub username
- `DOCKERHUB_TOKEN`: Your Docker Hub access token

### 3. Test Docker Hub Build
```bash
# Trigger the new workflow
gh workflow run build-dockerhub.yml
```

### 4. Update Kaggle Kernel
The kernel will automatically use the new Docker Hub image once it's built.

## Benefits of Docker Hub
- No 10GB layer size limit (unlike GHCR)
- More reliable for large images
- Better caching
- No disk space issues on runners

## Rollback Plan
If Docker Hub doesn't work, we can:
1. Revert to GHCR workflow
2. Use multi-stage builds to reduce image size
3. Consider self-hosted runners
