#!/bin/bash
# Download TRM training checkpoints from CoreWeave cluster
# Usage:
#   ./scripts/download_checkpoints.sh latest          # Download most recent checkpoint only
#   ./scripts/download_checkpoints.sh milestone       # Download key milestone checkpoints
#   ./scripts/download_checkpoints.sh all             # Download ALL checkpoints (large!)
#   ./scripts/download_checkpoints.sh step_<N>        # Download specific checkpoint by step number
#
# Environment variables:
#   POD_NAME          Override pod name (default: auto-detect)
#   KUBE_NAMESPACE    Kubernetes namespace for kubectl calls (default: current context ns)
#   FORCE_DOWNLOAD    Set to 1 to re-download existing checkpoints

set -euo pipefail

# Configuration
# Namespace support for kubectl
KUBE_NAMESPACE="${KUBE_NAMESPACE:-}"
# Auto-detect pod name with env fallback
if [ -z "${POD_NAME:-}" ]; then
    if [ -n "$KUBE_NAMESPACE" ]; then
        POD_NAME="$(kubectl -n "$KUBE_NAMESPACE" get pods -l app=trm-production-docker -o name 2>/dev/null | grep master | head -n1 | sed 's|pod/||' || true)"
    else
        POD_NAME="$(kubectl get pods -l app=trm-production-docker -o name 2>/dev/null | grep master | head -n1 | sed 's|pod/||' || true)"
    fi
fi
REMOTE_DIR="/workspace/checkpoints/production"
LOCAL_DIR="checkpoints/production"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
info() { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }

# kubectl wrapper with optional namespace support
kubectl_cmd() {
    if [ -n "$KUBE_NAMESPACE" ]; then
        kubectl -n "$KUBE_NAMESPACE" "$@"
    else
        kubectl "$@"
    fi
}

# kubectl cp wrapper: suppress noisy 'Removing leading' warning without
# converting success to failure under 'set -o pipefail'.
kubectl_cp() {
    kubectl_cmd cp "$@" 2> >(grep -v 'Removing leading' >&2)
}

# Compute and log SHA256 checksum
print_checksum() {
    local checkpoint=$1
    if [ -f "$REPO_ROOT/$LOCAL_DIR/$checkpoint" ]; then
        info "Computing SHA256 checksum..."
        local sha256
        if command -v shasum >/dev/null 2>&1; then
            sha256="$(shasum -a 256 "$REPO_ROOT/$LOCAL_DIR/$checkpoint" | awk '{print $1}')"
        else
            sha256="$(sha256sum "$REPO_ROOT/$LOCAL_DIR/$checkpoint" | awk '{print $1}')"
        fi
        success "SHA256: ${sha256:0:16}..."

        # Log to checksums file
        mkdir -p "$REPO_ROOT/checkpoints"
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $checkpoint $sha256" >> "$REPO_ROOT/checkpoints/checksums.txt"
    fi
}

# Verify kubectl access
check_cluster_access() {
    # Check kubectl is installed
    if ! command -v kubectl &>/dev/null; then
        error "kubectl not found. Install: https://kubernetes.io/docs/tasks/tools/"
    fi

    # Verify pod name was detected/provided
    if [ -z "$POD_NAME" ]; then
        error "Could not auto-detect pod. Set POD_NAME environment variable or check cluster access."
    fi

    info "Using pod: $POD_NAME"
    info "Verifying cluster access..."

    if ! kubectl_cmd get pod "$POD_NAME" &>/dev/null; then
        error "Cannot access pod $POD_NAME. Is the cluster accessible?"
    fi

    success "Cluster access verified"
}

# Get list of available checkpoints (sorted)
list_checkpoints() {
    info "Querying available checkpoints..."
    kubectl_cmd exec "$POD_NAME" -- bash -c "cd $REMOTE_DIR && ls -1 step_* 2>/dev/null | LC_ALL=C sort -V || true"
}

# Download a single checkpoint with its evaluator output
download_checkpoint() {
    local step_name=$1
    local step_num="${step_name#step_}"

    info "Downloading checkpoint: $step_name"

    # Create local directory
    mkdir -p "$REPO_ROOT/$LOCAL_DIR"

    # Download checkpoint file (2.3GB)
    if [ -f "$REPO_ROOT/$LOCAL_DIR/$step_name" ] && [ "$FORCE_DOWNLOAD" != "1" ]; then
        info "  - Model weights already exist locally (skipping)"
        info "    Use FORCE_DOWNLOAD=1 to re-download"
    else
        info "  - Downloading model weights (2.3GB)..."
        local tmpfile="$REPO_ROOT/$LOCAL_DIR/.${step_name}.tmp.$$"
        if kubectl_cp "$POD_NAME:$REMOTE_DIR/$step_name" "$tmpfile"; then
            mv "$tmpfile" "$REPO_ROOT/$LOCAL_DIR/$step_name"
            success "  ✓ Model weights downloaded"
            print_checksum "$step_name"
        else
            rm -f "$tmpfile" || true
            warn "  ✗ Model weights download failed"
        fi
    fi

    # Download evaluator output
    local eval_dir="evaluator_ARC_step_${step_num}"
    if [ -d "$REPO_ROOT/$LOCAL_DIR/$eval_dir" ] && [ "$FORCE_DOWNLOAD" != "1" ]; then
        info "  - Evaluator output already exists locally (skipping)"
    elif kubectl_cmd exec "$POD_NAME" -- test -d "$REMOTE_DIR/$eval_dir" 2>/dev/null; then
        info "  - Downloading evaluator output (~500KB)..."
        local tmpdir="$REPO_ROOT/$LOCAL_DIR/.${eval_dir}.tmp.$$"
        rm -rf "$tmpdir" || true
        if kubectl_cp "$POD_NAME:$REMOTE_DIR/$eval_dir" "$tmpdir"; then
            if [ -n "$eval_dir" ]; then
                rm -rf "$REPO_ROOT/$LOCAL_DIR/$eval_dir" || true
            fi
            mv "$tmpdir" "$REPO_ROOT/$LOCAL_DIR/$eval_dir"
            success "  ✓ Evaluator output downloaded"
        else
            rm -rf "$tmpdir" || true
            warn "  ✗ Evaluator output download failed"
        fi
    else
        warn "  ✗ No evaluator output found for $step_name"
    fi

    success "Checkpoint $step_name complete"
}

# Download config files (once)
download_configs() {
    info "Downloading config files..."
    mkdir -p "$REPO_ROOT/$LOCAL_DIR"

    for file in all_config.yaml trm.py losses.py; do
        if [ ! -f "$REPO_ROOT/$LOCAL_DIR/$file" ]; then
            info "  - Downloading $file..."
            kubectl_cp "$POD_NAME:$REMOTE_DIR/$file" "$REPO_ROOT/$LOCAL_DIR/$file" || true
        else
            info "  - $file already exists locally"
        fi
    done

    success "Config files downloaded"
}

# Download latest checkpoint only
download_latest() {
    info "Finding latest checkpoint..."
    local latest
    latest="$(kubectl_cmd exec "$POD_NAME" -- bash -c "cd $REMOTE_DIR && ls -1 step_* 2>/dev/null | LC_ALL=C sort -V | tail -1")"

    if [ -z "$latest" ]; then
        error "No checkpoints found on cluster"
    fi

    info "Latest checkpoint: $latest"
    download_configs
    download_checkpoint "$latest"

    # Show disk usage
    info ""
    info "Local checkpoint storage:"
    du -sh "$REPO_ROOT/$LOCAL_DIR"
}

# Download milestone checkpoints (key training stages)
download_milestones() {
    info "Downloading milestone checkpoints..."
    info "Milestones: ~18k, ~90k, ~180k, ~270k, ~361k (final)"

    download_configs

    # Get all available checkpoints
    local all_checkpoints
    all_checkpoints="$(kubectl_cmd exec "$POD_NAME" -- bash -c "cd $REMOTE_DIR && ls -1 step_* 2>/dev/null | LC_ALL=C sort -V")"

    # Define milestone step ranges (±5000 steps tolerance)
    local milestones=(18000 90000 180000 270000 361000)
    local tolerance=5000

    for milestone in "${milestones[@]}"; do
        info ""
        info "Looking for checkpoint near $milestone steps..."

        # Find closest checkpoint to this milestone
        local closest=""
        local min_diff=999999

        while IFS= read -r ckpt; do
            local step_num="${ckpt#step_}"
            local diff=$((step_num - milestone))
            [ $diff -lt 0 ] && diff=$((diff * -1))

            if [ $diff -lt $min_diff ] && [ $diff -le $tolerance ]; then
                min_diff=$diff
                closest="$ckpt"
            fi
        done <<< "$all_checkpoints"

        if [ -n "$closest" ]; then
            info "  Found: $closest (${min_diff} steps from target)"
            download_checkpoint "$closest"
        else
            warn "  No checkpoint found within $tolerance steps of $milestone"
        fi
    done

    success ""
    success "Milestone checkpoints downloaded"

    # Show disk usage
    info ""
    info "Local checkpoint storage:"
    du -sh "$REPO_ROOT/$LOCAL_DIR"
}

# Download all checkpoints (warning: large!)
download_all() {
    warn "WARNING: This will download ALL checkpoints (~2.3GB each)"
    warn "Expected total size at completion: ~47GB"

    read -r -p "Continue? (yes/no): " confirm
    if [ "$confirm" != "yes" ]; then
        info "Aborted"
        exit 0
    fi

    info ""
    info "Downloading all checkpoints..."

    download_configs

    local all_checkpoints
    all_checkpoints="$(list_checkpoints)"
    local count=0

    while IFS= read -r ckpt; do
        [ -z "$ckpt" ] && continue
        count=$((count + 1))
        info ""
        info "Checkpoint $count:"
        download_checkpoint "$ckpt"
    done <<< "$all_checkpoints"

    success ""
    success "All checkpoints downloaded ($count total)"

    # Show disk usage
    info ""
    info "Local checkpoint storage:"
    du -sh "$REPO_ROOT/$LOCAL_DIR"
}

# Download specific checkpoint by step number
download_specific() {
    local step_name=$1

    # Validate format
    if [[ ! "$step_name" =~ ^step_[0-9]+$ ]]; then
        error "Invalid step format. Use: step_<N> (e.g., step_90595)"
    fi

    # Check if exists remotely
    if ! kubectl_cmd exec "$POD_NAME" -- test -f "$REMOTE_DIR/$step_name" 2>/dev/null; then
        error "Checkpoint $step_name not found on cluster"
    fi

    download_configs
    download_checkpoint "$step_name"
}

# Show usage
usage() {
    cat << EOF
Usage: $0 <command>

Commands:
  latest          Download most recent checkpoint only (~2.3GB)
  milestone       Download key milestone checkpoints (~10-15GB total)
  all             Download ALL checkpoints (⚠️  ~47GB at completion)
  step_<N>        Download specific checkpoint by step number
  list            List available checkpoints on cluster
  help            Show this help message

Examples:
  $0 latest              # Quick backup of current progress
  $0 milestone           # Download checkpoints at 18k, 90k, 180k, 270k, 361k
  $0 step_90595          # Download specific checkpoint
  $0 all                 # Full backup (large!)

  # Advanced usage
  POD_NAME=my-pod $0 latest                    # Override pod name
  FORCE_DOWNLOAD=1 $0 step_90595               # Re-download existing checkpoint

  Environment Variables:
  POD_NAME          Override auto-detected pod name
  KUBE_NAMESPACE    Kubernetes namespace for kubectl calls
  FORCE_DOWNLOAD    Set to 1 to re-download existing checkpoints

Downloaded checkpoints are saved to: $LOCAL_DIR/
SHA256 checksums are logged to: checkpoints/checksums.txt
EOF
}

# Main
main() {
    cd "$REPO_ROOT"

    if [ $# -eq 0 ]; then
        usage
        exit 1
    fi

    local command=$1

    case "$command" in
        latest)
            check_cluster_access
            download_latest
            ;;
        milestone)
            check_cluster_access
            download_milestones
            ;;
        all)
            check_cluster_access
            download_all
            ;;
        list)
            check_cluster_access
            info "Available checkpoints on cluster:"
            list_checkpoints
            ;;
        step_*)
            check_cluster_access
            download_specific "$command"
            ;;
        help|--help|-h)
            usage
            ;;
        *)
            error "Unknown command: $command"
            usage
            exit 1
            ;;
    esac
}

main "$@"
