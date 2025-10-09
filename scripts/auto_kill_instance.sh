#!/usr/bin/env bash
#
# Auto-kill Prime Intellect instance after specified duration
# Usage: ./auto_kill_instance.sh <POD_ID> <DURATION_MINUTES>
#
set -euo pipefail

POD_ID="${1:-}"
DURATION_MINUTES="${2:-30}"
PI_TOKEN="${PI_TOKEN:-}"

if [ -z "$POD_ID" ]; then
    echo "Usage: $0 <POD_ID> [DURATION_MINUTES]"
    echo "Example: $0 b948c6c4b22048cfbb8563f5e2594473 30"
    exit 1
fi

if [ -z "$PI_TOKEN" ]; then
    echo "ERROR: PI_TOKEN environment variable not set. Export PI_TOKEN before running." >&2
    exit 1
fi

DURATION_SECONDS=$((DURATION_MINUTES * 60))

echo "========================================"
echo "Auto-Kill Timer Started"
echo "========================================"
echo "Pod ID: $POD_ID"
echo "Duration: $DURATION_MINUTES minutes ($DURATION_SECONDS seconds)"
echo "Will terminate at: $(date -v +${DURATION_MINUTES}M '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d "+${DURATION_MINUTES} minutes" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo 'N/A')"
echo "========================================"
echo ""

# Sleep for the duration
echo "Sleeping for $DURATION_MINUTES minutes..."
sleep $DURATION_SECONDS

echo ""
echo "========================================"
echo "Time's up! Terminating instance..."
echo "========================================"

# Delete the pod
RESPONSE=$(curl -s -X DELETE \
  -H "Authorization: Bearer $PI_TOKEN" \
  https://api.primeintellect.ai/api/v1/pods/$POD_ID)

echo "API Response: $RESPONSE"

# Check if successful
if echo "$RESPONSE" | grep -q '"status"'; then
    echo "✅ Instance terminated successfully!"
    echo "Total runtime: $DURATION_MINUTES minutes"
    echo "Approximate cost: \$$(echo "scale=2; 7.56 * $DURATION_MINUTES / 60" | bc) (at \$7.56/hr)"
else
    echo "⚠️  Termination may have failed. Check Prime Intellect dashboard:"
    echo "   https://app.primeintellect.ai/dashboard"
fi

echo ""
echo "Done!"
