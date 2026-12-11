#!/usr/bin/env bash
# T4 retry: allocate + launch full deploy if possible; report status.
# Exit 0 = still unavailable, exit 2 = session ready (deploy launched),
# exit 3 = session exists already (nothing to do).
# Lives in the repo (scripts/) because /tmp is volatile across days.
set -u
cd "$(dirname "$0")/.."
if colab sessions 2>&1 | grep -q 'touka-t4'; then
    echo "READY-EXISTS: touka-t4 already running; deploy should be in progress"
    exit 3
fi
out=$(colab run --gpu T4 --session touka-t4 --keep --timeout 120 \
    colab/deploy_launch.py 2>&1)
if echo "$out" | grep -q 'Session READY'; then
    echo "READY: $(echo "$out" | tail -3)"
    exit 2
fi
echo "UNAVAILABLE: $(echo "$out" | grep -o 'Service Unavailable' | head -1) $(date +%H:%M)"
exit 0
