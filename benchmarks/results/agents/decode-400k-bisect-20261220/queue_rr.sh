#!/bin/bash
# Run R after Q: 413f851, the check's context order, Engram shards re-read into the page cache after each prime (REWARM=1).
# Keeps the Q session's start / end records under a "q-" prefix first.
D=$(cd "$(dirname "$0")" && pwd)
while kill -0 "$1" 2>/dev/null; do sleep 10; done
for f in host-facts-start.txt host-facts-end.txt host-settings-start.txt host-settings-end.txt X0; do
    [ -e "$D/$f" ] && cp -a "$D/$f" "$D/q-$f"
done
OFF="WW_PROMPT_SYNC_DIET=0 WW_PROMPT_FUSE_CHAIN=0 WW_ROUTE_READ_SM=0 WW_HOT_BEFORE_COLD=0 WW_X_PUSH_EARLY=0 WW_DEFER_CHECKPOINT_DECODER=0 WW_Q_EPILOGUE_BF16=0"
RUNS=R IMAGE_R=white-whale:413f851 ARM_R="$OFF" REWARM=1 env -u SHELLOPTS bash "$D/queue_r.sh"
