#!/bin/bash
# Run Q after the A / P session: 413f851 with the 12-16 matrix's context order (4k, 25k, 32k, 128k, 400k).
# Keeps the A / P session's start / end records under an "ap-" prefix first.
D=$(cd "$(dirname "$0")" && pwd)
while kill -0 "$1" 2>/dev/null; do sleep 10; done
for f in host-facts-start.txt host-facts-end.txt host-settings-start.txt host-settings-end.txt X0; do
    [ -e "$D/$f" ] && cp -a "$D/$f" "$D/ap-$f"
done
OFF="WW_PROMPT_SYNC_DIET=0 WW_PROMPT_FUSE_CHAIN=0 WW_ROUTE_READ_SM=0 WW_HOT_BEFORE_COLD=0 WW_X_PUSH_EARLY=0 WW_DEFER_CHECKPOINT_DECODER=0 WW_Q_EPILOGUE_BF16=0"
RUNS=Q IMAGE_Q=white-whale:413f851 ARM_Q="$OFF" CONTEXTS="4k:112 25k:700 32k:894 128k:3360 400k:10080" env -u SHELLOPTS bash "$D/queue.sh"
