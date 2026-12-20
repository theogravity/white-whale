#!/bin/bash
# Step 1 of plans/prompt-sync-diet.md: one cold ~196k prompt on production under nsys with memory/sync backtraces,
# 6 s window from +5 s. usage: attrib.sh LABEL [ENV=VAL...]. Captures stay in /tmp/ww-sd/nsys (they embed the key).
D=$(cd "$(dirname "$0")" && pwd)
export WW_ENV_FILE=${WW_ENV_FILE:-$(sed -n 's/^WW_ENV_FILE=//p' /home/theo/llm/white-whale/deploy/.env | sed "s|^~|$HOME|")} WW_PROD_REPO=/home/theo/llm/white-whale
label=${1:-A1}; shift
export WW_BENCH_OUT=$D/$label WW_IMAGE=${WW_IMAGE:-white-whale:latest} STOP_PRODUCTION=1
mkdir -p "$WW_BENCH_OUT" /tmp/ww-sd/nsys
source "$D/../../../harness/lib.sh"
gpu_lock_take 600 || exit 75
install_restore_trap
M=$OUT/$label.meta
echo "image=$WW_IMAGE env=[$*] power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap) xid_before $(xid_count) $(date -Is)" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i 1,2 >> "$M"
export WW_EXTRA_COMPOSE="-f $D/nsys-bt.yml"
server_up WW_NVTX=1 WW_PREFILL_TIMING=1 "$@" || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid $(xid_count)" >> "$M"
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
NS=/opt/nsys/target-linux-x64/nsys
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,602042 > "$OUT/$label.jsonl" 2> "$OUT/$label.err" &
cp=$!
sleep "${DELAY:-5}"
echo "nsys_start $(date -Is)" >> "$M"
docker exec "$SERVICE" $NS start --session=ds4 --sample=none -o "/out/$label" --force-overwrite=true >> "$OUT/$label.nsys.log" 2>&1
sleep "${DUR:-6}"
docker exec "$SERVICE" $NS stop --session=ds4 >> "$OUT/$label.nsys.log" 2>&1
echo "nsys_stop $(date -Is)" >> "$M"
wait $cp
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics.json" 2>/dev/null || true
docker logs -t "$SERVICE" > "$OUT/$label.server.log" 2>&1 || true
scrub_key "$OUT/$label.server.log" "$OUT/$label.metrics.json"
gzip -f "$OUT/$label.server.log"
server_down
echo "done $(date -Is) xid_after $(xid_count)" >> "$M"
