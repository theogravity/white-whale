#!/bin/bash
# Step 1 of plans/cold-prefetch-copy-hide.md: one cold ~196k prompt on production under nsys (8 s window), then one
# untraced cold ~196k for the host split. usage: prof.sh LABEL [ENV=VAL...]; WW_IMAGE, WW_BENCH_OUT set by the caller.
D=$(cd "$(dirname "$0")" && pwd)
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; shift
NS=/opt/nsys/target-linux-x64/nsys
echo "power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap) xid_before $(xid_count) $(date -Is)" >> "$OUT/$label.meta"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i 1,2 >> "$OUT/$label.meta"
export WW_EXTRA_COMPOSE="-f $D/nsys-light.yml"
server_up WW_NVTX=1 WW_PREFILL_TIMING=1 "$@" || exit 1
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid $(xid_count)" >> "$OUT/$label.meta"
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
measure_begin "$label"
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,602042 > "$OUT/$label-n.jsonl" 2> "$OUT/$label-n.err" &
cp=$!
sleep "${DELAY:-5}"
echo "nsys_start $(date -Is)" >> "$OUT/$label.meta"
docker exec "$SERVICE" $NS start --session=ds4 --sample=none -o "/out/$label" --force-overwrite=true >> "$OUT/$label.nsys.log" 2>&1
sleep "${DUR:-8}"
docker exec "$SERVICE" $NS stop --session=ds4 >> "$OUT/$label.nsys.log" 2>&1
echo "nsys_stop $(date -Is)" >> "$OUT/$label.meta"
wait $cp
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,5818 > "$OUT/$label-t.jsonl" 2> "$OUT/$label-t.err"
measure_end
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics.json" 2>/dev/null || true
docker logs -t "$SERVICE" > "$OUT/$label.server.log" 2>&1 || true
scrub_key "$OUT/$label.server.log" "$OUT/$label.metrics.json"
server_down
echo "done $(date -Is) xid_after $(xid_count)" >> "$OUT/$label.meta"
