#!/bin/bash
# Plan §6 part A (session request-fixed-cost): one held boot of WW_IMAGE with production settings + pins + ALL5, then
# probe.py's runtime arms (whole-request timing, then two concurrent cold 60k prompts). Holds the GPU lock, stops
# production, restores it at the end (restore trap). usage: hold.sh (WW_IMAGE, WW_BENCH_OUT set by the caller)
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE}" "${WW_BENCH_OUT:?set WW_BENCH_OUT}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
x0=$(xid_count)
log "hold start image $WW_IMAGE xid $x0 power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null)"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i "${WW_GPUS:-1,2}" >> "$OUT/session.log"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 -i "${WW_GPUS:-1,2}" -f "$OUT/hold.vram"
server_up WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1 WW_X_PUSH_EARLY=2 || { log "boot failed"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
log "booted xid $(xid_count)"
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/hold.warm" 2>&1
measure_begin probe
python3 "$D/probe.py" --base "$BASE" --out "$OUT/probe.jsonl" C1:0 X1:1 C2:0 X2:1 C3:0 2> "$OUT/probe.err"; rc=$?
measure_end
log "probe rc=$rc"
measure_begin pair
python3 "$D/probe.py" --base "$BASE" --out "$OUT/pair.jsonl" --pair PC1:0 PX:1 PC2:0 2>> "$OUT/probe.err"; rc2=$?
measure_end
log "pair rc=$rc2"
ww_curl -s "$BASE/metrics" > "$OUT/hold.metrics-after.json" 2>/dev/null
docker logs -t "$SERVICE" > "$OUT/hold.server.log" 2>&1 || true
scrub_key "$OUT/hold.server.log" "$OUT/hold.metrics-after.json"
grep -E "$FATAL_RE" "$OUT/hold.server.log" | head -3 | tee -a "$OUT/session.log"
server_down
log "hold end xid $(xid_count)"
[ "$(xid_count)" = "$x0" ] || { log "XID"; exit 5; }
