#!/bin/bash
# One arm of plans/owner-chain-fusion.md: arm.sh LABEL t|n [ENV=VAL...]; PLAN=1 planning, BIG=1 505k (ONLY505=1:
# without the four 60k / 196k prompts); t = timed
# prompts, n = nsys 196k capture. Nested under session.sh. Adapted from session cold-prefetch-copy-hide's arm.sh.
D=$(cd "$(dirname "$0")" && pwd)
# No arm inherits another's value of the candidate flag (session prompt-mirror-h, "Things that went wrong"):
# each arm is its own process, and the name is cleared before the arm's own settings are applied.
unset WW_PROMPT_FUSE_CHAIN
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; mode=$2; shift 2
M=$OUT/$label.meta
x0=$(xid_count)
echo "label=$label mode=$mode image=$WW_IMAGE env=[$*] plan=${PLAN:-0} big=${BIG:-0} start=$(date -Is)" >> "$M"
echo "power_cap=$(cat /sys/class/hwmon/hwmon5/power1_cap) xid_before=$x0" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i 1,2 >> "$M"
[ "$mode" = n ] && export WW_EXTRA_COMPOSE="-f $D/nsys-light.yml"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 -i 1,2 -f "$OUT/$label.vram"
extra=(); [ "$mode" = n ] && extra=(WW_NVTX=1 WW_PREFILL_TIMING=1)   # chunk windows for nsys_prefill.py
server_up "${extra[@]}" "$@" || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid=$(xid_count) flag=${WW_PROMPT_FUSE_CHAIN:-unset}" >> "$M"
ww_curl -s "$BASE/admin/flags" > "$OUT/$label.flags.json" 2>/dev/null
# The engine must see the arm's value (run 2 of this session: the harness override did not pass the new name, so
# X1 and N1 of run 2 ran with the flag off). Unset in the arm = the engine's value is empty.
want=""; for kv in "$@"; do case $kv in WW_PROMPT_FUSE_CHAIN=*) want=${kv#*=} ;; esac; done
got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get("WW_PROMPT_FUSE_CHAIN", "?"))' "$OUT/$label.flags.json")
echo "engine WW_PROMPT_FUSE_CHAIN=[$got] want=[$want]" >> "$M"
[ "$got" = "$want" ] || { echo "flag_mismatch $(date -Is)" >> "$M"; server_down; exit 6; }
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-before.json" 2>/dev/null
echo "prompts_start $(date -Is)" >> "$M"
if [ "$mode" = t ]; then
    measure_begin "$label"
    small=(19000,602041 62000,602042 19000,5817 62000,5818); [ "${ONLY505:-0}" = 1 ] && small=()   # ONLY505=1: the 505k prompt alone
    for c in "${small[@]}"; do
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only $c >> "$OUT/$label.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed $c" >> "$M"
    done
    [ "${BIG:-0}" = 1 ] && { python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 160000,602043 >> "$OUT/$label-505k.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed 505k" >> "$M"; }
    measure_end
    echo "prompts_end $(date -Is)" >> "$M"
    ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-prompts.json" 2>/dev/null
    if [ "${PLAN:-0}" = 1 ]; then
        echo "plan_start $(date -Is)" >> "$M"
        python3 "$REPO/tools/app_build.py" --base "$BASE" --tasks planning > "$OUT/$label-plan.jsonl" 2> "$OUT/$label-plan.err" || echo "plan_failed" >> "$M"
        echo "plan_end $(date -Is)" >> "$M"
    fi
else
    NS=/opt/nsys/target-linux-x64/nsys
    python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,700001 > "$OUT/$label.jsonl" 2> "$OUT/$label.err" &
    cp=$!
    sleep 5
    echo "nsys_start $(date -Is)" >> "$M"
    docker exec "$SERVICE" $NS start --session=ds4 --sample=none -o "/out/$label" --force-overwrite=true >> "$OUT/$label.nsys.log" 2>&1
    sleep 8
    docker exec "$SERVICE" $NS stop --session=ds4 >> "$OUT/$label.nsys.log" 2>&1
    echo "nsys_stop $(date -Is)" >> "$M"
    wait $cp
fi
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-after.json" 2>/dev/null
docker logs -t "$SERVICE" > "$OUT/$label.server.log" 2>&1 || true
scrub_key "$OUT/$label.server.log" "$OUT"/$label.metrics-*.json "$OUT/$label.flags.json"
grep -E "$FATAL_RE" "$OUT/$label.server.log" | head -3 >> "$M"
server_down
x1=$(xid_count)
echo "done $(date -Is) xid_after=$x1" >> "$M"
[ "$x1" = "$x0" ] || { echo "XID $x0 -> $x1" >> "$M"; touch "$OUT/FAULT-$label"; exit 5; }
grep -qE "$FATAL_RE" "$OUT/$label.server.log" && { touch "$OUT/FAULT-$label"; exit 5; }
exit 0
