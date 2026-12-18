#!/bin/bash
# Held-engine runtime sweep of plans/owner-window-critical-path.md (step 1): one boot of the candidate image with the
# production settings, a 5k warm-up, then per arm: POST /admin/flags/reset, POST the arm's flags, two cold ~60k prompts
# with fresh seeds (timed window). usage: held.sh LABEL ARM... where ARM = NAME[:FLAG=VAL,...]; nested under session.sh.
D=$(cd "$(dirname "$0")" && pwd)
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; shift
M=$OUT/$label.meta
x0=$(xid_count)
echo "label=$label image=$WW_IMAGE arms=[$*] start=$(date -Is)" >> "$M"
echo "power_cap=$(cat /sys/class/hwmon/hwmon5/power1_cap) xid_before=$x0" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i 1,2 >> "$M"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 500 -i 1,2 -f "$OUT/$label.vram"
server_up || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid=$(xid_count)" >> "$M"
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
post() { ww_curl -s -X POST -H 'Content-Type: application/json' "$BASE$1" -d "$2"; echo; }
seed=711000
for arm in "$@"; do
    name=${arm%%:*}; flags=""; [ "$arm" != "$name" ] && flags=${arm#*:}
    post /admin/flags/reset '{}' >> "$OUT/$label.flags.log"
    if [ -n "$flags" ]; then
        body=$(python3 -c 'import json,sys; print(json.dumps({"set": dict(kv.split("=",1) for kv in sys.argv[1].split(","))}))' "$flags")
        echo "$name $body" >> "$OUT/$label.flags.log"
        post /admin/flags "$body" >> "$OUT/$label.flags.log"
    fi
    ww_curl -s "$BASE/admin/flags" > "$OUT/$label.$name.flags.json"
    ww_curl -s "$BASE/metrics" > "$OUT/$label.$name.metrics-before.json" 2>/dev/null
    measure_begin "$label-$name"
    for i in 1 2; do
        seed=$((seed + 1))
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 19000,$seed \
            | python3 -c 'import json,sys
for l in sys.stdin:
    if l.startswith("{"):
        d=json.loads(l); d["arm"]=sys.argv[1]; print(json.dumps(d))' "$name" >> "$OUT/$label.jsonl" 2>> "$OUT/$label.err" \
            || echo "prompt_failed $name $seed" >> "$M"
    done
    measure_end
    ww_curl -s "$BASE/metrics" > "$OUT/$label.$name.metrics-after.json" 2>/dev/null
done
post /admin/flags/reset '{}' >> "$OUT/$label.flags.log"
docker logs -t "$SERVICE" > "$OUT/$label.server.log" 2>&1 || true
scrub_key "$OUT/$label.server.log" "$OUT"/$label.*.json "$OUT/$label.flags.log"
grep -E "$FATAL_RE" "$OUT/$label.server.log" | head -3 >> "$M"
server_down
x1=$(xid_count)
echo "done $(date -Is) xid_after=$x1" >> "$M"
[ "$x1" = "$x0" ] || { echo "XID $x0 -> $x1" >> "$M"; touch "$OUT/FAULT-$label"; exit 5; }
grep -qE "$FATAL_RE" "$OUT/$label.server.log" && { touch "$OUT/FAULT-$label"; exit 5; }
exit 0
