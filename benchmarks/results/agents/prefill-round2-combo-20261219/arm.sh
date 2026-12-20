#!/bin/bash
# One cold-boot arm of benchmarks/harness/plans/prefill-round2-combo.md (from sessions owner-chain-fusion and
# owner-window-critical-path): arm.sh LABEL [ENV=VAL...]. BIG=1 adds the 505k prompt, PLAN=1 the planning run (VERIFY=1:
# WW_ROUTE_READ_SM=verify through /admin/flags first), PLAN_ONLY=1 planning without the timed prompts (the traced
# identity boots). Nested under session.sh, one process per arm.
D=$(cd "$(dirname "$0")" && pwd)
# The four levers under test: cleared before the arm's own settings (no arm inherits another's value; lib.sh
# apply_env also undoes earlier calls), then checked against the engine's /admin/flags after the boot.
LEVERS=(WW_PROMPT_SYNC_DIET WW_PROMPT_FUSE_CHAIN WW_ROUTE_READ_SM WW_HOT_BEFORE_COLD)
unset "${LEVERS[@]}"
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; shift
M=$OUT/$label.meta
x0=$(xid_count)
echo "label=$label image=$WW_IMAGE env=[$*] plan=${PLAN:-0} verify=${VERIFY:-0} big=${BIG:-0} start=$(date -Is)" >> "$M"
echo "power_cap=$(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) xid_before=$x0" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i "${WW_GPUS:-1,2}" >> "$M"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 -i "${WW_GPUS:-1,2}" -f "$OUT/$label.vram"
server_up "$@" || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid=$(xid_count)" >> "$M"
# Every lever's engine value must equal the arm's (unset in the arm = empty): sessions owner-chain-fusion and
# owner-window run 2 booted their candidates flag-off without noticing.
ww_curl -s "$BASE/admin/flags" > "$OUT/$label.flags.json" 2>/dev/null
for n in "${LEVERS[@]}"; do
    want=""; for kv in "$@"; do case $kv in "$n="*) want=${kv#*=} ;; esac; done
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] want=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "flag_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
# The prompt-exchange slice counts stay at production's values in every arm: the fusion's deferral needs them
# (review 2026-12-19, B-v); nothing in this session flips them at runtime.
for n in WW_WOB_SLICES WW_COLLECT_SLICES WW_ENGRAM_RETURN_SLICES; do
    want=$(sed -n "s/^$n=//p" "$REPO/benchmarks/harness/production.env")
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] production=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "slice_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-before.json" 2>/dev/null
echo "prompts_start $(date -Is)" >> "$M"
if [ "${PLAN_ONLY:-0}" != 1 ]; then
    measure_begin "$label"
    # The prompts.sh items (<words>,<seed>) of session cmp-1214: ~60k and ~196k, two seeds each; ~505k with BIG=1.
    for c in 19000,602041 62000,602042 19000,5817 62000,5818; do
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only $c >> "$OUT/$label.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed $c" >> "$M"
    done
    [ "${BIG:-0}" = 1 ] && { python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 160000,602043 >> "$OUT/$label-505k.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed 505k" >> "$M"; }
    measure_end
fi
echo "prompts_end $(date -Is)" >> "$M"
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-prompts.json" 2>/dev/null
if [ "${PLAN:-0}" = 1 ] || [ "${PLAN_ONLY:-0}" = 1 ]; then
    if [ "${VERIFY:-0}" = 1 ]; then
        ww_curl -s -X POST -H 'Content-Type: application/json' "$BASE/admin/flags" \
            -d '{"set": {"WW_ROUTE_READ_SM": "verify"}}' >> "$M"; echo >> "$M"
    fi
    echo "plan_start $(date -Is)" >> "$M"
    python3 "$REPO/tools/app_build.py" --base "$BASE" --tasks planning > "$OUT/$label-plan.jsonl" 2> "$OUT/$label-plan.err" || echo "plan_failed" >> "$M"
    echo "plan_end $(date -Is)" >> "$M"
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
