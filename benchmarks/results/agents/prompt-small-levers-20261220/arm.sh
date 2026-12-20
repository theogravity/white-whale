#!/bin/bash
# One cold-boot arm of benchmarks/harness/plans/prompt-small-levers.md (from session request-fixed-cost's arm.sh): arm.sh LABEL [ENV=VAL...]. BIG=1 adds the 505k prompt,
# PLAN_ONLY=1 runs planning instead of the timed prompts, NSYS=1 captures 8 s of one cold ~196k prompt instead.
# Nested under session.sh, one process per arm.
D=$(cd "$(dirname "$0")" && pwd)
# The levers: cleared before the arm's own settings (no arm inherits another's value), then checked against the
# engine's /admin/flags after the boot.
# EXTRA_LEVERS (space-separated names): this branch's flags, checked the same way.
LEVERS=(WW_PROMPT_SYNC_DIET WW_PROMPT_FUSE_CHAIN WW_ROUTE_READ_SM WW_HOT_BEFORE_COLD WW_X_PUSH_EARLY
        WW_DEFER_CHECKPOINT_DECODER WW_Q_EPILOGUE_BF16 WW_ENGRAM_EARLY ${EXTRA_LEVERS:-})
unset "${LEVERS[@]}"
[ "${NSYS:-0}" = 1 ] && export WW_EXTRA_COMPOSE="-f $D/nsys-light.yml"
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; shift
M=$OUT/$label.meta
x0=$(xid_count)
echo "label=$label image=$WW_IMAGE env=[$*] plan_only=${PLAN_ONLY:-0} nsys=${NSYS:-0} big=${BIG:-0} start=$(date -Is)" >> "$M"
echo "power_cap=$(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) xid_before=$x0" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i "${WW_GPUS:-1,2}" >> "$M"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 -i "${WW_GPUS:-1,2}" -f "$OUT/$label.vram"
extra=(); [ "${NSYS:-0}" = 1 ] && extra=(WW_NVTX=1)
server_up "${extra[@]}" "$@" || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid=$(xid_count)" >> "$M"
ww_curl -s "$BASE/admin/flags" > "$OUT/$label.flags.json" 2>/dev/null
for n in "${LEVERS[@]}"; do
    want=""; for kv in "$@"; do case $kv in "$n="*) want=${kv#*=} ;; esac; done
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] want=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "flag_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
# The prompt-exchange slice counts stay at production's values: the fused expand's slices come from WW_WOB_SLICES.
for n in WW_WOB_SLICES WW_COLLECT_SLICES WW_ENGRAM_RETURN_SLICES; do
    want=$(sed -n "s/^$n=//p" "$REPO/benchmarks/harness/production.env")
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] production=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "slice_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-before.json" 2>/dev/null
echo "prompts_start $(date -Is)" >> "$M"
if [ "${NSYS:-0}" = 1 ]; then
    NS=/opt/nsys/target-linux-x64/nsys
    python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,700001 > "$OUT/$label-capture.jsonl" 2> "$OUT/$label.err" &
    cp=$!
    sleep 5
    echo "nsys_start $(date -Is)" >> "$M"
    docker exec "$SERVICE" $NS start --session=ds4 --sample=none -o "/out/$label" --force-overwrite=true >> "$OUT/$label.nsys.log" 2>&1
    sleep 8
    docker exec "$SERVICE" $NS stop --session=ds4 >> "$OUT/$label.nsys.log" 2>&1
    echo "nsys_stop $(date -Is)" >> "$M"
    wait $cp
elif [ "${LONG:-0}" = 1 ]; then
    # Plan §7: whole-request time on identical text across cold-boot arms (two prompt sets, cold, no restore).
    measure_begin "$label-long"
    python3 "$D/probe.py" --base "$BASE" --out "$OUT/$label-long.jsonl" cold1:- cold2:- 2>> "$OUT/$label.err" || echo "long_failed" >> "$M"
    measure_end
elif [ "${AGENT:-0}" = 1 ]; then
    # Plan §6 part B: the comparison's closed-loop agent turns (two planning halves, greedy, 2 s think time, exact
    # re-send, 40k history), cold tier: every request is in the real-session regime.
    measure_begin "$label-agent"
    for h in ud1:plan-configurator-state,plan-fastapi-review ud2:plan-rust-async,plan-dashboard-spec; do
        n=${h%%:*}
        timeout 900 python3 -I "$REPO/tools/app_build.py" --base "$BASE" --log-cmd "docker logs -t --since {since} $SERVICE" \
            --tasks "${h#*:}" --user-delay 2 --resend exact --history 40000 --transcripts "$OUT/$label-tr-$n" \
            > "$OUT/$label-$n.jsonl" 2> "$OUT/$label-$n.err" || echo "agent_failed $n" >> "$M"
    done
    measure_end
elif [ "${PLAN_ONLY:-0}" = 1 ]; then
    echo "plan_start $(date -Is)" >> "$M"
    python3 "$REPO/tools/app_build.py" --base "$BASE" --tasks planning > "$OUT/$label-plan.jsonl" 2> "$OUT/$label-plan.err" || echo "plan_failed" >> "$M"
    echo "plan_end $(date -Is)" >> "$M"
else
    measure_begin "$label"
    # The prompts.sh items (<words>,<seed>) of session cmp-1214: ~60k and ~196k, two seeds each; ~505k with BIG=1.
    for c in 19000,602041 62000,602042 19000,5817 62000,5818; do
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only $c >> "$OUT/$label.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed $c" >> "$M"
    done
    [ "${BIG:-0}" = 1 ] && { python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 160000,602043 >> "$OUT/$label-505k.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed 505k" >> "$M"; }
    measure_end
    # Warm restore check (untimed window: identity and TTFT only): re-send one ~60k and one ~196k prompt; each must
    # restore (cache hit) and give the cold run's hash.
    if [ "${WARM:-1}" = 1 ]; then
        for c in 19000,602041 62000,602042; do
            python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only --expect-cache-hit $c >> "$OUT/$label-warm.jsonl" 2>> "$OUT/$label.err" || echo "warm_failed $c" >> "$M"
        done
    fi
fi
echo "prompts_end $(date -Is)" >> "$M"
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
