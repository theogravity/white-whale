#!/bin/bash
# One cold-boot arm of benchmarks/harness/plans/collect-wait.md (written 2026-12-19, not run yet; adapted from the
# prefill-round2-combo session's arm.sh): arm.sh LABEL [ENV=VAL...]. PLAN=1 adds the planning identity run after the
# timed prompts; QUALITY=1 adds the quality suite (GSM8K-200 + HumanEval-164 through the vLLM serving repo's
# bench/run_quality.sh, then the harness needles); both untimed. Nested under session.sh, one process per arm.
D=$(cd "$(dirname "$0")" && pwd)
# Runtime levers: cleared before the arm's own settings, then checked against /admin/flags after the boot.
LEVERS=(WW_PROMPT_SYNC_DIET WW_PROMPT_FUSE_CHAIN WW_ROUTE_READ_SM WW_HOT_BEFORE_COLD WW_COLD_AFTER_X)
# Boot-only levers: cleared the same way, checked in the server log's boot lines.
BOOT_ONLY=(WW_PROMPT_OWNER_SHARE WW_BALANCE_PLAN)
unset "${LEVERS[@]}" "${BOOT_ONLY[@]}"
source "$D/../../../harness/lib.sh"
install_restore_trap
label=$1; shift
M=$OUT/$label.meta
VR=${VR:-$HOME/src/deepseek-flash-v4.1-dual-rtx-6000}
x0=$(xid_count)
want_of() { local w=""; for kv in "${@:2}"; do case $kv in "$1="*) w=${kv#*=} ;; esac; done; echo "$w"; }
echo "label=$label image=$WW_IMAGE env=[$*] plan=${PLAN:-0} quality=${QUALITY:-0} start=$(date -Is)" >> "$M"
echo "power_cap=$(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) xid_before=$x0" >> "$M"
nvidia-smi --query-gpu=index,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader -i "${WW_GPUS:-1,2}" >> "$M"
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 -i "${WW_GPUS:-1,2}" -f "$OUT/$label.vram"
server_up "$@" || { echo "boot_failed $(date -Is)" >> "$M"; exit 1; }
auth_header_file; harness_at_exit auth_cleanup
echo "booted $(date -Is) xid=$(xid_count)" >> "$M"
ww_curl -s "$BASE/admin/flags" > "$OUT/$label.flags.json" 2>/dev/null
for n in "${LEVERS[@]}"; do
    want=$(want_of "$n" "$@")
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] want=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "flag_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
# Boot-only: the share's boot line and the plan's replica line must be there exactly when the arm sets them.
docker logs "$SERVICE" > "$OUT/$label.boot.log" 2>&1 || true
scrub_key "$OUT/$label.boot.log"
share=$(want_of WW_PROMPT_OWNER_SHARE "$@"); plan=$(want_of WW_BALANCE_PLAN "$@")
grep -q "^prompt owner share ${share:-NONE}:" "$OUT/$label.boot.log"; s_ok=$?
grep -q "^balance plan: .* hot experts replicated" "$OUT/$label.boot.log"; p_ok=$?
echo "boot share=[$share] line=$([ $s_ok = 0 ] && echo yes || echo no) plan=[$plan] line=$([ $p_ok = 0 ] && echo yes || echo no)" >> "$M"
grep "^balance plan:" "$OUT/$label.boot.log" >> "$M"
if { [ -n "$share" ] && [ $s_ok != 0 ]; } || { [ -z "$share" ] && grep -q "^prompt owner share" "$OUT/$label.boot.log"; } ||
   { [ -n "$plan" ] && [ $p_ok != 0 ]; } || { [ -z "$plan" ] && [ $p_ok = 0 ]; }; then
    echo "boot_only_mismatch $(date -Is)" >> "$M"; server_down; exit 6
fi
# Slice counts stay at production's (the fusion's deferral needs them; review 2026-12-19 B-v).
for n in WW_WOB_SLICES WW_COLLECT_SLICES WW_ENGRAM_RETURN_SLICES; do
    want=$(sed -n "s/^$n=//p" "$REPO/benchmarks/harness/production.env")
    got=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["flags"].get(sys.argv[2], "?"))' "$OUT/$label.flags.json" "$n")
    echo "engine $n=[$got] production=[$want]" >> "$M"
    [ "$got" = "$want" ] || { echo "slice_mismatch $n $(date -Is)" >> "$M"; server_down; exit 6; }
done
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/$label.warm" 2>&1
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-before.json" 2>/dev/null
echo "prompts_start $(date -Is)" >> "$M"
measure_begin "$label"
# The prompts.sh items (<words>,<seed>) of session cmp-1214: ~60k and ~196k, two seeds each.
for c in 19000,602041 62000,602042 19000,5817 62000,5818; do
    python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only $c >> "$OUT/$label.jsonl" 2>> "$OUT/$label.err" || echo "prompt_failed $c" >> "$M"
done
measure_end
echo "prompts_end $(date -Is)" >> "$M"
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-prompts.json" 2>/dev/null
if [ "${PLAN:-0}" = 1 ]; then
    echo "plan_start $(date -Is)" >> "$M"
    python3 "$REPO/tools/app_build.py" --base "$BASE" --tasks planning > "$OUT/$label-plan.jsonl" 2> "$OUT/$label-plan.err" || echo "plan_failed" >> "$M"
    echo "plan_end $(date -Is)" >> "$M"
fi
if [ "${QUALITY:-0}" = 1 ]; then
    # Not timed: correctness only, as session cmp-1214 (BENCHMARKS.md "Quality"); the key comes from the environment.
    echo "quality_start $(date -Is)" >> "$M"
    ( cd /tmp && PORT=$PORT SERVED_MODEL="${WW_MODEL_ID:-DeepSeek V4.1 Flash}" OUT="$OUT/$label-quality-probe.jsonl" \
        timeout 7200 env -u SHELLOPTS bash "$VR/bench/run_quality.sh" ) > "$OUT/$label-quality.txt" 2>&1
    echo "quality_rc=$? $(grep -E 'GSM8K|HumanEval' "$OUT/$label-quality.txt" | tr '\n' ' ')" >> "$M"
    for nd in "100k:--seed 3901 --words 32000" "400k:--seed 4102 --words 127000" "100k-2k:--seed 3901 --words 32000 --max-tokens 2000"; do
        # shellcheck disable=SC2086
        timeout 3600 python3 "$REPO/tools/needles.py" --base "$BASE" ${nd#*:} > "$OUT/$label-qneedles-${nd%%:*}.jsonl" 2>&1
        echo "qneedles_${nd%%:*}=$(grep summary "$OUT/$label-qneedles-${nd%%:*}.jsonl" | tr '\n' ' ')" >> "$M"
    done
    echo "quality_end $(date -Is)" >> "$M"
fi
ww_curl -s "$BASE/metrics" > "$OUT/$label.metrics-after.json" 2>/dev/null
docker logs -t "$SERVICE" > "$OUT/$label.server.log" 2>&1 || true
rm -f "$OUT/$label.boot.log"
scrub_key "$OUT/$label.server.log" "$OUT"/$label.metrics-*.json "$OUT/$label.flags.json" "$OUT/$label-quality.txt"
grep -E "$FATAL_RE" "$OUT/$label.server.log" | head -3 >> "$M"
server_down
x1=$(xid_count)
echo "done $(date -Is) xid_after=$x1" >> "$M"
[ "$x1" = "$x0" ] || { echo "XID $x0 -> $x1" >> "$M"; touch "$OUT/FAULT-$label"; exit 5; }
grep -qE "$FATAL_RE" "$OUT/$label.server.log" && { touch "$OUT/FAULT-$label"; exit 5; }
exit 0
