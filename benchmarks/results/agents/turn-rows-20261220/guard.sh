#!/bin/bash
# Part 3 of session turn-rows (plan §7, the coordinator's cold guards before a promotion): C / X / C, one COLD boot per
# arm (fresh, emptied private tier), production.env + harness pins + production's turn settings
# (WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536), X adds WW_PREFIX_TURN_MIN_GAP=256
# WW_PREFIX_TURN_END_GAP=1024 at boot. Per arm, in this order (timed windows):
#   1. one 64-token warm-up request, then the six-client 404k cold prime (six_streams.py, the cmp seed; as session
#      prime-regression): wall, first tokens, hashes;
#   2. the 25.6k six-client shared-prefix edits, wave 0 (edit_scaling.py --clients 6 --waves 1 --vary 7; cold);
#   3. the cold multi-turn prompt (multiturn.py: ~104k tokens, ~21 assistant turns in its last chunk), greedy 128 tokens:
#      TTFT, restored (must be 0), clip steps (`prefix turn clips=`).
# usage: WW_IMAGE=white-whale:<tag> guard.sh [ARM...] (default C1 X C2). Exit 75 = GPU job lock busy.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run3} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
harness_at_exit auth_cleanup
load_key || exit 2
auth_header_file || exit 2
S=$OUT
PINS=(WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1)
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
log() { echo "$(date -Is) $*" | tee -a "$S/session.log"; }
X0=$(xid_count)
[ $# -gt 0 ] || set -- C1 X C2
log "guard start pid $$ image $WW_IMAGE xid $X0 cpu_cap_uW $(cat /sys/class/hwmon/hwmon5/power1_cap 2>&1) arms [$*]"
for arm in "$@"; do
    case $arm in
    C*) ARM_ENV=() ;;
    X*) ARM_ENV=(WW_PREFIX_TURN_MIN_GAP=256 WW_PREFIX_TURN_END_GAP=1024) ;;
    *) log "unknown arm $arm"; exit 64 ;;
    esac
    xb=$(xid_count)
    log "begin $arm env=[${PINS[*]} ${ARM_ENV[*]}]"
    if ! server_up "${PINS[@]}" "${ARM_ENV[@]}"; then log "boot failed $arm"; save_log "$arm"; server_down; exit 5; fi
    docker exec "$SERVICE" env | grep -E '^WW_(PREFIX_TURN|IDLE_OWN_OUTPUT=)' | sort | tr '\n' ' ' > "$S/$arm.flags"
    cat "${SHARDS[@]}" > /dev/null
    harness_bg vram_sampler "$S/$arm.vram"; vs=$HARNESS_BG_PID
    ww_curl -s -m 900 -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$S/$arm.warmup.json"
    ww_curl -s -m 20 "$BASE/metrics" > "$S/$arm.metrics-before.json"
    t=$(date +%s.%N); rc=0
    measure_begin "turn-rows-$arm-prime"
    timeout 1800 $UV six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 --base "$BASE" \
        > "$S/$arm.prime.jsonl" 2> "$S/$arm.prime.err" || rc=$?
    measure_end
    wall=$(echo "$(date +%s.%N) - $t" | bc)
    log "$arm prime rc=$rc wall_s=$wall"
    measure_begin "turn-rows-$arm-25k"
    ( cd "$REPO/tools" && python3 edit_scaling.py --clients 6 --waves 1 --vary 7 --base "$BASE" ) > "$S/$arm.edits.jsonl" 2> "$S/$arm.edits.err"
    log "$arm edits rc=$?"
    measure_end
    measure_begin "turn-rows-$arm-multiturn"
    python3 -I "$D/multiturn.py" send "$D/run2/multiturn-prompt.json" "$S/$arm.multiturn.jsonl" --base "$BASE" >> "$S/session.log" 2>&1
    log "$arm multiturn rc=$?"
    measure_end
    ww_curl -s -m 20 "$BASE/metrics" > "$S/$arm.metrics-after.json"
    kill "$vs" 2>/dev/null
    save_log "$arm"
    scrub_key "$S/$arm.server.log" "$S/$arm".metrics-*.json
    grep -E "prefix turn clips=|prefill tokens=" "$S/$arm.server.log" | tail -4 >> "$S/session.log"
    gzip -f "$S/$arm.server.log"
    fatal=$(zcat "$S/$arm.server.log.gz" | grep -cE "$FATAL_RE")
    server_down
    xa=$(xid_count)
    log "end $arm fatal=$fatal xid_after=$xa"
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then log "STOP: new Xid or fatal line"; exit 9; fi
done
log "guard done; Xid $(xid_count) (start $X0)"
rm -rf "$S/prefix-scratch"
