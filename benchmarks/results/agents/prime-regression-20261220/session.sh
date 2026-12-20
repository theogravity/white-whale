#!/bin/bash
# Session prime-regression-20261220 driver (plan: benchmarks/harness/plans/prime-regression-20261220.md).
# session.sh 'LABEL|IMAGE|ENV=VAL ...[|prompts]' ...: mode prime (default) or prompts (the combo session's cold single
# prompts: warm-up 5000,602047, then 60k / 196k seeds a and b, cold_prefill.py --timing-only, one timed window).
# Prime mode: one COLD boot per arm (the first-prime regime needs the post-boot pool and
# expert-cache state; a runtime flip after a prime measures the second-wave regime, note section 6), each exactly as
# session cmp-20261220's native boots: production's own flags (native-flags.env, copied from that session) + its pins,
# then the arm's ENV=VAL; Engram shards read once; one 64-token warm-up request; then the timed six-client 404k cold
# prime (six_streams.py, the cmp seed). Fresh, emptied prefix tier per boot (lib.sh server_up). Records per arm:
# prime wall, first tokens, hashes vs warm_bracket.py PRIME_REF, /metrics before/after, VRAM (vram_sampler), Xid,
# fatal lines. Holds the GPU job lock (fd 9) for its life; STOP_PRODUCTION=1; production restored by the exit trap.
# A new Xid or a fatal line stops the arm sequence.
cd /home/theo/src/ww-prime || exit 2
S=$PWD/benchmarks/results/agents/prime-regression-20261220
export WW_BENCH_OUT=$S WW_SESSION_DIR=$S STOP_PRODUCTION=1
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 60 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9
source benchmarks/harness/lib.sh
install_restore_trap
harness_at_exit auth_cleanup
load_key || exit 2
auth_header_file || exit 2
mapfile -t NATIVE < "$S/native-flags.env"
PINS=(WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1)
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
X0=$(xid_count)
log "session start pid $$ xid $X0 cpu_cap_uW $(cat /sys/class/hwmon/hwmon5/power1_cap 2>&1) harness $(git rev-parse --short HEAD)"
for spec in "$@"; do
    IFS='|' read -r label image envs mode <<< "$spec"
    mode=${mode:-prime}
    export WW_IMAGE=$image
    read -r -a ARM_ENV <<< "$envs"
    xb=$(xid_count)
    log "begin $label mode=$mode image=$image env=[${ARM_ENV[*]}] xid=$xb"
    if ! server_up "${NATIVE[@]}" "${PINS[@]}" "${ARM_ENV[@]}"; then
        log "boot failed $label"; save_log "$label"; server_down; break
    fi
    docker exec "$SERVICE" env | grep -E '^WW_(PROMPT_SYNC_DIET|PROMPT_FUSE_CHAIN|ROUTE_READ_SM|HOT_BEFORE_COLD|X_PUSH_EARLY|TRANSIENT_FLOOR_MIB)=' | sort | tr '\n' ' ' > "$S/$label.flags"
    cat "${SHARDS[@]}" > /dev/null
    harness_bg vram_sampler "$S/$label.vram"; vs=$HARNESS_BG_PID
    harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$S/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
    if [ "$mode" = prompts ]; then
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$S/$label.warm" 2>&1
        ww_curl -s -m 20 "$BASE/metrics" > "$S/$label.metrics-before.json"
        t=$(date +%s.%N); rc=0
        measure_begin "prime-regression-$label"
        for c in 19000,602041 62000,602042 19000,5817 62000,5818; do
            python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only $c >> "$S/$label.prompts.jsonl" 2>> "$S/$label.prompts.err" || rc=$((rc + 1))
        done
        measure_end
    else
        ww_curl -s -m 900 -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
            -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
            > "$S/$label.warmup.json"
        ww_curl -s -m 20 "$BASE/metrics" > "$S/$label.metrics-before.json"
        t=$(date +%s.%N); rc=0
        measure_begin "prime-regression-$label"
        timeout 1800 $UV six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 --base "$BASE" \
            > "$S/$label.prime.jsonl" 2> "$S/$label.prime.err" || rc=$?
        measure_end
    fi
    wall=$(echo "$(date +%s.%N) - $t" | bc)
    ww_curl -s -m 20 "$BASE/metrics" > "$S/$label.metrics-after.json"
    kill "$vs" "$smi" 2>/dev/null
    save_log "$label"
    scrub_key "$S/$label.server.log" "$S/$label".metrics-*.json
    gzip -f "$S/$label.server.log"
    fatal=$(zcat "$S/$label.server.log.gz" | grep -cE "$FATAL_RE")
    server_down
    xa=$(xid_count)
    log "end $label rc=$rc prime_wall_s=$wall fatal=$fatal xid_after=$xa"
    if [ "$xa" != "$xb" ] || [ "$fatal" != 0 ]; then log "STOP: new Xid or fatal line"; break; fi
done
log "arms done; Xid $(xid_count) (start $X0)"
rm -rf "$S/prefix-scratch"
