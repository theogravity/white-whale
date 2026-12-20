#!/bin/bash
# Qualification of white-whale:2b0892a against production white-whale:3688164 (session prime-regression, addendum).
# Holds the GPU job lock for its life (fd 9); every driver it starts inherits it. Steps:
#   1. production stopped; tools/test_gpu.sh cuda_prompt_sync_diet_matches with production.env (a) as is, (b) with
#      WW_MOE_HEADROOM_MIB=24000 (every diet-chunk capacity check then takes the keep-pool branch).
#   2. per image (3688164, then 2b0892a): warm_bracket.sh PRIME=cold HOLD=1 PHASES=c6,c1,25k,plan1 arms C C (harness
#      pins: WW_PREFIX_TURN_STEPS=0, plan1 hash = 61da3309f2d4); during the hold the 400k essays fixture of the
#      comparison (long_ctx.sh WORDS=127000 WAVES=2, SERVER=external; pass 1 = its cold prime); then RELEASE.
#   3. production restored by the exit trap (tools/ww up).
cd /home/theo/src/ww-prime || exit 2
Q=$PWD/benchmarks/results/agents/prime-regression-20261220/qual
export WW_BENCH_OUT=$Q WW_SESSION_DIR=$Q STOP_PRODUCTION=1
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 120 9 || { echo "$(date -Is) GPU job lock busy" >> "$Q/run.log"; exit 75; }
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9
source benchmarks/harness/lib.sh
install_restore_trap
log() { echo "$(date -Is) $*" >> "$Q/run.log"; }
X0=$(xid_count)
log "qual start pid $$ xid $X0 cpu_cap_uW $(cat /sys/class/hwmon/hwmon5/power1_cap 2>&1) head $(git rev-parse --short HEAD)"
stop_production
if [ "${SKIP_GPU_TEST:-0}" != 1 ]; then
    for arm in a b; do
        extra=(); [ $arm = b ] && extra=(WW_MOE_HEADROOM_MIB=24000)
        ( set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
          env "${extra[@]}" env -u SHELLOPTS bash tools/test_gpu.sh cuda_prompt_sync_diet_matches -- --nocapture ) \
            > "$Q/gpu-test-$arm.log" 2>&1
        log "gpu test $arm rc=$? $(grep -E '^test result' "$Q/gpu-test-$arm.log" | tr '\n' ' ') xid=$(xid_count)"
    done
fi
for spec in "P|white-whale:3688164" "G|white-whale:2b0892a"; do
    IFS='|' read -r label image <<< "$spec"
    O=$Q/bracket-$label; mkdir -p "$O"
    log "bracket $label $image start"
    ( export WW_IMAGE=$image WW_BENCH_OUT=$O PRIME=cold HOLD=1 HOLD_MEASURE=0 NO_RESTORE=1 PHASES=c6,c1,25k,plan1
      env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C ) > "$O/driver.out" 2>&1 &
    bp=$!
    for _ in $(seq 1 720); do [ -e "$O/HOLDING" ] && break; kill -0 $bp 2>/dev/null || break; sleep 5; done
    if [ -e "$O/HOLDING" ]; then
        log "bracket $label holding; essays"
        ( export WW_BENCH_OUT=$O; measure_begin "qual-$label-essays"
          env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 bash benchmarks/harness/long_ctx.sh "essays-$label" > "$O/essays.out" 2>&1
          measure_end )
        log "essays $label: $(grep -E 'prime=' "$O/essays.out" | tail -1)"
        docker logs "$SERVICE" 2>&1 | grep -cE 'scratch recovery' > "$O/recoveries-total.txt"
        touch "$O/RELEASE"
    else
        log "bracket $label never held"
    fi
    wait $bp; log "bracket $label rc=$? xid=$(xid_count)"
done
log "qual done; Xid $(xid_count) (start $X0)"
