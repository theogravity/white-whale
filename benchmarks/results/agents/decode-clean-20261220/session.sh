#!/bin/bash
# Session decode-clean driver (2026-12-20; from decode-400k-bisect-20261220/session.sh, host facts before every run; from decode-check-20261220/session.sh: IMAGE_<run> picks the image per run, host facts recorded). Takes the GPU job lock (exit 75 when held: queue.sh retries), records the
# host settings and Xid, waits for production to be idle (idle_check.py, up to 30 min), stops production through the
# harness (STOP_PRODUCTION=1, stop_production), runs $RUNS (default "N1 N2") with matrix.sh (one fresh boot each) and
# stops at a fault (ARM_<run>="ENV=VAL ..." adds an attribution arm's settings), a changed host setting or a failed run. The harness restore trap (tools/ww up) brings production
# back at the end.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=$D/runs WW_SESSION_DIR=$D/runs STOP_PRODUCTION=1
export WW_IMAGE=${WW_IMAGE:-white-whale:522d84e}
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" >> "$D/run.log"; }
settings() { env -u SHELLOPTS bash "$D/host_settings.sh" | grep -v '^#'; }
gpu_lock_take 0 || { log "GPU job lock busy"; exit 75; }
install_restore_trap
harness_at_exit 'env -u SHELLOPTS bash "$D/host_facts.sh" > "$D/host-facts-end.txt" 2>&1; settings > "$D/host-settings-end.txt"; log "end: Xid $(xid_count) (X0 $X0); host settings $(cmp -s "$D/host-settings-start.txt" "$D/host-settings-end.txt" && echo unchanged || echo CHANGED)"'
X0=$(xid_count); echo "$X0" > "$D/X0"
settings > "$D/host-settings-start.txt"
env -u SHELLOPTS bash "$D/host_facts.sh" > "$D/host-facts-start.txt" 2>&1
log "session start (pid $$); Xid $X0; image $WW_IMAGE $(docker image inspect $WW_IMAGE --format '{{.Id}}' | cut -c1-19); production $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ' || echo down)"
for _ in $(seq 1 60); do python3 -I "$D/idle_check.py" >> "$D/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$D/idle_check.py" >> "$D/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead"
production_running && docker exec white-whale env | grep -E '^WW_' | grep -vi key | sort > "$D/runs/production-before.env"
stop_production; log "production stopped (stop_production)"
for run in ${RUNS:-N1 N2}; do
    x=$(xid_count); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $run: stop"; touch "$D/ATTENTION"; break; }
    settings > "$D/host-settings-before-$run.txt"
    env -u SHELLOPTS bash "$D/host_facts.sh" > "$D/host-facts-before-$run.txt" 2>&1
    cmp -s "$D/host-settings-start.txt" "$D/host-settings-before-$run.txt" || { log "host settings changed before $run: stop"; touch "$D/ATTENTION"; break; }
    log "run $run begin"
    iv=IMAGE_$run; export WW_IMAGE=${!iv:-$WW_IMAGE}
    av=ARM_$run; ARM_ENV=${!av:-} env -u SHELLOPTS bash "$D/matrix.sh" "$run" > "$D/matrix-$run.out" 2>&1; rc=$?
    log "run $run end rc=$rc fault=$([ -e "$D/runs/FAULT-$run" ] && echo 1 || echo 0) $(grep -E 'client_failures|xid_after|_incomplete|ctx_.*_rc' "$D/runs/$run.meta" | tr '\n' ' ')"
    [ -e "$D/runs/FAULT-$run" ] && { log "FAULT in $run: stop"; touch "$D/ATTENTION"; break; }
    [ $rc = 0 ] || { log "run $run rc=$rc: stop"; touch "$D/ATTENTION"; break; }
done
log "session loop done"
