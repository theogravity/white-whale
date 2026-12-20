#!/bin/bash
# Session driver part 2 of benchmarks/harness/plans/mixed-step.md (2026-12-20, amendment §4): the prefill-flags bracket in
# the fresh regime, one cold boot per arm (session.sh's repeated seed bases replayed the first run's prefixes).
# Adapted from interleave-revival-20261219/session.sh (branch experiment/interleave-revival).
# usage: WW_IMAGE=white-whale:<tag> session2.sh [STEP...]; no STEP = QC1 QF QC2.
#   Q<arm>  a held cold boot (fresh private tier, flags of the arm at boot, WW_STEP_TIMING=1), a flip to the arm's set
#           plus WW_PREFIX_TURN_STEPS=1, then the full planning set at C3, T = 1, seed base 1000 then 20261210 (both
#           fresh on that boot), then the hold is released. C = production flags, F = the same flags 0.
# The exit trap releases a hold and restores production.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (the production image, white-whale:<sha>)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
TS=WW_PREFIX_TURN_STEPS=1
ON=WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1,WW_X_PUSH_EARLY=2
OFF=WW_PROMPT_SYNC_DIET=0,WW_PROMPT_FUSE_CHAIN=0,WW_ROUTE_READ_SM=0,WW_HOT_BEFORE_COLD=0,WW_X_PUSH_EARLY=0
X0=$(xid_count)
WB=""
WD=""
release_hold() {
    [ -n "$WB" ] || return 0
    touch "$WD/RELEASE"; wait "$WB" 2>/dev/null; log "warm_bracket exit rc=$?"; WB=""
}
harness_at_exit release_hold
[ $# -gt 0 ] || set -- QC1 QF QC2
log "session start: image $WW_IMAGE xid $X0 power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
fault() {   # fault LABEL SINCE: stop on a new Xid, a fatal line or a dead engine
    local x; x=$(xid_count)
    docker logs --since "$2" "$SERVICE" 2>&1 | grep -E "$FATAL_RE" | head -5 > "$OUT/$1.fatal"
    [ "$x" = "$X0" ] || { log "$1: XID $X0 -> $x: stop"; exit 9; }
    [ -s "$OUT/$1.fatal" ] && { log "$1: fatal lines: stop"; exit 8; }
    docker ps -q -f "name=^$SERVICE\$" | grep -q . || { log "$1: engine gone: stop"; exit 8; }
    return 0
}
flip() {    # flip 'NAME:FLAG=VAL,...'
    python3 -I "$REPO/benchmarks/harness/warm_bracket.py" flip "$1" > "$OUT/flip-${1%%:*}.json" 2>&1 \
        || { log "flip $1 failed: $(tail -2 "$OUT/flip-${1%%:*}.json")"; exit 6; }
}
run() {     # run LABEL TIMED(0|1) APP_BUILD_ARGS...: one client run in c3_split.py's layout
    local label=$1 timed=$2; shift 2
    local since t0 rc; since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$label.metrics-before.json"
    local cmd=(python3 -I "$REPO/tools/app_build.py" --base "$BASE" --clients 3 "$@"
        --transcripts "$OUT/$label-tr" --log-cmd "docker logs -t --since {since} $SERVICE")
    if [ "$timed" = 1 ]; then
        python3 "$REPO/tools/ww_measure.py" run "mixed-step $label" -- "${cmd[@]}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
    else
        "${cmd[@]}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
    fi
    rc=$?
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$label.metrics-after.json"
    docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/$label.engine.log.gz"
    log "$label rc=$rc s=$(( $(date +%s) - t0 )) $(python3 "$D/summ.py" --line "$OUT" "$label" 2>/dev/null)"
    fault "$label" "$since"
    [ $rc = 0 ] || { log "$label: client failed: stop"; exit 7; }
}
hold_boot() {   # hold_boot ARM FLAGSET: one held cold boot with FLAGSET at boot
    WD=$OUT/W-$1-$(date +%Y%m%dT%H%M%S)
    log "boot $1 (held cold boot, fresh tier): $2"
    ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=none WW_BENCH_OUT=$WD BOOT_ENV="${2//,/ } WW_STEP_TIMING=1" \
        env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" > "$WD.log" 2>&1 ) &
    WB=$!
    while [ ! -e "$WD/HOLDING" ]; do
        kill -0 "$WB" 2>/dev/null || { log "$1 ended without holding: $(tail -3 "$WD.log" | tr '\n' ' ')"; WB=""; exit 5; }
        sleep 20
    done
    [ "$(xid_count)" = "$X0" ] || { log "$1: Xid changed: stop"; exit 9; }
    docker exec "$SERVICE" env | grep -E '^WW_(HEAD_PARALLEL|PREFIX_TURN|PROMPT_ORDER|PROMPT_SYNC|PROMPT_FUSE|ROUTE_READ|HOT_BEFORE|X_PUSH|DEFER_CHECK)' \
        | sort > "$OUT/held-$1.env"
    log "$1 holding; $(tr '\n' ' ' < "$OUT/held-$1.env")"
}
load_key || exit 2
auth_header_file || exit 2
# WW_DEFER_CHECKPOINT_DECODER joins both sets when the image has it (main 5f06f3ba on; production default 1).
# (checked on part 1's held boot of the same image: run/held-flags.json lists it).
grep -q '"WW_DEFER_CHECKPOINT_DECODER"' "$OUT/held-flags.json" \
    && { ON=$ON,WW_DEFER_CHECKPOINT_DECODER=1; OFF=$OFF,WW_DEFER_CHECKPOINT_DECODER=0; }
log "ON=$ON OFF=$OFF"
for step in "$@"; do
    case $step in
    QC*) set_=$ON ;;
    QF*) set_=$OFF ;;
    *) log "unknown step $step"; exit 64 ;;
    esac
    arm=${step#Q}
    hold_boot "$arm" "$set_"
    flip "R-$arm:$set_,$TS"
    run "R-${arm}a" 1 --tasks planning --temperature 1 --seed-base 1000
    run "R-${arm}b" 1 --tasks planning --temperature 1 --seed-base 20261210
    release_hold
    sleep 20
done
log "session end xid $(xid_count)"
python3 "$D/summ.py" --table2 "$OUT" > "$OUT/table2.md" 2>&1
