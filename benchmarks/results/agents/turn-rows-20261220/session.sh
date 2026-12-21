#!/bin/bash
# Session driver of benchmarks/harness/plans/turn-rows.md (2026-12-20): the turn-clip gap bracket on planning C3 T = 1,
# one cold boot per arm (fresh private tier), adapted from mixed-step-20261220/session2.sh (branch experiment/mixed-step).
# usage: WW_IMAGE=white-whale:<tag> session.sh [STEP...]; no STEP = QC1 QX QC2 K.
#   Q<arm>  held cold boot (harness pins, WW_STEP_TIMING=1); identity: plan1 greedy (turn steps pinned off, reference
#           621a01bf3ed2); flip to the arm (production's turn steps and own-output reuse, X: + the gaps); then planning C3
#           T = 1 seed base 1000 and 20261210 (timed), the agent-turn closed loop ud1 (greedy C1, H1, history 40000, user
#           delay 2 s, exact re-send; timed), a cold ~60k prompt (timed); tier size; release.
#   K       held cold boot with the X flags: re-send the picks of X's ud1 (resend.py pick) verbatim as cold requests and
#           compare the output hashes with the warm run (resend.py send).
# The exit trap releases a hold and restores production.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (white-whale:<sha> of the branch)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
C=WW_PREFIX_TURN_STEPS=1,WW_IDLE_OWN_OUTPUT=1
X=$C,WW_PREFIX_TURN_MIN_GAP=256,WW_PREFIX_TURN_END_GAP=1024
H1=plan-configurator-state,plan-fastapi-review
X0=$(xid_count)
WB=""
WD=""
SMI=""
release_hold() {
    [ -n "$SMI" ] && { kill "$SMI" 2>/dev/null; wait "$SMI" 2>/dev/null; SMI=""; }
    [ -n "$WB" ] || return 0
    touch "$WD/RELEASE"; wait "$WB" 2>/dev/null; log "warm_bracket exit rc=$?"; WB=""
}
harness_at_exit release_hold
[ $# -gt 0 ] || set -- QC1 QX QC2 K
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
flip() {    # flip 'NAME:FLAG=VAL,...' (idle-only flags: retried while an idle replay still runs)
    local i
    for i in 1 2 3 4 5 6 7 8 9 10; do
        python3 -I "$REPO/benchmarks/harness/warm_bracket.py" flip "$1" > "$OUT/flip-${1%%:*}.json" 2>&1 && return 0
        sleep 15
    done
    log "flip $1 failed: $(tail -2 "$OUT/flip-${1%%:*}.json")"; exit 6
}
run() {     # run LABEL TIMED(0|1) CLIENTS APP_BUILD_ARGS...: one client run in c3_split.py's layout
    local label=$1 timed=$2 clients=$3; shift 3
    local since t0 rc; since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$label.metrics-before.json"
    local cmd=(python3 -I "$REPO/tools/app_build.py" --base "$BASE" --clients "$clients" "$@"
        --transcripts "$OUT/$label-tr" --log-cmd "docker logs -t --since {since} $SERVICE")
    if [ "$timed" = 1 ]; then
        python3 "$REPO/tools/ww_measure.py" run "turn-rows $label" -- "${cmd[@]}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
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
hold_boot() {   # hold_boot ARM: one held cold boot (fresh private tier), harness pins, step timing
    WD=$OUT/W-$1-$(date +%Y%m%dT%H%M%S)
    log "boot $1 (held cold boot, fresh tier)"
    ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=none WW_BENCH_OUT=$WD BOOT_ENV="WW_STEP_TIMING=1" \
        env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" > "$WD.log" 2>&1 ) &
    WB=$!
    while [ ! -e "$WD/HOLDING" ]; do
        kill -0 "$WB" 2>/dev/null || { log "$1 ended without holding: $(tail -3 "$WD.log" | tr '\n' ' ')"; WB=""; exit 5; }
        sleep 20
    done
    [ "$(xid_count)" = "$X0" ] || { log "$1: Xid changed: stop"; exit 9; }
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -lms 1000 > "$OUT/$1.vram.csv" 2>/dev/null &
    SMI=$!
    log "$1 holding"
}
tier() {    # tier ARM: private prefix tier size (the hold's scratch tier) and the store counters
    local dir; dir=$(find "$WD" -maxdepth 3 -type d -name 'prefix-scratch*' | head -1)
    log "$1 tier: $( [ -n "$dir" ] && du -sb "$dir" | cut -f1 ) bytes in ${dir:-?}"
    docker exec "$SERVICE" env | grep -E '^WW_(PREFIX_TURN|IDLE_OWN_OUTPUT=|DEFER_CHECK)' | sort > "$OUT/held-$1.env"
}
load_key || exit 2
auth_header_file || exit 2
for step in "$@"; do
    case $step in
    QC*) set_=$C ;;
    QX*) set_=$X ;;
    K) set_=$X ;;
    *) log "unknown step $step"; exit 64 ;;
    esac
    arm=${step#Q}
    hold_boot "$arm"
    if [ "$step" = K ]; then
        flip "armK:$set_"
        src=$(ls -d "$OUT"/ud1-X-tr 2>/dev/null)
        python3 -I "$D/resend.py" pick "$OUT/ud1-X.jsonl" "$OUT/K-picks.json" 2 >> "$OUT/session.log" 2>&1 || { log "K: no picks"; exit 4; }
        since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        python3 -I "$D/resend.py" send "$OUT/K-picks.json" "$src" "$OUT/K-resend.jsonl" --base "$BASE" >> "$OUT/session.log" 2>&1
        log "K resend rc=$?"
        docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/K.engine.log.gz"
        fault K "$since"
        tier K
        release_hold
        continue
    fi
    run "plan1-$arm" 0 1 --tasks plan-configurator-state
    flip "arm$arm:$set_"
    run "c3-${arm}a" 1 3 --tasks planning --temperature 1 --seed-base 1000
    run "c3-${arm}b" 1 3 --tasks planning --temperature 1 --seed-base 20261210
    run "ud1-$arm" 1 1 --tasks "$H1" --history 40000 --user-delay 2 --resend exact
    since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    python3 -I "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,602047 > "$OUT/cold-$arm.warm" 2>&1
    python3 "$REPO/tools/ww_measure.py" run "turn-rows cold-$arm" -- \
        python3 -I "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 19000,602041 > "$OUT/cold-$arm.jsonl" 2> "$OUT/cold-$arm.err"
    log "cold-$arm rc=$? $(grep -o '"ttft_s": [0-9.]*' "$OUT/cold-$arm.jsonl" | head -1)"
    fault "cold-$arm" "$since"
    tier "$arm"
    release_hold
    sleep 20
done
log "session end xid $(xid_count)"
python3 "$D/summ.py" --table "$OUT" > "$OUT/table.md" 2>&1
