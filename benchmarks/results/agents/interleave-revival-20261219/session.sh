#!/bin/bash
# Session driver of benchmarks/harness/plans/interleave-revival.md (written 2026-12-19, not run yet).
# usage: session.sh [STEP...]; no STEP = the trimmed order (coordinator, 2026-12-19: 1.5-2 h): G H I P.
#   G  GPU identity test cuda_prefill_interleave_matches (production WW_* settings without container paths, the
#      336-expert test plan, no hot pin; tools/test_gpu.sh holds the GPU job lock we hold)
#   H  one held cold boot (warm_bracket.sh PRIME=none HOLD=1: fresh empty tier, no prime, no arms) with the four
#      round-2 levers on at boot (production since 3688164; WW_X_PUSH_EARLY is not on this branch)
#   I  identity on the held engine: planning half H1 at --clients 3, greedy, harness pins (WW_PREFIX_TURN_STEPS=0,
#      WW_HEAD_PARALLEL_MIXED=1): off fresh / on replayed (history seed A), on fresh / off replayed (seed B)
#   P  T = 1 bracket on the held engine, production's turn steps (WW_PREFIX_TURN_STEPS=1): an untimed prime pass, then
#      C X C X C on H1 at --clients 3, each run its own seed base (X = ROWS 1024, cap 250 ms per chunk)
#   T  (optional, only if the budget allows) closed loop: TC TX on H1, user think time 2 s
# H must run before I / P / T; the hold is released at the end (or on any exit).
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (the interleave-revival image, white-whale:<sha>)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
H1=plan-configurator-state,plan-fastapi-review
H2=plan-rust-async,plan-dashboard-spec
X1024=WW_PREFILL_INTERLEAVE=1,WW_PREFILL_INTERLEAVE_ROWS=1024
X512=WW_PREFILL_INTERLEAVE=1,WW_PREFILL_INTERLEAVE_ROWS=512
TS=WW_PREFIX_TURN_STEPS=1
# The four round-2 levers (production defaults since 3688164): on at boot and set explicitly in every flip.
R2=WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1
X0=$(xid_count)
WB=""
# One held-boot directory per session run (a stale RELEASE file would end a new hold at once).
WD=$OUT/W-$(date +%Y%m%dT%H%M%S)
release_hold() {
    [ -n "$WB" ] || return 0
    touch "$WD/RELEASE"; wait "$WB" 2>/dev/null; log "warm_bracket exit rc=$?"; WB=""
}
harness_at_exit release_hold
[ $# -gt 0 ] || set -- G H I P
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
flip() {    # flip 'NAME:FLAG=VAL,...' | C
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
        python3 "$REPO/tools/ww_measure.py" run "interleave-revival $label" -- "${cmd[@]}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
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
for step in "$@"; do
    case $step in
    G)
        log "begin G (GPU identity test)"
        ( set -a; . "$REPO/benchmarks/harness/production.env"; set +a
          unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
          export WW_COLD_PLAN="$D/cold-test-plan.json" WW_PREFIX_TURN_STEPS=0
          export WW_FLASHINFER_DIR="${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}"
          cd "$REPO" && env -u SHELLOPTS bash tools/test_gpu.sh cuda_prefill_interleave_matches -- --nocapture ) > "$OUT/G.log" 2>&1
        rc=$?
        log "end G rc=$rc xid $X0 -> $(xid_count); $(grep -E 'prefill interleave: on arm|test result' "$OUT/G.log" | tr '\n' ' ')"
        [ $rc = 0 ] && [ "$(xid_count)" = "$X0" ] || { log "G failed: stop"; exit 5; }
        ;;
    H)
        log "begin H (held cold boot, fresh tier, round-2 levers on)"
        load_key || exit 2
        auth_header_file || exit 2
        ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=none WW_BENCH_OUT=$WD BOOT_ENV="${R2//,/ } WW_STEP_TIMING=1" \
            env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" > "$WD.log" 2>&1 ) &
        WB=$!
        while [ ! -e "$WD/HOLDING" ]; do
            kill -0 "$WB" 2>/dev/null || { log "H ended without holding: $(tail -3 "$WD.log" | tr '\n' ' ')"; WB=""; exit 5; }
            sleep 20
        done
        [ "$(xid_count)" = "$X0" ] || { log "H: Xid changed: stop"; exit 9; }
        docker exec "$SERVICE" env | grep -E '^WW_(HEAD_PARALLEL|PREFIX_TURN|PREFILL_INTERLEAVE|PROMPT_ORDER|PROMPT_SYNC|PROMPT_FUSE|ROUTE_READ|HOT_BEFORE)' \
            | sort > "$OUT/held.env"
        log "H holding; $(tr '\n' ' ' < "$OUT/held.env")"
        ;;
    I)
        [ -n "$WB" ] || { log "I needs H first"; exit 4; }
        log "begin I (identity: H1, C3, greedy, pins)"
        # Seed A: off fresh, on replayed. Seed B: on fresh, off replayed. Both pairs must match.
        flip "R2:$R2";                 run IA-off-fresh 0 --tasks "$H1" --history-seed 20261219
        flip "X1024:$R2,$X1024";       run IB-on-replay 0 --tasks "$H1" --history-seed 20261219
        flip "X1024:$R2,$X1024";       run IC-on-fresh 0 --tasks "$H1" --history-seed 20261220
        flip "R2:$R2";                 run ID-off-replay 0 --tasks "$H1" --history-seed 20261220
        verdict=$(python3 "$D/summ.py" --identity "$OUT")
        log "identity: $verdict"
        case $verdict in *DIFFER*) log "identity gate failed: stop"; exit 5 ;; esac
        ;;
    P)
        [ -n "$WB" ] || { log "P needs H first"; exit 4; }
        log "begin P (T = 1 bracket, turn steps on)"
        # Prime: the first request of every task restores the same prefix in every arm.
        flip "P0:$R2,$TS"; run P0-prime 0 --tasks "$H1" --temperature 1 --seed-base 9001
        n=0
        for arm in "C1:$R2,$TS" "X1:$R2,$TS,$X1024" "C2:$R2,$TS" "X2:$R2,$TS,$X1024" "C3:$R2,$TS"; do
            n=$((n + 1)); name=${arm%%:*}
            # warm_bracket.py reserves C<n> names for its controls: flip as P-<name>.
            flip "P-$arm"
            run "P-$name" 1 --tasks "$H1" --temperature 1 --seed-base $((1000 + n))
        done
        ;;
    T)
        [ -n "$WB" ] || { log "T needs H first"; exit 4; }
        log "begin T (closed loop, user delay 2 s)"
        n=0
        for arm in "TC1:$R2,$TS" "TX1:$R2,$TS,${TX:-$X1024}"; do
            n=$((n + 1)); name=${arm%%:*}
            flip "T-$arm"
            run "T-$name" 1 --tasks "$H1" --temperature 1 --seed-base $((2000 + n)) --user-delay 2 --resend exact
        done
        ;;
    *) log "unknown step $step"; exit 64 ;;
    esac
done
release_hold
log "session end xid $(xid_count)"
python3 "$D/summ.py" --table "$OUT" > "$OUT/table.md" 2>&1
