#!/bin/bash
# Session driver of benchmarks/harness/plans/interleave-revival.md (written 2026-12-19, not run yet).
# usage: session.sh [STEP...]; no STEP = the plan's full order: G W I P T.
#   G  GPU identity test cuda_prefill_interleave_matches (production WW_* settings without container paths, the
#      336-expert test plan, no hot pin; tools/test_gpu.sh holds the GPU job lock we hold)
#   W  warm_bracket.sh C X1024 C on one boot (PRIME=cold, PHASES=plan1,app,c6: the C1 / C6 guards), then HOLD=1
#   I  identity on the held engine: planning half H1 at --clients 3, greedy, harness pins (WW_PREFIX_TURN_STEPS=0),
#      three history seeds x (fresh, replayed): off/on, on/off, off/off (control)
#   P  the T = 1 bracket on the held engine, production's turn steps (WW_PREFIX_TURN_STEPS=1): prime pass, then
#      C X1024 X512 C X512 X1024 C, each arm both planning halves at --clients 3 with its own seed base
#   T  closed loop (user think time 2 s), H1 at --clients 3, T = 1, turn steps on: C X C X, own seed bases
# W must run before I / P / T (they need the held engine); the hold is released at the end (or on any exit).
# Holds the GPU job lock for all steps, stops production once (STOP_PRODUCTION=1) and stops at the first fault; the
# restore trap brings production back at the end, whatever happened. Every client run < 10 min; timed runs (P, T)
# are ww_measure windows, identity runs (I) are not.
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
X0=$(xid_count)
WB=""
release_hold() {
    [ -n "$WB" ] || return 0
    touch "$OUT/W/RELEASE"; wait "$WB" 2>/dev/null; log "warm_bracket exit rc=$?"; WB=""
}
harness_at_exit release_hold
[ $# -gt 0 ] || set -- G W I P T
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
    W)
        log "begin W (warm bracket C / X1024 / C, PHASES=plan1,app,c6, then hold)"
        load_key || exit 2
        auth_header_file || exit 2
        ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=cold PHASES=plan1,app,c6 WW_BENCH_OUT=$OUT/W \
            env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" C "X1024:$X1024" C > "$OUT/W.log" 2>&1 ) &
        WB=$!
        while [ ! -e "$OUT/W/HOLDING" ]; do
            kill -0 "$WB" 2>/dev/null || { log "W ended without holding: $(tail -3 "$OUT/W.log" | tr '\n' ' ')"; WB=""; exit 5; }
            sleep 20
        done
        [ "$(xid_count)" = "$X0" ] || { log "W: Xid changed: stop"; exit 9; }
        log "W holding; $(grep -iE 'verdict|identity' "$OUT/W/report.md" 2>/dev/null | head -3 | tr '\n' ' ')"
        docker exec "$SERVICE" env | grep -E '^WW_(HEAD_PARALLEL|PREFIX_TURN|PREFILL_INTERLEAVE|PROMPT_ORDER|PREFILL_CHUNK)' \
            | sort > "$OUT/held.env"
        ;;
    I)
        [ -n "$WB" ] || { log "I needs W first"; exit 4; }
        log "begin I (identity: H1, C3, greedy, pins)"
        # Seed A: off fresh, on replayed. Seed B: on fresh, off replayed. Seed C: off fresh, off replayed (control).
        flip C;                 run IA-off-fresh 0 --tasks "$H1" --history-seed 20261219
        flip "X1024:$X1024";    run IB-on-replay 0 --tasks "$H1" --history-seed 20261219
        flip "X1024:$X1024";    run IC-on-fresh 0 --tasks "$H1" --history-seed 20261220
        flip C;                 run ID-off-replay 0 --tasks "$H1" --history-seed 20261220
        flip C;                 run IE-off-fresh 0 --tasks "$H1" --history-seed 20261221
        flip C;                 run IF-off-replay 0 --tasks "$H1" --history-seed 20261221
        verdict=$(python3 "$D/summ.py" --identity "$OUT")
        log "identity: $verdict"
        case $verdict in *DIFFER*) log "identity gate failed: stop"; exit 5 ;; esac
        ;;
    P)
        [ -n "$WB" ] || { log "P needs W first"; exit 4; }
        log "begin P (T = 1 bracket, turn steps on)"
        # Prime: the first request of every task restores the same prefix in every arm.
        flip "P0:$TS"; run P0-prime-a 0 --tasks "$H1" --temperature 1 --seed-base 9001
        run P0-prime-b 0 --tasks "$H2" --temperature 1 --seed-base 9001
        n=0
        for arm in "C1:$TS" "X1024a:$TS,$X1024" "X512a:$TS,$X512" "C2:$TS" "X512b:$TS,$X512" "X1024b:$TS,$X1024" "C3:$TS"; do
            n=$((n + 1)); seed=$((1000 + n)); name=${arm%%:*}
            flip "$arm"
            run "P-$name-h1" 1 --tasks "$H1" --temperature 1 --seed-base "$seed"
            run "P-$name-h2" 1 --tasks "$H2" --temperature 1 --seed-base "$seed"
        done
        ;;
    T)
        [ -n "$WB" ] || { log "T needs W first"; exit 4; }
        log "begin T (closed loop, user delay 2 s)"
        n=0
        for arm in "TC1:$TS" "TX1:$TS,${TX:-$X1024}" "TC2:$TS" "TX2:$TS,${TX:-$X1024}"; do
            n=$((n + 1)); name=${arm%%:*}
            flip "$arm"
            run "T-$name" 1 --tasks "$H1" --temperature 1 --seed-base $((2000 + n)) --user-delay 2 --resend exact
        done
        ;;
    *) log "unknown step $step"; exit 64 ;;
    esac
done
flip C
release_hold
log "session end xid $(xid_count)"
python3 "$D/summ.py" --table "$OUT" > "$OUT/table.md" 2>&1
