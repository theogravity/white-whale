#!/bin/bash
# Session driver of benchmarks/harness/plans/reuse-decode-kv.md (2026-12-20): decode-KV reuse (WW_PREFIX_OWN_OUTPUT_KV=1
# with the review H1 fix) against production's schedule, plus its quality gate. Adapted from
# turn-rows-20261220/session.sh (branch experiment/turn-rows).
# usage: WW_IMAGE=white-whale:<tag> session.sh [STEP...]; no STEP = QC1 QX QC2 Q T. Exit 75 = GPU job lock busy.
#   T       the #[ignore] GPU test cuda_e2e_reuse_decode_kv (production stopped; tools/test_gpu.sh, the lock inherited;
#           the 336-expert test cold plan, 25 min timeout; a failure is logged, not fatal).
#   Q2      quality boot again for the probes run 1 lost to driver bugs (needles.py under python3 -I, no EVALDATA):
#           ON: needles --own-turn, GSM8K + HumanEval, harness needles 400k / 100k; OFF: needles --own-turn, GSM8K +
#           HumanEval.
#   Q3      quality boot: chained GSM8K again with exemplars from item 1200, ON then OFF.
#   R       real clients: held boot, production's schedule + the flag (and WW_DEFAULT_MAX_TOKENS=65536), Claude Code and
#           omp through LiteLLM on one multi-turn tool task each (clients.sh), /metrics per client.
#   Q4      chained GSM8K, more pairs (Q4_WINDOWS, default 1400 1600; GSM8K has 1,319 items, so 1400 and 1600 both
#           mean no exemplars: run 4 used them, run 5 used 1100), ON then OFF.
#   Q<arm>  held cold boot (fresh private tier, harness pins incl. WW_PREFIX_OWN_OUTPUT_KV=0, WW_STEP_TIMING=1);
#           identity: plan1 greedy (pins; reference 621a01bf3ed2); flip to the arm: C = production's schedule
#           (WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1), X = C + WW_PREFIX_OWN_OUTPUT_KV=1; then, timed: planning C3
#           T = 1 seed base 1000 and 20261210, the agent-turn closed loop ud1, planning C1 T = 1 seed base 777, the 25.6k
#           six-client edits (two waves); tier size; release.
#   Q       quality boot (harness pins): flag ON, then OFF (runtime flips; multi-turn probes ON first so the OFF run's
#           exact snapshots cannot pre-empt ON's own-output restores): GSM8K-200 + HumanEval-164 (the vLLM stack's
#           sandboxed probe), chained GSM8K, own_recall (20 turns), needles --own-turn, the app default set greedy C1
#           (transcripts for task_check.py); ON only: harness needles 400k and 100k.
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
harness_at_exit auth_cleanup
stop_production
C=WW_PREFIX_TURN_STEPS=1,WW_IDLE_OWN_OUTPUT=1
X=$C,WW_PREFIX_OWN_OUTPUT_KV=1
H1=plan-configurator-state,plan-fastapi-review
PROBE=${PROBE:-$HOME/src/deepseek-flash-v4.1-dual-rtx-6000/bench/quality_probe_sandboxed.py}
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
[ $# -gt 0 ] || set -- QC1 QX QC2 Q T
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
snap() {    # snap LABEL: /metrics own_output
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$1.metrics.json"
    log "$1 own_output: $(python3 -c 'import json,sys; o=json.load(open(sys.argv[1])).get("own_output") or {}; print({k: o.get(k) for k in ("kv","kv_stores","kv_restores","kv_restore_rows_saved","kv_reused_decode_rows","kv_prefer_exact","kv_parent_missing","kv_derived_restores","kv_derived_rows_saved","restores_exact")})' "$OUT/$1.metrics.json" 2>&1)"
}
run() {     # run LABEL TIMED(0|1) CLIENTS APP_BUILD_ARGS...: one client run in c3_split.py's layout
    local label=$1 timed=$2 clients=$3; shift 3
    local since t0 rc; since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$label.metrics-before.json"
    local cmd=(python3 -I "$REPO/tools/app_build.py" --base "$BASE" --clients "$clients" "$@"
        --transcripts "$OUT/$label-tr" --log-cmd "docker logs -t --since {since} $SERVICE")
    if [ "$timed" = 1 ]; then
        python3 "$REPO/tools/ww_measure.py" run "reuse-decode-kv $label" -- "${cmd[@]}" > "$OUT/$label.jsonl" 2> "$OUT/$label.err"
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
probe() {   # probe LABEL CMD...: one untimed quality probe, its engine log and a fault check
    local label=$1; shift
    local since t0 rc; since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    timeout 1700 "$@" > "$OUT/$label.out" 2> "$OUT/$label.err"; rc=$?
    docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/$label.engine.log.gz"
    log "$label rc=$rc s=$(( $(date +%s) - t0 )) $(tail -c 400 "$OUT/$label.out" | tr '\n' ' ')"
    fault "$label" "$since"
}
hold_boot() {   # hold_boot ARM: one held cold boot (fresh private tier), harness pins, step timing
    WD=$OUT/W-$1-$(date +%Y%m%dT%H%M%S)
    log "boot $1 (held cold boot, fresh tier)"
    ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=none WW_BENCH_OUT=$WD BOOT_ENV="WW_STEP_TIMING=1${HB_ENV:+ $HB_ENV}" \
        env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" > "$WD.log" 2>&1 ) &
    WB=$!
    while [ ! -e "$WD/HOLDING" ]; do
        kill -0 "$WB" 2>/dev/null || { log "$1 ended without holding: $(tail -3 "$WD.log" | tr '\n' ' ')"; WB=""; exit 5; }
        sleep 20
    done
    [ "$(xid_count)" = "$X0" ] || { log "$1: Xid changed: stop"; exit 9; }
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -lms 1000 > "$OUT/$1.vram.csv" 2>/dev/null &
    SMI=$!
    docker exec "$SERVICE" env | grep -E '^WW_(PREFIX_TURN|IDLE_OWN_OUTPUT=|PREFIX_OWN_OUTPUT_KV|DEFER_CHECK)' | sort > "$OUT/held-$1.env"
    log "$1 holding"
}
tier() {    # tier ARM: private prefix tier size (the hold's scratch tier)
    local dir; dir=$(find "$WD" -maxdepth 3 -type d -name 'prefix-scratch*' | head -1)
    log "$1 tier: $( [ -n "$dir" ] && du -sb "$dir" | cut -f1 ) bytes in ${dir:-?}"
}
quality_set() {   # quality_set ON|OFF: the probes with the flag in that state
    local s=$1 v; v=$([ "$1" = ON ] && echo 1 || echo 0)
    flip "q$s:WW_PREFIX_OWN_OUTPUT_KV=$v"
    snap "q$s-before"
    probe "chain-$s" python3 -I "$REPO/benchmarks/harness/quality_multiturn.py" --base "$BASE" --out "$OUT/chain-$s.jsonl" \
        --chain 4 --n 200 --exemplars 8 --conc 4
    probe "recall-$s" python3 -I "$REPO/tools/own_recall.py" --base "$BASE" --out "$OUT/recall-$s.jsonl" \
        --conversations 8 --turns 20 --history 20000 --conc 4
    probe "ownturn-$s" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102 --own-turn
    probe "probe-$s" env PORT="$PORT" SERVED_MODEL="$WW_MODEL_ID" EVALDATA="$HOME/dsv41-evaldata" OUT="$OUT/probe-$s.jsonl" python3 -I "$PROBE"
    run "app-$s" 0 1 --tasks default
    snap "q$s-after"
}
load_key || exit 2
auth_header_file || exit 2
: "${WW_MODEL_ID:=DeepSeek V4.1 Flash}"
for step in "$@"; do
    case $step in
    T)
        log "T: GPU test cuda_e2e_reuse_decode_kv"
        ( set -a; . "$REPO/benchmarks/harness/production.env"; set +a
          unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
          # The production plan pins ~61 GiB of cold experts, over tools/ww_build.sh's 32 GiB test cap (the first two
          # runs stalled in Model::open): the 336-expert subset of session router-early-fp8-push, no hot pin.
          export WW_COLD_PLAN=$D/cold-test-plan.json WW_PREFIX_TURN_STEPS=0 WW_IDLE_OWN_OUTPUT=0
          export WW_FLASHINFER_DIR="${WW_FLASHINFER_DIR:-$(sed -n "s/^WW_FLASHINFER_DIR=//p" "$_prod/deploy/.env" | tail -1)}"; : "${WW_FLASHINFER_DIR:=$HOME/.cache/flashinfer-946200de-handoff}"; export WW_FLASHINFER_DIR
          timeout -k 30 1500 env -u SHELLOPTS bash "$REPO/tools/test_gpu.sh" cuda_e2e_reuse_decode_kv -- --nocapture ) > "$OUT/T.log" 2>&1
        rc=$?
        log "T rc=$rc $(grep -E 'test result|panicked|Error' "$OUT/T.log" | tail -3 | tr '\n' ' ')"
        [ "$(xid_count)" = "$X0" ] || { log "T: Xid changed: stop"; exit 9; }
        [ $rc = 0 ] || log "T failed (rc $rc; recorded, the session goes on)"
        continue ;;
    Q)
        hold_boot Q
        quality_set ON
        probe "qn400-ON" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102 --words 127000
        probe "qn100-ON" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102
        quality_set OFF
        tier Q
        release_hold
        continue ;;
    Q2)
        hold_boot Q2
        for s in ON OFF; do
            flip "q$s:WW_PREFIX_OWN_OUTPUT_KV=$([ $s = ON ] && echo 1 || echo 0)"
            probe "ownturn-$s" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102 --own-turn
            probe "probe-$s" env PORT="$PORT" SERVED_MODEL="$WW_MODEL_ID" EVALDATA="$HOME/dsv41-evaldata" OUT="$OUT/probe-$s.jsonl" python3 -I "$PROBE"
            if [ $s = ON ]; then
                probe "qn400-ON" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102 --words 127000
                probe "qn100-ON" env -C "$REPO/tools" python3 needles.py --base "$BASE" --seed 4102
            fi
            snap "q2$s"
        done
        tier Q2
        release_hold
        continue ;;
    Q3)
        # Second chained-GSM8K sample (run 1 had flips 3:1 against ON on 4 flips): another exemplar window
        hold_boot Q3
        for s in ON OFF; do
            flip "q$s:WW_PREFIX_OWN_OUTPUT_KV=$([ $s = ON ] && echo 1 || echo 0)"
            probe "chain2-$s" python3 -I "$REPO/benchmarks/harness/quality_multiturn.py" --base "$BASE" \
                --out "$OUT/chain2-$s.jsonl" --chain 4 --n 200 --exemplars 8 --exemplar-start 1200 --conc 4
            snap "q3$s"
        done
        tier Q3
        release_hold
        continue ;;
    R)
        # Real clients (coordinator check 1, 2026-12-21): production's settings + the flag, on the production port
        # (LiteLLM's api_base); Claude Code and omp each run one multi-turn tool task (clients.sh).
        HB_ENV="WW_DEFAULT_MAX_TOKENS=65536" hold_boot R
        flip "armR:$X"
        snap "R-before"
        env -u SHELLOPTS bash "$D/clients.sh" "$OUT" "$BASE" >> "$OUT/session.log" 2>&1
        snap "R-after"
        fault R "$(date -u -d '-40 min' +%Y-%m-%dT%H:%M:%SZ)"
        tier R
        release_hold
        continue ;;
    Q4)
        # Two more chained-GSM8K pairs (coordinator check 2): exemplars from items 1,400 and 1,600, ON then OFF
        hold_boot Q4
        for w in ${Q4_WINDOWS:-1400 1600}; do
            for s in ON OFF; do
                flip "q$s:WW_PREFIX_OWN_OUTPUT_KV=$([ $s = ON ] && echo 1 || echo 0)"
                probe "chain$w-$s" python3 -I "$REPO/benchmarks/harness/quality_multiturn.py" --base "$BASE" \
                    --out "$OUT/chain$w-$s.jsonl" --chain 4 --n 200 --exemplars 8 --exemplar-start "$w" --conc 4
            done
        done
        snap "q4"
        tier Q4
        release_hold
        continue ;;
    QC*) set_=$C ;;
    QX*) set_=$X ;;
    *) log "unknown step $step"; exit 64 ;;
    esac
    arm=${step#Q}
    hold_boot "$arm"
    run "plan1-$arm" 0 1 --tasks plan-configurator-state
    flip "arm$arm:$set_"
    run "c3-${arm}a" 1 3 --tasks planning --temperature 1 --seed-base 1000
    run "c3-${arm}b" 1 3 --tasks planning --temperature 1 --seed-base 20261210
    run "ud1-$arm" 1 1 --tasks "$H1" --history 40000 --user-delay 2 --resend exact
    run "c1-$arm" 1 1 --tasks planning --temperature 1 --seed-base 777
    since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    ( cd "$REPO/tools" && python3 "$REPO/tools/ww_measure.py" run "reuse-decode-kv e25-$arm" -- \
        python3 edit_scaling.py --clients 6 --waves 2 --vary 7 --base "$BASE" ) > "$OUT/e25-$arm.jsonl" 2> "$OUT/e25-$arm.err"
    log "e25-$arm rc=$? $(python3 "$D/summ.py" --line "$OUT" "e25-$arm" 2>/dev/null)"
    fault "e25-$arm" "$since"
    snap "end-$arm"
    tier "$arm"
    release_hold
    sleep 20
done
log "session end xid $(xid_count)"
python3 "$D/summ.py" --table "$OUT" > "$OUT/table.md" 2>&1
rm -rf "$OUT"/W-*/prefix-scratch* 2>/dev/null
