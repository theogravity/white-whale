#!/bin/bash
# Part 2 of session turn-rows (plan §6, amendment): session.sh's cold step failed (`python3 -I` hides tools/six_streams.py)
# and its K step found no pick (X's closed loop restored at own-output replays, never at a new-gap turn clip).
# Boot A (held cold boot, harness pins): per runtime arm C1 / X / C2 / X2 (session.sh's flag sets, flipped on the idle
# engine) a 5k warm-up and one cold ~60k prompt, each arm its own seed (a new prefix: no restore); single-turn prompts have
# no turn-clip candidates, so the gaps cannot change their schedule. Then, on X, the planning set greedy at C3
# (WW_HEAD_PARALLEL_MIXED=1, production's) with transcripts: g3-X; resend.py picks up to 3 requests restored at a turn
# clip closer than 1,024 rows to the previous restore. Boots K1..K3 (fresh tier each, X flags): re-send pick i verbatim
# as the first request; restored must be 0 and the output hash equal g3-X's.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run2} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
C=WW_PREFIX_TURN_STEPS=1,WW_IDLE_OWN_OUTPUT=1
X=$C,WW_PREFIX_TURN_MIN_GAP=256,WW_PREFIX_TURN_END_GAP=1024
X0=$(xid_count)
WB=""; WD=""
release_hold() { [ -n "$WB" ] || return 0; touch "$WD/RELEASE"; wait "$WB" 2>/dev/null; log "warm_bracket exit rc=$?"; WB=""; }
harness_at_exit release_hold
hold_boot() {
    WD=$OUT/W-$1
    log "boot $1 (held cold boot, fresh tier)"
    ( NO_RESTORE=1 HOLD=1 HOLD_MEASURE=0 PRIME=none WW_BENCH_OUT=$WD BOOT_ENV="WW_STEP_TIMING=1" \
        env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" > "$WD.log" 2>&1 ) &
    WB=$!
    while [ ! -e "$WD/HOLDING" ]; do kill -0 "$WB" 2>/dev/null || { log "boot $1 ended without holding"; WB=""; exit 5; }; sleep 20; done
    [ "$(xid_count)" = "$X0" ] || { log "$1: XID $X0 -> $(xid_count): stop"; exit 9; }
}
flipx() {   # flipx NAME SET
    local i
    for i in 1 2 3 4 5 6 7 8 9 10; do
        python3 -I "$REPO/benchmarks/harness/warm_bracket.py" flip "arm$1:$2" > "$OUT/flip-$1.json" 2>&1 && return 0
        sleep 15
    done
    log "flip $1 failed"; exit 6
}
log "part 2 start: image $WW_IMAGE xid $X0"
load_key || exit 2
auth_header_file || exit 2
hold_boot A
k=0
for arm in C1 X C2 X2; do
    case $arm in C*) set_=$C ;; X*) set_=$X ;; esac
    flipx "$arm" "$set_"
    k=$((k + 1))
    python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,$((602100 + k)) > "$OUT/cold-$arm.warm" 2>&1
    python3 "$REPO/tools/ww_measure.py" run "turn-rows cold-$arm" -- \
        python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 19000,$((602040 + k)) > "$OUT/cold-$arm.jsonl" 2> "$OUT/cold-$arm.err"
    log "cold-$arm rc=$? $(grep -o '"prompt_tokens": [0-9]*\|"ttft_s": [0-9.]*' "$OUT/cold-$arm.jsonl" | tr '\n' ' ')"
done
# Greedy C3 on X (identity source), then the picks
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
python3 -I "$REPO/tools/app_build.py" --base "$BASE" --clients 3 --tasks planning --transcripts "$OUT/g3-X-tr" \
    --log-cmd "docker logs -t --since {since} $SERVICE" > "$OUT/g3-X.jsonl" 2> "$OUT/g3-X.err"
log "g3-X rc=$?"
docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/g3-X.engine.log.gz"
[ "$(xid_count)" = "$X0" ] || { log "XID $X0 -> $(xid_count): stop"; exit 9; }
docker logs "$SERVICE" 2>&1 | grep -E "$FATAL_RE" | head -3 > "$OUT/A.fatal"
[ -s "$OUT/A.fatal" ] && { log "A: fatal lines: stop"; exit 8; }
python3 -I "$D/resend.py" pick "$OUT/g3-X.jsonl" "$OUT/K-picks.json" 3 --log "$OUT/g3-X.engine.log.gz" >> "$OUT/session.log" 2>&1 \
    || { log "no picks"; exit 4; }
log "A tier: $(du -sb "$WD/prefix-scratch" 2>/dev/null | cut -f1) bytes"
release_hold
n=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$OUT/K-picks.json")
for i in $(seq 0 $((n - 1))); do
    sleep 20
    hold_boot "K$i"
    flipx "K$i" "$X"
    since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    python3 -I "$D/resend.py" send "$OUT/K-picks.json" "$OUT/g3-X-tr" "$OUT/K-resend.jsonl" --base "$BASE" --index "$i" >> "$OUT/session.log" 2>&1
    log "K$i resend rc=$?"
    docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/K$i.engine.log.gz"
    [ "$(xid_count)" = "$X0" ] || { log "XID $X0 -> $(xid_count): stop"; exit 9; }
    release_hold
done
log "part 2 end xid $(xid_count)"
