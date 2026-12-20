#!/bin/bash
# Session driver of benchmarks/harness/plans/request-fixed-cost.md (from session prompt-route-host-path's).
# usage: session.sh [STEP...]; no STEP = the plan's full order. STEP = G (GPU identity test) | W (warm c1 decode:
# warm_bracket.sh C X C) | LABEL[:ENV=VAL,...] (a cold arm, arm.sh; BIG=1 / PLAN_ONLY=1 / NSYS=1 allowed among the
# items). Every arm also gets production's five prompt-path flags (ALL5, as production.env). Holds the GPU job lock
# for all steps, stops production once (STOP_PRODUCTION=1), stops at the first fault; the restore trap brings
# production back at the end.
D=$(cd "$(dirname "$0")" && pwd)
# A linked worktree has no deploy/.env: take the production checkout's env file (lib.sh expands a leading ~/).
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/bracket} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (white-whale:<sha> of the branch)}"
mkdir -p "$WW_BENCH_OUT" /tmp/ww-rs/nsys
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
ALL5=WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1,WW_X_PUSH_EARLY=2
[ $# -gt 0 ] || { echo "usage: session.sh STEP... (see the plan)" >&2; exit 2; }
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
for step in "$@"; do
    if [ "$step" = G ]; then
        log "begin G (GPU identity test ${GTEST:?set GTEST})"
        x0=$(xid_count)
        # The production plan pins 61 GiB of cold experts, over tools/ww_build.sh's 32 GiB test cap: the 336-expert
        # subset of session owner-chain-fusion and no hot pin. production.env carries the five prompt-path flags.
        ( set -a; . "$REPO/benchmarks/harness/production.env"; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
          export WW_COLD_PLAN="$D/cold-test-plan.json" WW_PREFIX_TURN_STEPS=0
          export WW_FLASHINFER_DIR="${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}"
          cd "$REPO" && env -u SHELLOPTS bash tools/test_gpu.sh $GTEST -- --nocapture ) > "$OUT/G.log" 2>&1
        rc=$?
        log "end G rc=$rc xid $x0 -> $(xid_count); $(grep -E 'fixed cost|test result' "$OUT/G.log" | tr '\n' ' ')"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "G failed: stop"; exit 5; }
        continue
    fi
    if [ "$step" = W ]; then
        log "begin W (warm c1: C / X / C, runtime flips on one primed engine)"
        x0=$(xid_count)
        NO_RESTORE=1 WW_BENCH_OUT=$OUT/W PHASES=c1 env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" \
            C "X:${WX:?set WX}" C > "$OUT/W.log" 2>&1
        rc=$?
        log "end W rc=$rc xid $x0 -> $(xid_count)"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "W failed: stop"; exit 5; }
        continue
    fi
    label=${step%%:*}; envs=""; [ "$label" = "$step" ] || envs=${step#*:}
    args=(); big=0; only=0; nsys=0; agent=0; long=0
    IFS=, read -ra items <<< "$ALL5,$envs"
    for kv in "${items[@]}"; do
        case $kv in WARM=*) export WARM=${kv#WARM=} ;; BIG=1) big=1 ;; PLAN_ONLY=1) only=1 ;; AGENT=1) agent=1 ;; LONG=1) long=1 ;; NSYS=1) nsys=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label plan_only=$only nsys=$nsys big=$big env=[${args[*]}]"
    LONG=$long AGENT=$agent PLAN_ONLY=$only BIG=$big NSYS=$nsys env -u SHELLOPTS bash "$D/arm.sh" "$label" "${args[@]}"
    rc=$?
    summ=$(python3 "$D/table.py" --summary "$OUT" "$label" 2>/dev/null)
    log "end $label rc=$rc $summ"
    [ $rc = 0 ] || { log "$label failed (rc $rc): stop"; exit 5; }
    # Identity gate: a cold hash off the session's controls, a planning hash off the reference or a verify mismatch
    # stops the session.
    case $summ in *DIFFER*) log "$label: identity gate failed: stop"; exit 5 ;; esac
done
log "session end xid $(xid_count)"
python3 "$D/table.py" "$OUT" ${TABLE_LABELS:-C1 X C2} > "$OUT/table.md" 2>&1
