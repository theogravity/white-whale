#!/bin/bash
# Session driver of benchmarks/harness/plans/prefill-round2-combo.md (written 2026-12-19, not run yet).
# usage: session.sh [STEP...]; no STEP = the plan's full order. STEP = LABEL[:ENV=VAL,...] (a cold arm, arm.sh;
# BIG=1 / PLAN=1 / PLAN_ONLY=1 / VERIFY=1 allowed among the items) | W (warm c1 decode: warm_bracket.sh C XA C, PHASES=c1).
# Holds the GPU job lock for all steps, stops production once (STOP_PRODUCTION=1), stops at the first fault; the
# restore trap brings production back at the end, whatever happened.
D=$(cd "$(dirname "$0")" && pwd)
# A linked worktree has no deploy/.env: take the production checkout's env file (lib.sh expands a leading ~/).
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/bracket} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (white-whale:d457236)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
ALL4=WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1
# Traced identity boots (untimed): planning only, with the boot-only allocation traces (WW_ALLOC_TRACE is slow).
TR=WW_SCRATCH_RECOVERY_TRACE=1,WW_ALLOC_TRACE=1,PLAN_ONLY=1
[ $# -gt 0 ] || set -- C1 "XA:$ALL4,BIG=1" XB:WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1 C2:BIG=1 \
    XR:WW_ROUTE_READ_SM=1 XH:WW_HOT_BEFORE_COLD=1 C3 \
    "PC:$TR" "PA:$ALL4,$TR" "PB:WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,$TR" "PR:WW_ROUTE_READ_SM=1,VERIFY=1,$TR" \
    "PH:WW_HOT_BEFORE_COLD=1,$TR" W
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
for step in "$@"; do
    if [ "$step" = W ]; then
        log "begin W (warm c1: C / XA / C)"
        x0=$(xid_count)
        NO_RESTORE=1 WW_BENCH_OUT=$OUT/W PHASES=c1 env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" \
            C "XA:$ALL4" C > "$OUT/W.log" 2>&1
        rc=$?
        log "end W rc=$rc xid $x0 -> $(xid_count)"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "W failed: stop"; exit 5; }
        continue
    fi
    label=${step%%:*}; envs=""; [ "$label" = "$step" ] || envs=${step#*:}
    args=(); plan=0; big=0; verify=0; only=0
    IFS=, read -ra items <<< "$envs"
    for kv in "${items[@]}"; do
        case $kv in PLAN=1) plan=1 ;; BIG=1) big=1 ;; VERIFY=1) verify=1 ;; PLAN_ONLY=1) only=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label plan=$plan plan_only=$only verify=$verify big=$big env=[${args[*]}]"
    PLAN=$plan PLAN_ONLY=$only BIG=$big VERIFY=$verify env -u SHELLOPTS bash "$D/arm.sh" "$label" "${args[@]}"
    rc=$?
    summ=$(python3 "$D/table.py" --summary "$OUT" "$label" 2>/dev/null)
    log "end $label rc=$rc $summ"
    [ $rc = 0 ] || { log "$label failed (rc $rc): stop"; exit 5; }
    # Identity gate: a cold or planning hash off the references, or a verify mismatch, stops the session.
    case $summ in *DIFFER*) log "$label: identity gate failed: stop"; exit 5 ;; esac
done
log "session end xid $(xid_count)"
python3 "$D/table.py" "$OUT" C1 XA XB C2 XR XH C3 PC PA PB PR PH > "$OUT/table.md" 2>&1
