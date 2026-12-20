#!/bin/bash
# Session driver of benchmarks/harness/plans/collect-wait.md (written 2026-12-19, not run yet).
# usage: session.sh [STEP...]; no STEP = the plan's full order. STEP = LABEL[:ENV=VAL,...] (a cold arm, arm.sh;
# PLAN=1 / QUALITY=1 allowed among the items). Every arm gets BASE (the round-2 candidate's four levers) first.
# Holds the GPU job lock for all steps, stops production once (STOP_PRODUCTION=1), stops at the first fault; the
# restore trap brings production back at the end, whatever happened.
D=$(cd "$(dirname "$0")" && pwd)
# A linked worktree has no deploy/.env: take the production checkout's env file (lib.sh expands a leading ~/).
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/bracket} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (the collect-wait image, plan section 4)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
# The base of every arm: the round-2 candidate's levers (plan section 1; drop the ones its bracket rejects).
BASE_LEVERS=${BASE_LEVERS-WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1}
SHARE_PLAN=WW_BALANCE_PLAN=/plans/owner-share-1214.json
[ $# -gt 0 ] || set -- C1 "XD:WW_COLD_AFTER_X=1,PLAN=1" "XS53:WW_PROMPT_OWNER_SHARE=0.53,$SHARE_PLAN,QUALITY=1" \
    "XS56:WW_PROMPT_OWNER_SHARE=0.56,$SHARE_PLAN,QUALITY=1" C2:QUALITY=1
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) base [$BASE_LEVERS] steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
labels=()
for step in "$@"; do
    label=${step%%:*}; envs=""; [ "$label" = "$step" ] || envs=${step#*:}
    args=(); plan=0; quality=0
    IFS=, read -ra items <<< "$BASE_LEVERS,$envs"
    for kv in "${items[@]}"; do
        case $kv in PLAN=1) plan=1 ;; QUALITY=1) quality=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label plan=$plan quality=$quality env=[${args[*]}]"
    PLAN=$plan QUALITY=$quality env -u SHELLOPTS bash "$D/arm.sh" "$label" "${args[@]}"
    rc=$?
    labels+=("$label")
    summ=$(python3 "$D/table.py" --summary "$OUT" "$label" 2>/dev/null)
    log "end $label rc=$rc $summ"
    [ $rc = 0 ] || { log "$label failed (rc $rc): stop"; exit 5; }
    # Identity gate of the exact arms (C*, XD): a cold or planning hash off the references stops the session. The
    # owner-share arms (XS*) are not bit-identical by design: their hashes are recorded, the quality suite decides.
    case $label:$summ in XS*) ;; *:*DIFFER*) log "$label: identity gate failed: stop"; exit 5 ;; esac
done
log "session end xid $(xid_count)"
python3 "$D/table.py" "$OUT" "${labels[@]}" > "$OUT/table.md" 2>&1
