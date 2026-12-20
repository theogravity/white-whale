#!/bin/bash
# Decode impact of WW_PROMPT_OWNER_SHARE (2026-12-19; report: benchmarks/reports/collect-wait-20261219.md §5).
# Four boots, one warm_bracket.sh run each (single control arm C = the boot values, PRIME=cold, PHASES=c6,c1,plan1):
#   C1 (four round-2 flags), S50 (+ share 0.50 + plan), S53 (+ share 0.53 + plan), C2. C1 and S53 hold after their
#   phases for one cold 505k prompt (160000,602043), timed. Holds the GPU lock, stops production once, restores at exit.
D=$(cd "$(dirname "$0")" && pwd)
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/run} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (white-whale:60f07d5)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
BOOT_BASE="WW_PROMPT_SYNC_DIET=1 WW_PROMPT_FUSE_CHAIN=1 WW_ROUTE_READ_SM=1 WW_HOT_BEFORE_COLD=1 WW_EXPERT_BALANCE_TIMING=1 WW_PREFIX_TURN_STEPS=0"
PLANF=WW_BALANCE_PLAN=/plans/owner-share-1214.json
[ $# -gt 0 ] || set -- "C1:hold" "S50:WW_PROMPT_OWNER_SHARE=0.50 $PLANF" "S53:hold:WW_PROMPT_OWNER_SHARE=0.53 $PLANF" C2
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
for step in "$@"; do
    label=${step%%:*}; rest=${step#"$label"}; rest=${rest#:}; hold=0
    case $rest in hold) hold=1; rest="" ;; hold:*) hold=1; rest=${rest#hold:} ;; esac
    A=$OUT/$label; x0=$(xid_count)
    log "begin $label hold=$hold boot_env=[$BOOT_BASE $rest]"
    # The share arms change prompt arithmetic, so their prime cannot match the frozen references: record mode makes
    # each share boot's own prime the reference of its phases (hashes are compared with the controls' afterwards).
    rec=0; case $label in S*) rec=1 ;; esac
    ( WW_REF_RECORD=$rec NO_RESTORE=1 WW_BENCH_OUT=$A PRIME=cold PHASES=c6,c1,plan1 HOLD=$hold HOLD_MEASURE=0 BOOT_ENV="$BOOT_BASE $rest" \
        env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" C > "$OUT/$label.log" 2>&1 ) &
    wb=$!
    if [ $hold = 1 ]; then
        while kill -0 $wb 2>/dev/null && [ ! -e "$A/HOLDING" ]; do sleep 10; done
        if [ -e "$A/HOLDING" ]; then
            load_key >/dev/null 2>&1
            python3 "$REPO/tools/ww_measure.py" run "$label-505k" -- \
                python3 "$REPO/tools/cold_prefill.py" --base "${WW_BASE:-http://127.0.0.1:${WW_PORT:-8001}}" --timing-only 160000,602043 > "$A/cold-505k.jsonl" 2> "$A/cold-505k.err"
            log "$label 505k rc=$? $(grep -h ttft_s "$A/cold-505k.jsonl" | head -1 | cut -c1-200)"
            touch "$A/RELEASE"
        fi
    fi
    wait $wb; rc=$?
    log "end $label rc=$rc xid $x0 -> $(xid_count)"
    [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "$label failed: stop"; exit 5; }
done
log "session end xid $(xid_count)"
