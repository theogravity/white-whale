#!/bin/bash
# Session driver of plans/owner-window-critical-path.md (copied from session cold-prefetch-copy-hide). usage:
# session.sh STEP... where STEP = H=LABEL:ARM;ARM;... (held sweep, held.sh) | LABEL:MODE[:ENV=VAL,...] (cold boot,
# arm.sh; PLAN=1 / BIG=1 / VERIFY=1 allowed among the ENV items). Holds the GPU job lock for all steps; stops at the first fault;
# production is restored once at the end (restore trap).
D=$(cd "$(dirname "$0")" && pwd)
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap)"
for step in "$@"; do
    if [ "${step#H=}" != "$step" ]; then
        rest=${step#H=}; hlabel=${rest%%:*}; IFS=';' read -ra harms <<< "${rest#*:}"
        log "begin held $hlabel arms=[${harms[*]}]"
        env -u SHELLOPTS bash "$D/held.sh" "$hlabel" "${harms[@]}"
        rc=$?
        log "end held $hlabel rc=$rc"
        [ $rc = 0 ] || { log "$hlabel failed (rc $rc): stop"; exit 5; }
        continue
    fi
    IFS=: read -r label mode envs <<< "$step"
    args=(); plan=0; big=0; verify=0
    IFS=, read -ra items <<< "$envs"
    for kv in "${items[@]}"; do
        case $kv in PLAN=1) plan=1 ;; BIG=1) big=1 ;; VERIFY=1) verify=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label mode=$mode plan=$plan big=$big env=[${args[*]}]"
    PLAN=$plan BIG=$big VERIFY=$verify env -u SHELLOPTS bash "$D/arm.sh" "$label" "$mode" "${args[@]}"
    rc=$?
    summ=$(python3 - "$OUT/$label.jsonl" "$OUT/$label-plan.jsonl" <<'PY'
import json, sys
out = []
for line in open(sys.argv[1]) if len(sys.argv) > 1 else []:
    if line.startswith("{"):
        d = json.loads(line)
        out.append(f"{d['seed']}:{d['prompt_tokens']}:{d['ttft_s']:.2f}s:{d.get('content_sha256', '')[:12]}")
for line in (open(sys.argv[1].replace('.jsonl', '-505k.jsonl')) if len(sys.argv) > 1 and __import__('os').path.exists(sys.argv[1].replace('.jsonl', '-505k.jsonl')) else []):
    if line.startswith("{"):
        d = json.loads(line)
        out.append(f"505k:{d['prompt_tokens']}:{d['ttft_s']:.2f}s:{d.get('content_sha256', '')[:12]}")
try:
    for line in open(sys.argv[2]):
        d = json.loads(line)
        if d.get("summary"):
            out.append(f"plan:{d['sha256'][:12]}")
except FileNotFoundError:
    pass
print(" ".join(out))
PY
)
    log "end $label rc=$rc $summ"
    [ $rc = 0 ] || { log "$label failed (rc $rc): stop"; exit 5; }
done
log "session end xid $(xid_count)"
