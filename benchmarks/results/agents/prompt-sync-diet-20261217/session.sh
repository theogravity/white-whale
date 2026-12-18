#!/bin/bash
# Session driver of plans/prompt-sync-diet.md (bracket; copied from session cold-prefetch-copy-hide). usage:
# session.sh STEP... (G = GPU identity test, W = warm decode check, or LABEL:MODE[:ENV=VAL,...] with PLAN=1 / BIG=1
# allowed among the ENV items). Holds the GPU job lock for all steps; stops at the first fault; production is
# restored once at the end (restore trap). The worktree has no deploy/.env: the production checkout's env file.
D=$(cd "$(dirname "$0")" && pwd)
export WW_ENV_FILE=${WW_ENV_FILE:-$(sed -n 's/^WW_ENV_FILE=//p' /home/theo/llm/white-whale/deploy/.env | sed "s|^~|$HOME|")} WW_PROD_REPO=/home/theo/llm/white-whale
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/bracket} STOP_PRODUCTION=1
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take 21600 || exit 75
install_restore_trap
stop_production
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap)"
for step in "$@"; do
    if [ "$step" = G ]; then
        log "begin G (GPU identity test)"
        x0=$(xid_count)
        # The production plan pins 61 GiB of cold experts, over tools/ww_build.sh's 32 GiB test cap (session cmp-1214):
        # a 336-expert subset (layers 0-20, 4.4 GiB) and no hot pin (which would not fit beside a small plan).
        ( set -a; . "$REPO/benchmarks/harness/production.env"; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
          export WW_COLD_PLAN="$D/cold-test-plan.json" WW_PREFIX_TURN_STEPS=0
          export WW_FLASHINFER_DIR="${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}"
          cd "$REPO" && env -u SHELLOPTS bash tools/test_gpu.sh cuda_prompt_sync_diet_matches -- --nocapture ) > "$OUT/G.log" 2>&1
        rc=$?
        log "end G rc=$rc xid $x0 -> $(xid_count); $(grep -E 'sync diet on arm|test result' "$OUT/G.log" | tr '\n' ' ')"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "G failed: stop"; exit 5; }
        continue
    fi
    if [ "$step" = W ]; then
        log "begin W (warm decode check: C / X / C, c1)"
        x0=$(xid_count)
        NO_RESTORE=1 WW_BENCH_OUT=$OUT/W PHASES=${W_PHASES:-c1} env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" \
            C X:WW_PROMPT_SYNC_DIET=1 C > "$OUT/W.log" 2>&1
        rc=$?
        log "end W rc=$rc xid $x0 -> $(xid_count)"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "W failed: stop"; exit 5; }
        continue
    fi
    IFS=: read -r label mode envs <<< "$step"
    args=(); plan=0; big=0
    IFS=, read -ra items <<< "$envs"
    for kv in "${items[@]}"; do
        case $kv in PLAN=1) plan=1 ;; BIG=1) big=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label mode=$mode plan=$plan big=$big env=[${args[*]}]"
    NO_RESTORE=1 PLAN=$plan BIG=$big env -u SHELLOPTS bash "$D/arm.sh" "$label" "$mode" "${args[@]}"
    rc=$?
    summ=$(python3 - "$OUT/$label.jsonl" "$OUT/$label-plan.jsonl" <<'PY'
import json, sys
out = []
for line in open(sys.argv[1]) if len(sys.argv) > 1 else []:
    if line.startswith("{"):
        d = json.loads(line)
        out.append(f"{d['seed']}:{d['prompt_tokens']}:{d['ttft_s']:.2f}s:{d.get('content_sha256', '')[:12]}")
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
