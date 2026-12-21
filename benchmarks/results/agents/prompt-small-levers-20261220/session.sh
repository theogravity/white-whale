#!/bin/bash
# Session driver of benchmarks/harness/plans/prompt-small-levers.md (from session request-fixed-cost's session.sh).
# usage: session.sh STEP...  STEP =
#   P                            the model-free F5 bit probe (benchmarks/micro/qb16-epilogue-probe-20261220.cu,
#                                binary $PROBE_BIN) on the first inference GPU
#   G                            the GPU identity test cuda_prompt_small_levers_match (tools/test_gpu.sh)
#   LABEL[:ENV=VAL,...]          a cold arm (arm.sh; BIG=1 / PLAN_ONLY=1 / NSYS=1 allowed among the items)
#   PR=LABEL[:ENV=VAL,...]       a six-client 404k cold prime (warm_bracket.sh PRIME=cold) booted with the items;
#                                then the arms in PR_ARMS_<LABEL> (default `C`) with PHASES_<LABEL> (default plan1)
# Every arm also gets production's six prompt-path flags (ALL6, as production.env). Holds the GPU job lock for all
# steps, stops production once (STOP_PRODUCTION=1), stops at the first fault; the restore trap brings production
# back at the end.
D=$(cd "$(dirname "$0")" && pwd)
# A linked worktree has no deploy/.env: take the production checkout's env file (lib.sh expands a leading ~/).
_prod=${WW_PROD_REPO:-$(git -C "$D" worktree list --porcelain | sed -n '1s/^worktree //p')}
[ -n "${WW_ENV_FILE:-}" ] || export WW_ENV_FILE=$(sed -n 's/^WW_ENV_FILE=//p' "$_prod/deploy/.env" 2>/dev/null | head -1)
export WW_BENCH_OUT=${WW_BENCH_OUT:-$D/bracket} STOP_PRODUCTION=1
: "${WW_IMAGE:?set WW_IMAGE (white-whale:<sha> of the branch)}"
mkdir -p "$WW_BENCH_OUT"
source "$D/../../../harness/lib.sh"
log() { echo "$(date -Is) $*" | tee -a "$OUT/session.log"; }
gpu_lock_take "${LOCK_WAIT:-0}" || exit 75
install_restore_trap
stop_production
ALL6=WW_PROMPT_SYNC_DIET=1,WW_PROMPT_FUSE_CHAIN=1,WW_ROUTE_READ_SM=1,WW_HOT_BEFORE_COLD=1,WW_X_PUSH_EARLY=2,WW_DEFER_CHECKPOINT_DECODER=1
[ $# -gt 0 ] || { echo "usage: session.sh STEP... (see the plan)" >&2; exit 2; }
log "session start: image $WW_IMAGE xid $(xid_count) power_cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null) steps [$*]"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm,clocks.mem,power.limit --format=csv,noheader >> "$OUT/session.log"
for step in "$@"; do
    if [ "$step" = P ]; then
        g=$(echo "${WW_GPUS:-1,2}" | cut -d, -f1)
        uuid=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader)
        log "begin P (F5 bit probe on GPU $g)"
        x0=$(xid_count)
        CUDA_VISIBLE_DEVICES=$uuid "${PROBE_BIN:?set PROBE_BIN}" > "$OUT/P.log" 2>&1
        rc=$?
        log "end P rc=$rc xid $x0 -> $(xid_count); $(grep -E '^verdict' "$OUT/P.log")"
        [ "$(xid_count)" = "$x0" ] || { log "P: new Xid: stop"; exit 5; }
        # Plan, P: not bit-identical = F5 stops (the G test and the X1 / X12 arms would only measure a lossy path).
        grep -q '^verdict: bit-identical' "$OUT/P.log" || { log "P: not bit-identical: F5 stops, session stops for re-planning"; exit 5; }
        continue
    fi
    if [ "$step" = G ]; then
        log "begin G (GPU identity test cuda_prompt_small_levers_match)"
        x0=$(xid_count)
        # The production plan pins 61 GiB of cold experts, over tools/ww_build.sh's 32 GiB test cap: the 336-expert
        # subset of session owner-chain-fusion and no hot pin. production.env carries the six prompt-path flags.
        ( set -a; . "$REPO/benchmarks/harness/production.env"; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
          export WW_COLD_PLAN="$D/cold-test-plan.json" WW_PREFIX_TURN_STEPS=0
          export WW_FLASHINFER_DIR="${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}"
          cd "$REPO" && env -u SHELLOPTS bash tools/test_gpu.sh cuda_prompt_small_levers_match -- --nocapture ) > "$OUT/G.log" 2>&1
        rc=$?
        log "end G rc=$rc xid $x0 -> $(xid_count); $(grep -E 'small levers|test result' "$OUT/G.log" | tr '\n' ' ')"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "G failed: stop"; exit 5; }
        continue
    fi
    if [ "${step%%=*}" = PR ]; then
        spec=${step#PR=}; label=${spec%%:*}; envs=""; [ "$label" = "$spec" ] || envs=${spec#*:}
        boot="${ALL6//,/ }${envs:+ ${envs//,/ }}"
        av=PR_ARMS_$label; pv=PHASES_$label; arms=${!av:-C}; phases=${!pv:-plan1}
        log "begin $label (cold six-client 404k prime, boot [$boot], arms [$arms], phases $phases)"
        x0=$(xid_count)
        # 250 ms free-VRAM sampler for the whole boot (warm_bracket.py samples every 2 s and keeps only the minimum);
        # vram_phases.py cuts it per phase from runner.log.
        nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -lms 250 \
            -i "${WW_GPUS:-1,2}" -f "$OUT/$label.vram" &
        smi=$!
        # shellcheck disable=SC2086
        NO_RESTORE=1 PRIME=cold BOOT_ENV="$boot" PHASES=$phases WW_BENCH_OUT=$OUT/$label \
            env -u SHELLOPTS bash "$REPO/benchmarks/harness/warm_bracket.sh" $arms > "$OUT/$label.log" 2>&1
        rc=$?
        kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
        log "end $label rc=$rc xid $x0 -> $(xid_count); $(python3 "$D/vram_phases.py" "$OUT" "$label" 2>&1 | tr '\n' ' ')"
        [ $rc = 0 ] && [ "$(xid_count)" = "$x0" ] || { log "$label failed: stop"; exit 5; }
        continue
    fi
    label=${step%%:*}; envs=""; [ "$label" = "$step" ] || envs=${step#*:}
    args=(); big=0; only=0; nsys=0
    IFS=, read -ra items <<< "$ALL6,$envs"
    for kv in "${items[@]}"; do
        case $kv in WARM=*) export WARM=${kv#WARM=} ;; BIG=1) big=1 ;; PLAN_ONLY=1) only=1 ;; NSYS=1) nsys=1 ;; "") ;; *) args+=("$kv") ;; esac
    done
    log "begin $label plan_only=$only nsys=$nsys big=$big env=[${args[*]}]"
    PLAN_ONLY=$only BIG=$big NSYS=$nsys env -u SHELLOPTS bash "$D/arm.sh" "$label" "${args[@]}"
    rc=$?
    summ=$(python3 "$D/table.py" --summary "$OUT" "$label" 2>/dev/null)
    log "end $label rc=$rc $summ"
    [ $rc = 0 ] || { log "$label failed (rc $rc): stop"; exit 5; }
    # Identity gate: a cold hash off the session's first control or a planning hash off the reference stops the session.
    case $summ in *DIFFER*) log "$label: identity gate failed: stop"; exit 5 ;; esac
done
log "session end xid $(xid_count)"
python3 "$D/table.py" "$OUT" ${TABLE_LABELS:-C1 X1 X2 X12 C2} > "$OUT/table.md" 2>&1
