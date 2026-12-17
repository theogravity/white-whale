#!/bin/bash
# Step 1 (plan): the GPU identity tests through tools/test_gpu.sh, production environment (production.env's WW_*
# values without the container paths WW_PREFIX_DIR / WW_SWAP_DIR and without WW_COLD_PLAN: its pinned cold experts
# exceed tools/ww_build.sh's 32 GiB cap, session cmp-1214's T step). Production and every harness engine must be down.
#   $1 = divergence | same | cross | all
S=$(cd "$(dirname "$0")" && pwd); O=$S/T; mkdir -p "$O"
WT=/home/theo/src/ww-lanes-threaded
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
cd "$WT" || exit 2
export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
docker ps --format '{{.Names}}' | grep -E -x 'white-whale|white-whale-bench|dsv41-flash-exl3' && { log "an engine is running: refuse"; exit 3; }
PRODENV=$(grep -E '^WW_' benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=' | xargs)
run() { # run LABEL FILTER EXTRA_ENV...
    local label=$1 filter=$2; shift 2
    local t0=$(date +%s)
    # shellcheck disable=SC2086
    env $PRODENV WW_PREFIX_TURN_STEPS=0 WW_THINK_STYLE=none "$@" env -u SHELLOPTS bash tools/test_gpu.sh "$filter" -- --nocapture --exact > "$O/$label.log" 2>&1
    local rc=$?
    log "$label rc=$rc in $(( $(date +%s) - t0 )) s: $(grep -E '^test result:' "$O/$label.log" | grep -v ' 0 passed; 0 failed' | tail -1) :: $(grep -E 'pipeline selection|same-session lanes identity|prompt lanes identity|differs|panicked' "$O/$label.log" | tail -3 | tr '\n' '|')"
    return $rc
}
rc=0
case ${1:-all} in
    divergence|all)
        run divergence model::batch::tests::cuda_pipeline_prefill_selection WW_ACT_TRACE=1 WW_PREFILL_TIMING=1 WW_LANES_TEST_CHUNKS=4 || rc=1 ;;&
    same|all)
        run same model::prompt_lanes_forward::tests::cuda_same_session_lanes_matches_serial WW_PROMPT_LANES=2 || rc=1 ;;&
    cross|all)
        run cross model::prompt_lanes_forward::tests::cuda_prompt_lanes_matches_serial WW_PROMPT_LANES=2 WW_PROMPT_LANES_THREADED=1 || rc=1 ;;
esac
git checkout -q -- src/api/testdata tests/fixtures/api ww-top/tests/fixtures 2>/dev/null
log "gpu tests done rc=$rc; Xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
exit $rc
