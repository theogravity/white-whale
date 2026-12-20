#!/bin/bash
# GPU identity tests of the fix paths (qualification): cuda_prompt_sync_diet_matches with production.env, (a) as is,
# (b) WW_MOE_HEADROOM_MIB=24000; the production cold plan pins 61 GiB, over tools/ww_build.sh's 32 GiB test cap: the
# 336-expert test plan of session owner-chain-fusion (cold-test-plan.json) and no hot pin, as the route-host-path session; (every diet-chunk capacity check under the headroom: the keep-pool branch).
cd /home/theo/src/ww-prime || exit 2
Q=$PWD/benchmarks/results/agents/prime-regression-20261220/qual
export WW_BENCH_OUT=$Q/gputest WW_SESSION_DIR=$Q/gputest STOP_PRODUCTION=1
mkdir -p "$WW_BENCH_OUT"
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 10800 9 || exit 75
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9
source benchmarks/harness/lib.sh
install_restore_trap
stop_production
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
for arm in a b; do
    extra=(WW_GPU_TEST_ARM=$arm WW_COLD_PLAN=$Q/cold-test-plan.json WW_PREFIX_TURN_STEPS=0); [ $arm = b ] && extra+=(WW_MOE_HEADROOM_MIB=24000)
    ( set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR WW_HOT_PIN
      env "${extra[@]}" env -u SHELLOPTS bash tools/test_gpu.sh cuda_prompt_sync_diet_matches -- --nocapture ) \
        > "$Q/gpu-test-$arm.log" 2>&1
    rc=$?; echo "$(date -Is) gpu test $arm rc=$rc $(grep -E '^test result' "$Q/gpu-test-$arm.log" | tr '\n' ' ') xid=$(xid_count)" >> "$Q/run.log"
done
