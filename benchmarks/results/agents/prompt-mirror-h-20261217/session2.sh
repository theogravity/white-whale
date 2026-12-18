#!/bin/bash
# Session prompt-mirror-h (plan: benchmarks/harness/plans/prompt-mirror-h.md).
# usage: env -u SHELLOPTS bash session2.sh IMAGE STAGE...   (second run: one probe per prompt; T with WW_FLASHINFER_DIR)   (stages: T C1 M1 C2 V, in the plan's order)
# One GPU job lock for the whole session (lib.sh gpu_lock_take: exit 75 while another job holds it); production is
# stopped by the first stage and restored by the harness restore trap at the end (STOP_PRODUCTION=1).
set -u
S=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$S/../../../.." && pwd)
IMAGE=$1; shift
export WW_BENCH_OUT=$S/out2 WW_SESSION_DIR=$S/out2 STOP_PRODUCTION=1 WW_IMAGE=$IMAGE
mkdir -p "$S/out2"
source "$ROOT/benchmarks/harness/lib.sh"
install_restore_trap
gpu_lock_take || exit 75
load_key || exit 1
auth_header_file
harness_at_exit auth_cleanup
LOG=$S/run2.log
log() { echo "$(date -Is) $*" | tee -a "$LOG"; }
xid() { journalctl -k 2>/dev/null | grep -c Xid || true; }
X0=$(xid)
metrics() { ww_curl -s -m 20 "$BASE/metrics"; }
S1=20261217; S2=20261317; S3=20261417
TIMED="19000,$S1 62000,$((S1 + 1)) 19000,$S2 62000,$((S2 + 1)) 160000,$S3"
log "session start: image $IMAGE stages $*; Xid $X0; cpu cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null); /home free $(df -h --output=avail /home | tail -1)"
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit --format=csv >> "$LOG" 2>&1
xid_check() { local x; x=$(xid); [ "$x" = "$X0" ] || { log "NEW Xid ($X0 -> $x) $1: stopping"; exit 5; }; }
sampler() { nvidia-smi --query-gpu=timestamp,index,memory.free --format=csv,noheader,nounits -i "${WW_GPUS:-1,2}" -lms 1000 > "$1"; }
grep_log() {
    local f=$OUT/$1.server.log
    echo "$1 log: OOM retries $(grep -c 'recovery=retry' "$f"), scratch recoveries $(grep -c 'scratch recovery' "$f"), out-of-memory $(grep -ci 'out of memory' "$f"), CUDA errors $(grep -c 'CUDA error' "$f"), mirror lines $(grep -c 'prompt mirror' "$f")"
}

# arm NAME PHASES ENV=VAL...: boot, warm-up, the timed cold prompts (PHASES has "prompts") and / or the planning
# greedy fixture (PHASES has "plan"), metrics, log, down.
arm() {
    local name=$1 phases=$2; shift 2
    # apply_env exports each arm's settings into this shell: clear the previous arm's (run 1's C2 inherited M1's flag).
    unset WW_PROMPT_MIRROR_H WW_PROMPT_MIRROR_VERIFY
    log "arm $name boot: $*"
    harness_bg sampler "$OUT/$name.vram.csv"; local sp=$HARNESS_BG_PID
    server_up "$@" || { log "arm $name: boot failed"; kill "$sp"; save_log "$name"; server_down; exit 4; }
    xid_check "after boot $name"
    metrics > "$OUT/$name.metrics-boot.json"
    python3 "$ROOT/tools/cold_prefill.py" --base "$BASE" --timing-only "5000,$((S1 + 7))" > "$OUT/$name.warm" 2>&1
    if [[ $phases == *prompts* ]]; then
        measure_begin "$name"
        # One probe per prompt: a request from another client on the port fails that probe's check
        # (requests_started 2); the row is kept (passed false) and the next prompt still runs.
        : > "$OUT/$name.jsonl"
        local item
        for item in $TIMED; do
            python3 "$ROOT/tools/cold_prefill.py" --base "$BASE" --timing-only "$item" >> "$OUT/$name.jsonl" 2>> "$OUT/$name.err" \
                || log "arm $name: probe $item failed its check (kept, see $name.err)"
        done
        measure_end
        log "arm $name prompts rc done: $(python3 "$S/summ.py" "$OUT/$name.jsonl")"
    fi
    if [[ $phases == *vprompt* ]]; then
        python3 "$ROOT/tools/cold_prefill.py" --base "$BASE" --timing-only "19000,$S1" > "$OUT/$name.jsonl" 2> "$OUT/$name.err"
        log "arm $name verify prompt: $(python3 "$S/summ.py" "$OUT/$name.jsonl")"
    fi
    if [[ $phases == *plan* ]]; then
        timeout 2400 python3 "$ROOT/tools/app_build.py" --base "$BASE" --tasks planning \
            --log-cmd "docker logs -t --since {since} white-whale-bench" > "$OUT/$name.plan.jsonl" 2> "$OUT/$name.plan.err"
        log "arm $name planning greedy rc=$?: digest $(tail -1 "$OUT/$name.plan.jsonl" | python3 -c 'import json,sys; s=json.load(sys.stdin); print(s["sha256"][:12], " ".join(k + "=" + v[:12] for k, v in sorted((s.get("hashes") or {}).items())))')"
    fi
    metrics > "$OUT/$name.metrics.json"
    log "arm $name mirror counters: $(python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); print({k: v for k, v in m.items() if k.startswith("prompt_mirror")})' "$OUT/$name.metrics.json")"
    save_log "$name"
    server_down
    kill "$sp" 2>/dev/null
    rm -rf "$OUT/prefix-scratch"/*
    log "$(grep_log "$name")"
    log "arm $name VRAM min free MiB (GPU1/GPU2): $(python3 "$S/vram_min.py" "$OUT/$name.vram.csv")"
    xid_check "after arm $name"
}

for stage in "$@"; do
    case $stage in
        T)
            log "stage T: GPU identity test"
            stop_production
            (
                set -a; . "$ROOT/benchmarks/harness/production.env"; set +a
                unset WW_PREFIX_DIR WW_SWAP_DIR
                export WW_COLD_PLAN=$ROOT/plans/cold-planning-1214.json
                export WW_FLASHINFER_DIR=${WW_FLASHINFER_DIR:-$HOME/.cache/flashinfer-946200de-handoff}
                # The model's host memory (production ~64 GiB) does not fit the default 32 GiB build scope.
                export WW_BUILD_MEM_HIGH=90G WW_BUILD_MEM_MAX=100G
                cd "$ROOT" && env -u SHELLOPTS bash tools/test_gpu.sh cuda_prompt_mirror_matches -- --nocapture
            ) > "$OUT/T.log" 2>&1
            log "stage T rc=$?: $(grep -E 'test result|^(C|M|M verify|C again):|Error|panicked' "$OUT/T.log" | tail -8 | tr '\n' ' ')"
            xid_check "after T"
            ;;
        C*) arm "$stage" prompts ;;
        M*) arm "$stage" prompts WW_PROMPT_MIRROR_H=1 ;;
        V) arm "$stage" vprompt,plan WW_PROMPT_MIRROR_H=1 WW_PROMPT_MIRROR_VERIFY=1 ;;
        *) log "unknown stage $stage"; exit 2 ;;
    esac
done
log "session end; Xid $(xid)"
