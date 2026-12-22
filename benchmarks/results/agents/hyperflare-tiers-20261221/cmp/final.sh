#!/bin/bash
# 2026-12-21 session hyperflare-20261221: session cmp-20261221's final.sh with the fixtures, seeds, order and
# measurement logic unchanged, for one more engine: `hyperflare` (NVIDIA hyperflare-inference, the `flare` runtime, on
# Local Inference Lab's 2.65 bpw TrellisMX core). It takes the vLLM arm's client path (an external OpenAI-compatible
# server: --external, --baseline, --no-metrics, SERVER=external, chat_template_kwargs for the app arms) with two
# changes for a server without vLLM's Prometheus names: long_decode.py --external-metrics none, and the /metrics
# snapshots are saved as Prometheus text (flare_*) plus the JSON snapshot (?format=json). Boot: hf_lib.sh hf_up (the
# model card's 2x 96 GB configuration); teardown hf_down (SIGTERM drain). The page-cache step: the core's Engram files
# are evicted before the boot (hf_evict_engram) and NOT read in afterwards (WARM_ENGRAM does not apply: the card's
# configuration serves Engram rows from disk with a 16G row cache, and the 189 GiB tables do not fit the page cache
# beside the run); residency is recorded at every phase. The White Whale and vLLM branches are removed (not re-run).
# Session cmp-20261221's header follows.
# 2026-12-21 session cmp-20261221: session cmp-20261220's final.sh (results/agents/session-cmp-20261221/cmp/final.sh), White
# Whale arms only, fixtures and measurement logic unchanged. Changes: paths (worktree /home/theo/src/ww-cmp3, this
# session's results dir); the native image is production's white-whale:c346924 (WW_IMAGE from arm.sh); PINS adds
# WW_PREFIX_OWN_OUTPUT_KV=1 (production's value, decode-KV reuse): the harness identity pins set it 0 and this session
# measures production, so the pin list ends with production's value (native-flags.env carries it too).
# 2026-12-20 session cmp-20261220: session cmp-1214's Part 2 final.sh (results/agents/session-cmp-1214-20261215/cmp/final.sh)
# with the fixtures and measurement logic unchanged. Changes: paths (worktree /home/theo/src/ww-cmp2, this session's
# results dir); the native image is production's white-whale:3688164 (WW_IMAGE from arm.sh); ambient() also records the CPU
# socket power cap (/sys/class/hwmon/hwmon5/power1_cap, amd_hsmp) and the GPU application / default clocks, and the cap
# goes into <run>.meta.
# 2026-12-15 session cmp-1214 (Part 2): copied from session V's final.sh (results/agents/final-vllm-20261214/final.sh) with
# the fixtures and measurement logic unchanged. Changes:
#   - the 1214 pack; native image from WW_IMAGE (the Part 1 final image), native flags from NATIVE_FLAGS_FILE (production's
#     own WW_* values read from the running production container before the session, WW_COLD_PLAN per the Part 1 decision);
#   - vLLM = ~/src/deepseek-flash-v4.1-dual-rtx-6000/compose/docker-compose.yml (the user's stack, unchanged) plus an
#     override that only sets DSV41_LMCACHE_DIR to a fresh per-run directory (deleted after the run);
#   - page cache: host_state snapshots (fincore of the two Engram shards, /proc/pressure, free) at serving, after the
#     shard read, after the prime and after the cold prompts; WARM_ENGRAM=1 (default) reads both shards once (cat to
#     /dev/null) after serving and before the warm-up request, for both engines alike;
#   - QUALITY=1: after the timed phases, GSM8K-200 + HumanEval-164 sandboxed with the vLLM repo's bench/run_quality.sh
#     (greedy, thinking off, as it specifies) and the harness needles (tools/needles.py 100k / 400k / 100k at 2,000
#     tokens), not timed.
# Session V's header follows.
# 2026-12-14 session V (final-vllm-20261214): copied from final-vllm-20261213/final.sh with the fixtures and measurement
# logic unchanged. Changes: image white-whale:4c1fe9e (= white-whale:latest, production); native boots pass production's
# own flags (native-flags.env, written by session.sh from the running production container, key and setup names
# excluded) before the pins below, and record the bench container's env difference to production ($label.envdiff);
# the key never goes on a command line (ww_curl with the harness header file, scrub_key); background helpers through
# harness_bg; client runs inside measure_begin / measure_end windows; the nested restore trap (session.sh restores);
# lib.sh's FATAL_RE for native; nvidia-smi compute apps without process names; no LiteLLM (lite) arms.
# final.sh <label> <native|vllm>   (2026-12-13 session V: native-vs-vLLM comparison on the final production configuration;
# from final-vllm-20261209/final.sh plus the agent-turn and planning phases of vllm_reference.sh / turn_ttft.py closed-loop)
# One FRESH boot of one engine, then the same client sequence against 127.0.0.1:8001 for both engines:
#   warm-up    one 64-token chat request
#   prime      six_streams.py --seed 26611502719397 --input 404000 --output 128 (vLLM: --baseline)
#   coding     long_decode.py C6 404k --rounds 2 (wave 0 = a second cold 6 x 404k prefill)
#   c1         long_decode.py C1 404k --rounds 2
#   final25k   decode.sh CLIENTS="6 1" WAVES=2 VARY=7 (25k coding edits; C6 wave 0 = six cold shared-prefix edits)
#   nhash      needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95
#   prompts    cold_prefill.py --timing-only: warm-up, set a cold, set a exact repeat, set b cold
#   short      decode.sh CLIENTS="1 4 6" WAVES=7 VARY=7
#   essay      long_ctx.sh WORDS=127000 WAVES=2 twice
#   needles    needle_hash.py --seed 4102 --words 127000
#   turn       agent-turn TTFT fixture: turn_ttft.py closed-loop's app_build.py arguments (--history 40000 --user-delay 2
#              --resend exact --clients 1, greedy), halves h1 (ud1) and h2 (ud2); with LITE=1 (native) also lu1 / lu2:
#              the same through LiteLLM's `DeepSeek V4.1 Flash Rust (deepseek)` route (history seed 20261213, so its
#              prompts are new to the engine)
#   planning   app_build.py arms as vllm_reference.sh: plan-t0, plan-t1-s1000, plan-t1-s20261210, code-t0,
#              code-t1-s20261210, plan-c3-t1-s1000
# Native: harness server_up (production.env + the production-only flags the harness pins off: WW_PREFIX_TURN_STEPS=1
#   WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536; observability WW_MOE_STATS=0 WW_STEP_TIMING=1), fresh prefix tier,
#   GPU core dumps, hang watchdog. vLLM: ~/llm/models/dsv41-flash-exl3.yml (project models) + a fresh LMCache disk dir.
REPO=/home/theo/src/ww-hyperflare-tiers
S=$REPO/benchmarks/results/agents/hyperflare-tiers-20261221
O=$S/cmp
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
label=$1; engine=${2:-hyperflare}
[ "$engine" = hyperflare ] || { echo "this session's final.sh runs the hyperflare engine only" >&2; exit 2; }
H=$REPO/benchmarks/harness
source $H/lib.sh
source $S/hf_lib.sh
install_restore_trap   # nested under session.sh: takes its own engine and helpers down; session.sh restores
harness_at_exit hf_down
bgkill() { local p; for p in "$@"; do [ -n "$p" ] || continue; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
VR=$HOME/src/deepseek-flash-v4.1-dual-rtx-6000
host_state() { # host_state TAG: page-cache residency of the core's Engram files, IO / memory pressure, free
    {
        echo "# host state during $label ($(date -Is)), $1"
        uptime; free -g
        echo "--- /proc/pressure/io"; cat /proc/pressure/io
        echo "--- /proc/pressure/memory"; cat /proc/pressure/memory
        echo "--- nr_dirty / nr_writeback"; grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat
        echo "--- page-cache residency of the core's Engram files (fincore -b)"
        fincore -b "${HF_ENGRAM[@]}"
        echo "--- hyperflare container memory"; docker stats --no-stream --format '{{.Name}} {{.MemUsage}} {{.CPUPerc}}' "$HF_NAME" 2>&1
    } > "$O/host-state-$label-$1.txt" 2>&1
    echo "engram_resident_$1=$(hf_resident)" >> "$O/$label.meta"
}
# Hyperflare's DeepSeek encoder rejects chat_template_kwargs.thinking (HTTP 400, probe P0) and takes enable_thinking
# (probe P1); the vLLM arms sent {"thinking": true, "reasoning_effort": "high"}
CTK='{"enable_thinking": true, "reasoning_effort": "high"}'
H1=plan-configurator-state,plan-fastapi-review
H2=plan-rust-async,plan-dashboard-spec
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
load_key
auth_header_file
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
# the vLLM arm's client flags; long_decode.py without vLLM's Prometheus checks
EXT=(--external --external-metrics none --tokenize-kwargs '{"enable_thinking": false}'); BASE_="--baseline --local-size"; NM=--no-metrics; WARMX=; APPX=(--chat-template-kwargs "$CTK")
snap() {
    ww_curl -s -m 20 http://127.0.0.1:8001/metrics | grep -E '^flare_' > "$O/$label.prom-$1.txt"
    ww_curl -s -m 20 'http://127.0.0.1:8001/metrics?format=json' > "$O/$label.metrics-$1.json"
    stamp "phase_$1"
}
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    echo "uptime: $(uptime)"; free -g | head -2; df -h /home | tail -1
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    nvidia-smi --query-gpu=index,clocks.applications.graphics,clocks.applications.memory,clocks.default_applications.graphics,clocks.default_applications.memory --format=csv -i 1,2
    echo "cpu_power_cap_uW: $(cat /sys/class/hwmon/hwmon5/power1_cap 2>&1) ($(cat /sys/class/hwmon/hwmon5/name 2>&1))"
}
fatal_re=$HF_FATAL_RE
CNAME=$HF_NAME
faulted() { docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
run() { # run <name> <cmd...>: client step, rc recorded (a failing client does not stop the run; a fault does)
    local n=$1; shift; local r=0
    measure_begin "$label-$n"; timeout 5400 "$@" || r=$?; measure_end
    echo "${n}_rc=$r $(date -Is)" >> "$O/$label.meta"; [ $r = 0 ] || crc=$((crc + 1))
}
ok() { ! faulted; }
app() { # app <name> <app_build args...>
    local n=$1; shift
    ok || return 0
    snap "app-$n-before"
    run "app_$n" $UV app_build.py --base http://127.0.0.1:8001 "${APPX[@]}" "$@" > "$O/$label-app-$n.jsonl" 2> "$O/$label-app-$n.err"
    snap "app-$n-after"
}
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=$engine"
echo "image=$HF_IMAGE image_id=$(docker image inspect $HF_IMAGE --format '{{.Id}}') version=$(docker image inspect $HF_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.version"}} {{index .Config.Labels "org.opencontainers.image.revision"}}') harness=$(git -C $REPO rev-parse --short HEAD)"
echo "core=$HF_CORE args=${HF_ARGS[*]}"
echo "xid_before=$xb"
echo "cpu_power_cap_uW=$(cat /sys/class/hwmon/hwmon5/power1_cap 2>&1)"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
harness_bg vram_sampler "$O/$label.vram"; vs=$HARNESS_BG_PID
rc=0; crc=0
hf_evict_engram; echo "engram_resident_before_boot=$(hf_resident)" >> "$O/$label.meta"
stamp boot_start
# ---- boot ----
t0=$(date +%s)
if hf_up; then up=1; else up=0; fi
echo "boot_to_serving_s=$(( $(date +%s) - t0 ))" >> "$O/$label.meta"
[ $up = 1 ] && docker exec $HF_NAME env 2>/dev/null | grep -E '^CUDA_|^NVIDIA_VISIBLE|^FLARE' | grep -vi key | sort > "$O/$label.env"
[ $up = 1 ] && ww_curl -s -m 20 http://127.0.0.1:8001/v1/models > "$O/$label.models.json"
stamp serving
host_state serving
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    snap boot
    ww_curl -s -m 900 -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; stamp warmup
    t=$(date +%s.%N)
    run prime $UV six_streams.py $BASE_ --seed 26611502719397 --input 404000 --output 128 --rounds 1 > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err"
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"; snap prime; host_state prime
    ok && { run coding $UV long_decode.py "${EXT[@]}" --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err"; snap coding; }
    ok && { run c1 $UV long_decode.py "${EXT[@]}" --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err"; snap c1; }
    ok && { run 25k env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="6 1" WAVES=2 VARY=7 bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1; snap final25k; }
    ok && { run nhash python3 -I $O/needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95 > "$O/$label-nhash.jsonl" 2> "$O/$label-nhash.err"; snap nhash; }
    if ok; then
        run pwarm python3 $REPO/tools/cold_prefill.py $NM --timing-only 5000,602047 > "$O/$label.warm" 2>&1
        for set in a w b; do
            case $set in a) cs="19000,602041 62000,602042 160000,602043"; x=;; w) cs="19000,602041 62000,602042 160000,602043"; x=$WARMX;; b) cs="19000,5817 62000,5818 160000,5819"; x=;; esac
            for c in $cs; do ok && run prompt_${set}_${c%%,*} python3 $REPO/tools/cold_prefill.py $NM $x --timing-only $c >> "$O/$label-$set.jsonl" 2>> "$O/$label-$set.err"; done
            snap prompts-$set
        done
        host_state prompts
    fi
    ok && { run short env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7 bash $H/decode.sh "$label-short" > "$O/$label-short.summary" 2>&1; snap short; }
    for e in 400k 400k2; do
        ok && { run essay_$e env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 bash $H/long_ctx.sh "$label-$e" > "$O/$label-$e.out" 2>&1; grep -q 'request_errors=0' "$O/$label-$e.out" || crc=$((crc + 1)); snap essay-$e; }
    done
    host_state essays
    ok && { run needles python3 -I $O/needle_hash.py --seed 4102 --words 127000 > "$O/$label-needles.jsonl" 2> "$O/$label-needles.err"; snap needles; }
    # ---- agent-turn TTFT (closed loop, greedy, 2 s user think time, exact re-send) ----
    app ud1 --tasks $H1 --history 40000 --user-delay 2 --resend exact --clients 1
    app ud2 --tasks $H2 --history 40000 --user-delay 2 --resend exact --clients 1
    # ---- planning and default (code) sets (vllm_reference.sh arms) ----
    app plan-t0 --tasks planning
    app plan-t1-s1000 --tasks planning --temperature 1 --seed-base 1000
    app plan-t1-s20261210 --tasks planning --temperature 1 --seed-base 20261210
    app code-t0 --tasks default
    app code-t1-s20261210 --tasks default --temperature 1 --seed-base 20261210
    app plan-c3-t1-s1000 --tasks planning --clients 3 --temperature 1 --seed-base 1000
    snap final
    host_state final
    if [ "${LLMBENCH:-0}" = 1 ] && ok; then
        # local-inference-lab/llm-inference-bench, the commands session llm-inference-bench-20261221 ran against White
        # Whale and vLLM (its WW_COMMAND.txt / WW_GSM8K_COMMAND.txt; tool commit 13ffdf5, its venv); only --output
        # differs. The key goes through the environment (LLM_BENCH_API_KEY), never argv.
        LB=/home/theo/src/llm-inference-bench; LBO=$S/llmbench; mkdir -p "$LBO"
        echo "llmbench_tool=$(git -C $LB rev-parse --short HEAD)" >> "$O/$label.meta"
        export LLM_BENCH_API_KEY=$API_KEY   # exported, not on a command line
        snap llmbench-before
        run llmbench_decode $LB/.venv/bin/python -I $LB/llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' --concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain --output "$LBO/$label-decode.json" --no-resume --no-calibration-cache --hw-monitor-interval 2 --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20 > "$LBO/$label-console.log" 2>&1
        snap llmbench-decode
        run llmbench_gsm8k $LB/.venv/bin/python -I $LB/llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' --test-profile gsm8k --profile-runs 200 --profile-concurrency 6 --display-mode plain --output "$LBO/$label-gsm8k.json" --no-resume > "$LBO/$label-gsm8k-console.log" 2>&1
        snap llmbench-gsm8k
        scrub_key "$LBO/$label"-*
    fi
    if [ "${QUALITY:-0}" = 1 ] && ok; then   # not timed: correctness only
        stamp quality_start
        # the probe's scripts (and tools/needles.py) send chat_template_kwargs.thinking, which Hyperflare rejects: they
        # go through ctk_proxy.py on :8002 (rewrites that key to enable_thinking; untimed phase only)
        harness_bg python3 -I "$S/ctk_proxy.py" 8002 http://127.0.0.1:8001 "$O/$label-ctk-proxy.log"; px=$HARNESS_BG_PID; sleep 1
        ( cd /tmp && PORT=8002 SERVED_MODEL="DeepSeek V4.1 Flash" OUT="$O/$label-quality-probe.jsonl" \
            timeout 7200 env -u SHELLOPTS bash "$VR/bench/run_quality.sh" ) > "$O/$label-quality.txt" 2>&1
        echo "quality_rc=$? $(grep -E 'GSM8K|HumanEval' "$O/$label-quality.txt" | tr '\n' ' ')" >> "$O/$label.meta"
        for nd in "100k:--seed 3901 --words 32000" "400k:--seed 4102 --words 127000" "100k-2k:--seed 3901 --words 32000 --max-tokens 2000"; do
            ok || break
            # shellcheck disable=SC2086
            timeout 3600 python3 "$REPO/tools/needles.py" --base http://127.0.0.1:8002 ${nd#*:} > "$O/$label-qneedles-${nd%%:*}.jsonl" 2>&1
            echo "qneedles_${nd%%:*}=$(grep summary "$O/$label-qneedles-${nd%%:*}.jsonl" | tr '\n' ' ')" >> "$O/$label.meta"
        done
        bgkill "$px"
        stamp quality_end
    fi
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $CNAME > "$O/$label.server.log" 2>&1
hf_down
bgkill $vs $smi
# never commit the key: replace it in every text output of this run
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
log="$O/$label.server.log"
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") warn_lines=$(grep -ciE 'warn' "$log") error_lines=$(grep -ciE 'error' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
exit $rc
