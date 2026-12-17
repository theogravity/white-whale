#!/bin/bash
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
REPO=/home/theo/llm/white-whale
O=$REPO/benchmarks/results/agents/final-vllm-20261213
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
export WW_IMAGE=white-whale:e2b992d
label=$1; engine=$2
H=$REPO/benchmarks/harness
export WW_EXTRA_COMPOSE="-f $O/core-compose.yml"
source $H/lib.sh
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
VC=$HOME/llm/models/dsv41-flash-exl3.yml
VPD=$HOME/llm/models
VO=$O/vllm-lmcache-$label.yml
LMC=lmcache-final-$label
CTK='{"thinking": true, "reasoning_effort": "high"}'
H1=plan-configurator-state,plan-fastapi-review
H2=plan-rust-async,plan-dashboard-spec
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
[ $engine = vllm ] && [ -e $HOME/.cache/dsv41-flash-exl3/$LMC ] && { echo "lmcache dir $LMC exists: refusing" >&2; echo 2 > "$O/DONE-$label"; exit 2; }
load_key
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
if [ $engine = vllm ]; then EXT=--external; BASE_=--baseline; NM=--no-metrics; WARMX=; APPX=(--chat-template-kwargs "$CTK")
else EXT=; BASE_=; NM=; WARMX=--expect-cache-hit; APPX=(--log-cmd "docker logs -t --since {since} $SERVICE"); fi
snap() {
    if [ $engine = native ]; then
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"
    else
        curl -s -m 20 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/metrics | grep -E '^vllm:' | grep -v '_created' > "$O/$label.prom-$1.txt"
    fi
    stamp "phase_$1"
}
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    echo "uptime: $(uptime)"; free -g | head -2; df -h /home | tail -1
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
}
fatal_re='error 700|terminating worker|illegal memory|Could not retire|Warp MMU|POISON CHECK FAILED|engine marked unavailable'
[ $engine = vllm ] && fatal_re='illegal memory|EngineDeadError|CUDA error|Xid|RuntimeError: CUDA|NCCL error'
CNAME=$SERVICE; [ $engine = vllm ] && CNAME=dsv41-flash-exl3
faulted() { [ -e "$O/HANG-$label" ] || docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
run() { # run <name> <cmd...>: client step, rc recorded (a failing client does not stop the run; a fault does)
    local n=$1; shift; local r=0
    timeout 5400 "$@" || r=$?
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
[ $engine = native ] && echo "image=$WW_IMAGE image_id=$(docker image inspect $WW_IMAGE --format '{{.Id}}') revision=$(docker image inspect $WW_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') args=WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1 harness=$(git -C $REPO rev-parse --short HEAD)"
[ $engine = vllm ] && echo "image=dsv41-flash-1017-exl3-3bpw-sm120-lmcache image_id=$(docker image inspect dsv41-flash-1017-exl3-3bpw-sm120-lmcache --format '{{.Id}}') compose=$VC sha256=$(sha256sum $VC | cut -c1-16) lmcache_dir=/root/.cache/$LMC"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1 & smi=$!
vram_sampler "$O/$label.vram" & vs=$!
rc=0; crc=0; wd=
stamp boot_start
# ---- boot ----
if [ $engine = native ]; then
    if server_up WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1; then up=1; else up=0; fi
    [ $up = 1 ] && { docker exec $SERVICE env | grep -E '^CUDA_|^WW_|^RAYON' | grep -vi key | sort > "$O/$label.env"; env -u SHELLOPTS bash $O/watchdog.sh "$O" "$label" & wd=$!; }
else
    stop_production
    server_down
    printf 'services:\n  dsv41-flash-exl3:\n    environment:\n      DSV41_LMCACHE_DIR: /root/.cache/%s\n' "$LMC" > "$VO"
    docker compose -p models --project-directory "$VPD" -f $VC -f $VO up -d >> "$O/$label.meta" 2>&1 || rc=1
    up=0
    for i in $(seq 1 360); do
        curl -sf -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/v1/models >/dev/null && { up=1; break; }
        docker ps -q -f name='^dsv41-flash-exl3$' | grep -q . || break
        sleep 5
    done
    [ $up = 1 ] && docker exec dsv41-flash-exl3 env | grep -E '^CUDA_|^DSV41_|^EXL3_|^DS41_|^VLLM_' | grep -vi key | sort > "$O/$label.env"
fi
stamp serving
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    snap boot
    curl -s -m 900 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; stamp warmup
    t=$(date +%s.%N)
    run prime $UV six_streams.py $BASE_ --seed 26611502719397 --input 404000 --output 128 --rounds 1 > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err"
    echo "prime_wall_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"; snap prime
    ok && { run coding $UV long_decode.py $EXT --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err"; snap coding; }
    ok && { run c1 $UV long_decode.py $EXT --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err"; snap c1; }
    ok && { run 25k env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="6 1" WAVES=2 VARY=7 bash $H/decode.sh "$label-c6-25k" > "$O/$label-c6-25k.summary" 2>&1; snap final25k; }
    ok && { run nhash python3 -I $O/needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95 > "$O/$label-nhash.jsonl" 2> "$O/$label-nhash.err"; snap nhash; }
    if ok; then
        run pwarm python3 $REPO/tools/cold_prefill.py $NM --timing-only 5000,602047 > "$O/$label.warm" 2>&1
        for set in a w b; do
            case $set in a) cs="19000,602041 62000,602042 160000,602043"; x=;; w) cs="19000,602041 62000,602042 160000,602043"; x=$WARMX;; b) cs="19000,5817 62000,5818 160000,5819"; x=;; esac
            for c in $cs; do ok && run prompt_${set}_${c%%,*} python3 $REPO/tools/cold_prefill.py $NM $x --timing-only $c >> "$O/$label-$set.jsonl" 2>> "$O/$label-$set.err"; done
            snap prompts-$set
        done
    fi
    ok && { run short env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7 bash $H/decode.sh "$label-short" > "$O/$label-short.summary" 2>&1; snap short; }
    for e in 400k 400k2; do
        ok && { run essay_$e env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=2 bash $H/long_ctx.sh "$label-$e" > "$O/$label-$e.out" 2>&1; grep -q 'request_errors=0' "$O/$label-$e.out" || crc=$((crc + 1)); snap essay-$e; }
    done
    ok && { run needles python3 -I $O/needle_hash.py --seed 4102 --words 127000 > "$O/$label-needles.jsonl" 2> "$O/$label-needles.err"; snap needles; }
    # ---- agent-turn TTFT (closed loop, greedy, 2 s user think time, exact re-send) ----
    app ud1 --tasks $H1 --history 40000 --user-delay 2 --resend exact --clients 1
    app ud2 --tasks $H2 --history 40000 --user-delay 2 --resend exact --clients 1
    if [ $engine = native ] && [ "${LITE:-0}" = 1 ]; then
        for h in 1 2; do
            hv=H$h
            ok || break
            snap "app-lu$h-before"
            run app_lu$h $UV app_build.py --base http://127.0.0.1:4000 --model "DeepSeek V4.1 Flash Rust (deepseek)" \
                --log-cmd "docker logs -t --since {since} $SERVICE" --tasks "${!hv}" --history 40000 --history-seed 20261213 \
                --user-delay 2 --resend exact --clients 1 > "$O/$label-app-lu$h.jsonl" 2> "$O/$label-app-lu$h.err"
            snap "app-lu$h-after"
        done
    fi
    # ---- planning and default (code) sets (vllm_reference.sh arms) ----
    app plan-t0 --tasks planning
    app plan-t1-s1000 --tasks planning --temperature 1 --seed-base 1000
    app plan-t1-s20261210 --tasks planning --temperature 1 --seed-base 20261210
    app code-t0 --tasks default
    app code-t1-s20261210 --tasks default --temperature 1 --seed-base 20261210
    app plan-c3-t1-s1000 --tasks planning --clients 3 --temperature 1 --seed-base 1000
    snap final
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
[ -n "$wd" ] && kill $wd 2>/dev/null
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $CNAME > "$O/$label.server.log" 2>&1
if [ $engine = native ]; then
    ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1; du -sh "$O/prefix-scratch" >> "$O/$label.meta" 2>&1
    server_down
else
    docker cp dsv41-flash-exl3:/root/.cache/lmcache-server.log "$O/$label.lmcache-server.log" >/dev/null 2>&1
    docker compose -p models --project-directory "$VPD" -f $VC -f $VO down --timeout 240 >> "$O/$label.meta" 2>&1
    du -sh $HOME/.cache/dsv41-flash-exl3/$LMC >> "$O/$label.meta" 2>&1
    docker run --rm -v $HOME/.cache/dsv41-flash-exl3:/c alpine:3 rm -rf /c/$LMC
    echo "lmcache_dir_removed=$([ -e $HOME/.cache/dsv41-flash-exl3/$LMC ] && echo no || echo yes) shm_files=$(ls /dev/shm | wc -l)" >> "$O/$label.meta"
fi
kill $vs $smi 2>/dev/null
# never commit the key: replace it in every text output of this run
for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && grep -qF "$API_KEY" "$f" 2>/dev/null && sed -i "s|$API_KEY|\$API_KEY|g" "$f"; done
log="$O/$label.server.log"
[ $engine = native ] && { n=0; mkdir -p "$O/cores"; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/cores/$label.$(basename $f)"; n=$((n+1)); done; echo "cores_copied=$n" >> "$O/$label.meta"; rm -rf "$O"/prefix-scratch/*; }
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") out_of_memory_lines=$(grep -ci 'out of memory' "$log") moe_oom_retry_lines=$(grep -c 'MoE allocation OOM' "$log") exhausted=$(grep -c 'recovery=exhausted' "$log") request_error_lines=$(grep -c 'request error id=' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
