#!/bin/bash
# Session llm-inference-bench-20261221: White Whale then vLLM on the community tool, one GPU-lock window.
# Run: env -u SHELLOPTS nohup bash session.sh > session.log 2>&1 &
set -u
OUT=/home/theo/src/ww-llmbench/benchmarks/results/agents/llm-inference-bench-20261221
TOOL=/home/theo/src/llm-inference-bench
PY=$TOOL/.venv/bin/python
MEASURE=/home/theo/llm/white-whale/tools/ww_measure.py
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors
        /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
GSM8K_RUNS=${GSM8K_RUNS:-200}
export MODEL_CLI_NO_UPDATE=1
LLM_BENCH_API_KEY=$(grep -E '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env | head -1 | cut -d= -f2-)
export LLM_BENCH_API_KEY
LITELLM_KEY=$(grep -E '^LITELLM_MASTER_KEY=' /home/theo/llm/lite-llm/.env | head -1 | cut -d= -f2-)
URL=http://127.0.0.1:8001
mkdir -p "$OUT/ww" "$OUT/vllm"

log() { echo "[$(date +%T)] $*"; }

exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
log "waiting for GPU job lock"
flock 9
export WW_GPU_LOCK_FD=9
log "lock held"
rm -f /tmp/ww-llmbench.DONE
touch /tmp/ww-llmbench.RUNNING

ww_up() { curl -s -o /dev/null -w '%{http_code}' -m 5 -H "Authorization: Bearer $LLM_BENCH_API_KEY" "$URL/metrics" 2>/dev/null | grep -q 200 \
          && docker ps --format '{{.Names}}' | grep -qx white-whale; }

finish() {
  local rc=$?
  log "finish (rc=$rc)"
  [ -n "${POLLER:-}" ] && kill "$POLLER" 2>/dev/null
  if ! docker ps --format '{{.Names}}' | grep -qx white-whale; then
    log "restoring White Whale"
    docker ps --format '{{.Names}}' | grep -qx dsv41-flash-exl3 && model-cli -f llm stop < /dev/null
    model-cli -f llm switch white-whale < /dev/null
  fi
  for _ in $(seq 1 180); do ww_up && break; sleep 10; done
  if ww_up; then log "production: up"; else log "production: DOWN"; fi
  rm -f /tmp/ww-llmbench.RUNNING
  touch /tmp/ww-llmbench.DONE
}
trap finish EXIT

residency() {  # prints resident fraction per shard
  for f in "${SHARDS[@]}"; do
    /home/theo/.local/bin/fincore -b -n -o RES,SIZE,FILE "$f"
  done | awk '{printf "%s %.1f%% (%d/%d bytes)\n", $3, 100*$1/$2, $1, $2}'
}

host_facts() {  # $1 = label
  {
    echo "== $1 $(date -Is)"
    echo "hf download processes: $(pgrep -fc 'hf download' || true)"
    grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat
    echo "io pressure: $(head -1 /proc/pressure/io)"
    echo "cpu power cap (hwmon5 $(cat /sys/class/hwmon/hwmon5/name)): $(cat /sys/class/hwmon/hwmon5/power1_cap) uW"
    nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,clocks.max.mem,clocks_event_reasons.active --format=csv,noheader
    nvidia-smi -q -d CLOCK | grep -i -A2 'locked' | head -8 || true
    echo "Engram shard residency:"; residency
    free -g | head -2
  } >> "$OUT/host-facts.txt" 2>&1
}

gate() {  # wait until download done, writeback drained, IO quiet, shards resident ($1=1: require full residency)
  local want_res=$1 t0=$SECONDS
  while :; do
    local dl dirty io res ok=1
    dl=$(pgrep -fc 'hf download' || true)
    dirty=$(awk '/^nr_dirty /{print $2}' /proc/vmstat)
    io=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/io)
    res=$(residency | awk '{gsub("%","",$2); if ($2+0 < 99.9) n++} END{print n+0}')
    [ "$dl" -eq 0 ] || ok=0
    [ "$dirty" -lt 20000 ] || ok=0
    awk -v v="$io" 'BEGIN{exit !(v < 0.5)}' || ok=0
    if [ "$want_res" = 1 ] && [ "$res" -ne 0 ]; then
      log "gate: shards not fully resident, reading them once"; for f in "${SHARDS[@]}"; do cat "$f" > /dev/null; done
      ok=0
    fi
    [ $ok = 1 ] && { log "gate ok: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"; return 0; }
    log "gate wait: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"
    [ $((SECONDS - t0)) -gt 2400 ] && { log "gate timeout"; return 1; }
    sleep 30
  done
}

bench_cmd() {  # $1 = output json
  echo "$PY -I $TOOL/llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' \
--concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain \
--output $1 --no-resume --no-calibration-cache --hw-monitor-interval 2 \
--standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20"
}

gsm8k_cmd() {  # $1 = output json
  echo "$PY -I $TOOL/llm_decode_bench.py --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash' \
--test-profile gsm8k --profile-runs $GSM8K_RUNS --profile-concurrency 6 --display-mode plain --output $1 --no-resume"
}

ww_metrics() { curl -s -m 10 -H "Authorization: Bearer $LLM_BENCH_API_KEY" "$URL/metrics"; }
vllm_metrics() { curl -s -m 10 -H "Authorization: Bearer $LLM_BENCH_API_KEY" "$URL/metrics"; }

poll_ww() {
  while :; do
    ww_metrics | python3 -c '
import json,sys,time
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
keep=("generated_tokens","reasoning_tokens","prompt_tokens","prefix_reused_tokens","draft_proposed","draft_accepted","spec","requests_started","requests_completed","active","waiting","decoding","prefilling","peak_decode_batch","ttft_count","ttft_ms_sum")
print(json.dumps({"t":time.time(),**{k:d.get(k) for k in keep}}))' >> "$OUT/ww/metrics-poll.jsonl"
    sleep 2
  done
}

# ---------------- White Whale ----------------
cd "$OUT"
bench_cmd "$OUT/ww/decode.json" > "$OUT/WW_COMMAND.txt"
gsm8k_cmd "$OUT/ww/gsm8k.json" > "$OUT/WW_GSM8K_COMMAND.txt"
ww_up || { log "White Whale not up: model-cli switch"; model-cli -f llm switch white-whale < /dev/null; for _ in $(seq 1 120); do ww_up && break; sleep 10; done; }
docker inspect white-whale --format '{{.Config.Image}} {{.Image}} started {{.State.StartedAt}}' > "$OUT/ww/container.txt"
gate 1 || exit 1
host_facts "white-whale before"
ww_metrics > "$OUT/ww/metrics-before.json"
poll_ww & POLLER=$!
log "White Whale decode run"
eval "python3 $MEASURE run llmbench-ww -- $(bench_cmd "$OUT/ww/decode.json")" > "$OUT/ww/console.log" 2>&1
log "White Whale decode rc=$?"
ww_metrics > "$OUT/ww/metrics-after-decode.json"
host_facts "white-whale after decode"
log "White Whale GSM8K ($GSM8K_RUNS items)"
eval "python3 $MEASURE run llmbench-ww-gsm8k -- $(gsm8k_cmd "$OUT/ww/gsm8k.json")" > "$OUT/ww/gsm8k-console.log" 2>&1
log "White Whale GSM8K rc=$?"
kill "$POLLER" 2>/dev/null; POLLER=
ww_metrics > "$OUT/ww/metrics-after-gsm8k.json"

# ---------------- vLLM ----------------
log "stopping White Whale, starting vLLM"
model-cli -f llm stop < /dev/null
model-cli -f llm switch dsv41-flash-exl3 < /dev/null
t0=$SECONDS
until [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 $URL/health)" = 200 ]; do
  [ $((SECONDS - t0)) -gt 2700 ] && { log "vLLM health timeout"; exit 1; }
  sleep 10
done
log "vLLM healthy after $((SECONDS - t0)) s"
docker inspect dsv41-flash-exl3 --format '{{.Config.Image}} {{.Image}} started {{.State.StartedAt}}' > "$OUT/vllm/container.txt"
for i in 1 2; do
  curl -s -m 900 -H "Authorization: Bearer $LLM_BENCH_API_KEY" -H 'Content-Type: application/json' "$URL/v1/chat/completions" \
    -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Name three prime numbers."}],"max_tokens":64}' \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print("warm-up usage", d.get("usage"))'
done
gate 0 || exit 1
{ echo "== vLLM shard read $(date -Is)"; echo "before read:"; residency; } >> "$OUT/host-facts.txt"
for f in "${SHARDS[@]}"; do cat "$f" > /dev/null; done
{ echo "after read:"; residency; } >> "$OUT/host-facts.txt"
gate 0 || exit 1
host_facts "vllm before"
vllm_metrics > "$OUT/vllm/metrics-before.prom"
log "vLLM decode run"
eval "python3 $MEASURE run llmbench-vllm -- $(bench_cmd "$OUT/vllm/decode.json")" > "$OUT/vllm/console.log" 2>&1
log "vLLM decode rc=$?"
vllm_metrics > "$OUT/vllm/metrics-after-decode.prom"
host_facts "vllm after decode"
log "vLLM GSM8K ($GSM8K_RUNS items)"
eval "python3 $MEASURE run llmbench-vllm-gsm8k -- $(gsm8k_cmd "$OUT/vllm/gsm8k.json")" > "$OUT/vllm/gsm8k-console.log" 2>&1
log "vLLM GSM8K rc=$?"
vllm_metrics > "$OUT/vllm/metrics-after-gsm8k.prom"

# ---------------- restore ----------------
log "stopping vLLM, restoring White Whale"
model-cli -f llm stop < /dev/null
model-cli -f llm switch white-whale < /dev/null
for _ in $(seq 1 180); do ww_up && break; sleep 10; done
ww_up && log "White Whale healthy"
curl -s -m 300 -H "Authorization: Bearer $LITELLM_KEY" -H 'Content-Type: application/json' http://localhost:4000/v1/chat/completions \
  -d '{"model":"DeepSeek V4.1 Flash","messages":[{"role":"user","content":"Reply with the word ok."}],"max_tokens":256}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print("LiteLLM chat:", repr(d["choices"][0]["message"].get("content")), d.get("usage",{}).get("completion_tokens"))' \
  | tee "$OUT/restore-litellm-check.txt"
log "session complete"
