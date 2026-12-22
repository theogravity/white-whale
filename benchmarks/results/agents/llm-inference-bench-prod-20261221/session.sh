#!/bin/bash
# Session llm-inference-bench-prod-20261221: llm-inference-bench against PRODUCTION White Whale (container white-whale,
# production flags untouched except WW_METRICS_FORMAT=prometheus for the run, reset afterwards), the command of
# session llm-inference-bench-20261221 (only --output differs), then the tool's GSM8K mode at its defaults if it fits.
# Run: env -u SHELLOPTS nohup bash session.sh > session.log 2>&1 &
set -u
OUT=/home/theo/llm/white-whale/benchmarks/results/agents/llm-inference-bench-prod-20261221
TOOL=/home/theo/src/llm-inference-bench
PY=$TOOL/.venv/bin/python
MEASURE=/home/theo/llm/white-whale/tools/ww_measure.py
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors
        /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
LLM_BENCH_API_KEY=$(grep -E '^LITELLM_MASTER_KEY=' /home/theo/llm/models/.env | head -1 | cut -d= -f2-)
export LLM_BENCH_API_KEY
URL=http://127.0.0.1:8001
mkdir -p "$OUT/tool"
log() { echo "[$(date +%T)] $*"; }
wc_() { curl -s -m 30 -H "Authorization: Bearer $LLM_BENCH_API_KEY" "$@"; }

exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
log "waiting for GPU job lock"; flock 9; export WW_GPU_LOCK_FD=9; log "lock held"
POLLER=
finish() {
  local rc=$?
  [ -n "$POLLER" ] && kill "$POLLER" 2>/dev/null
  wc_ -X POST "$URL/admin/flags/reset" > "$OUT/tool/flag-reset.json"; echo >> "$OUT/tool/flag-reset.json"
  wc_ "$URL/admin/flags" > "$OUT/flags-end.json"
  echo "health: $(curl -s -o /dev/null -w '%{http_code}' -m 5 $URL/health)" >> "$OUT/end.txt"
  echo "xid_after=$(journalctl -k -b 0 --no-pager 2>/dev/null | grep -c 'NVRM: Xid')" >> "$OUT/end.txt"
  log "finish rc=$rc"; touch "$OUT/DONE"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP

residency() { for f in "${SHARDS[@]}"; do /home/theo/.local/bin/fincore -b -n -o RES,SIZE,FILE "$f"; done \
  | awk '{printf "%s %.1f%% (%d/%d bytes)\n", $3, 100*$1/$2, $1, $2}'; }
host_facts() {
  { echo "== $1 $(date -Is)"
    echo "hf download processes: $(pgrep -fc 'hf download' || true)"
    grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat
    echo "io pressure: $(head -1 /proc/pressure/io)"
    echo "cpu power cap (hwmon5 $(cat /sys/class/hwmon/hwmon5/name)): $(cat /sys/class/hwmon/hwmon5/power1_cap) uW"
    nvidia-smi --query-gpu=index,name,power.limit,clocks.max.sm,clocks.max.mem,clocks_event_reasons.active --format=csv,noheader
    nvidia-smi -q -d CLOCK | grep -i -A2 'locked' | head -8 || true
    echo "Engram shard residency:"; residency
    free -g | head -2; } >> "$OUT/host-facts.txt" 2>&1; }
gate() {
  local t0=$SECONDS dl dirty io res ok
  while :; do
    ok=1
    dl=$(pgrep -fc 'hf download' || true)
    dirty=$(awk '/^nr_dirty /{print $2}' /proc/vmstat)
    io=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/io)
    res=$(residency | awk '{gsub("%","",$2); if ($2+0 < 99.9) n++} END{print n+0}')
    [ "$dl" -eq 0 ] || ok=0; [ "$dirty" -lt 20000 ] || ok=0
    awk -v v="$io" 'BEGIN{exit !(v < 0.5)}' || ok=0
    if [ "$res" -ne 0 ]; then log "gate: shards not fully resident, reading them once"; for f in "${SHARDS[@]}"; do cat "$f" > /dev/null; done; ok=0; fi
    [ $ok = 1 ] && { log "gate ok: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"; return 0; }
    log "gate wait: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"
    [ $((SECONDS - t0)) -gt 2400 ] && { log "gate timeout"; return 1; }
    sleep 30
  done; }
mj() { wc_ "$URL/metrics?format=json"; }
mp() { wc_ "$URL/metrics?format=prometheus"; }
poll() { while :; do mj | python3 -I -c 'import json,sys,time
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
keep=("generated_tokens","reasoning_tokens","prompt_tokens","prefix_reused_tokens","draft_proposed","draft_accepted","spec",
      "requests_started","requests_completed","active","waiting","swapped","decoding","prefilling","ttft_count","ttft_ms_sum",
      "prefill_count","prefill_ms_sum")
o=d.get("own_output",{})
print(json.dumps({"t":time.time(),**{k:d.get(k) for k in keep},"kv_reused_decode_rows":o.get("kv_reused_decode_rows"),"kv_restores":o.get("kv_restores")}))' >> "$OUT/tool/metrics-poll.jsonl" 2>/dev/null; sleep 2; done; }

docker inspect white-whale --format '{{.Config.Image}} {{.Image}} started {{.State.StartedAt}}' > "$OUT/container.txt"
docker exec white-whale env | grep -E '^CUDA_|^WW_' | grep -v -E 'KEY' | sort > "$OUT/engine-env.txt"
echo "xid_before=$(journalctl -k -b 0 --no-pager 2>/dev/null | grep -c 'NVRM: Xid')" > "$OUT/end.txt"
wc_ "$URL/admin/flags" > "$OUT/flags-start.json"
gate || exit 1
host_facts "before the tool run"
mj > "$OUT/tool/metrics-before-flag.json"
wc_ -H 'Content-Type: application/json' -X POST "$URL/admin/flags" -d '{"set":{"WW_METRICS_FORMAT":"prometheus"}}' > "$OUT/tool/flag-set.json"
log "flag set: $(cat "$OUT/tool/flag-set.json")"
mj > "$OUT/tool/metrics-before.json"; mp > "$OUT/tool/metrics-before.prom"
CMD=("$PY" -I "$TOOL/llm_decode_bench.py" --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash'
     --concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain
     --output "$OUT/tool/decode.json" --no-resume --no-calibration-cache --hw-monitor-interval 2
     --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20)
printf '%q ' "${CMD[@]}" > "$OUT/tool/COMMAND.txt"; echo >> "$OUT/tool/COMMAND.txt"
poll & POLLER=$!
log "tool decode run"
(cd "$OUT/tool" && python3 "$MEASURE" run llmbench-prod -- "${CMD[@]}") > "$OUT/tool/console.log" 2>&1
log "tool rc=$?"
mj > "$OUT/tool/metrics-after.json"; mp > "$OUT/tool/metrics-after.prom"
host_facts "after the tool run"
# GSM8K at the tool's defaults (1319 items, C30, T 0); budget 18 min
G=("$PY" -I "$TOOL/llm_decode_bench.py" --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash'
   --test-profile gsm8k --display-mode plain --output "$OUT/tool/gsm8k.json" --no-resume)
printf '%q ' "${G[@]}" > "$OUT/tool/GSM8K_COMMAND.txt"; echo >> "$OUT/tool/GSM8K_COMMAND.txt"
log "GSM8K (defaults)"
(cd "$OUT/tool" && timeout 1080 python3 "$MEASURE" run llmbench-prod-gsm8k -- "${G[@]}") > "$OUT/tool/gsm8k-console.log" 2>&1
log "GSM8K rc=$?"
kill "$POLLER" 2>/dev/null; POLLER=
mj > "$OUT/tool/metrics-after-gsm8k.json"
host_facts "after GSM8K"
log "session complete"
