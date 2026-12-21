#!/bin/bash
# Session bench-compat-20261221 (plan: benchmarks/harness/plans/bench-compat-20261221.md): boot white-whale:9aa9b52
# through the harness, identity gate, live API checks, then llm-inference-bench with the previous session's command.
# Run: env -u SHELLOPTS nohup bash session.sh > session.log 2>&1 &   (exit 75 = GPU lock held elsewhere: retry later)
set -u
RES=/home/theo/src/ww-bench-compat/benchmarks/results/agents/bench-compat-20261221
ROOT=/home/theo/src/ww-bench-compat
HERE=$ROOT/benchmarks/harness
TOOL=/home/theo/src/llm-inference-bench
export WW_BENCH_OUT=$RES/harness WW_SESSION_DIR=$RES/harness WW_IMAGE=white-whale:9aa9b52 STOP_PRODUCTION=1
mkdir -p "$WW_BENCH_OUT" "$RES/tool"
# shellcheck source=/dev/null
source "$HERE/lib.sh"
gpu_lock_take || exit 75   # lib.sh: the GPU job lock for the whole session
require_ww_image "$WW_IMAGE" || exit 2
docker ps -q -f "name=^$SERVICE\$" | grep -q . && { echo "a harness engine ($SERVICE) is already running" >&2; exit 2; }
load_key || exit 1
export LLM_BENCH_API_KEY=$API_KEY   # the tool reads its key from this variable, never from an argument
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors
        /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
note() { echo "$(date -Is) $*" | tee -a "$RES/runner.log"; }
POLLER=""
{ echo "start=$(date -Is)"; echo "image=$WW_IMAGE"; echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
  echo "xid_before=$(xid_count)"; } > "$RES/session.meta"
on_exit() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    [ -n "$POLLER" ] && kill "$POLLER" 2>/dev/null
    if docker ps -q -f "name=^$SERVICE\$" | grep -q .; then
        ww_curl -s -m 30 -X POST "$BASE/admin/flags/reset" -o /dev/null || true
        docker logs -t "$SERVICE" > "$RES/server.log" 2>&1
        server_down
    fi
    { echo "xid_after=$(xid_count)"; echo "end=$(date -Is)"; echo "rc=$rc"; } >> "$RES/session.meta"
    restore_at_exit || note "RESTORE FAILED"   # lib.sh: the end-of-run rule, decision in restore.log
    rm -rf "$WW_BENCH_OUT/prefix-scratch"
    auth_cleanup
    production_postcheck
    echo "$rc" > "$RES/DONE"; exit "$rc"
}
trap on_exit EXIT; HARNESS_RESTORE_ARMED=1   # lib.sh server_up: this handler applies the restore rule
auth_header_file || exit 1
trap 'exit 130' INT TERM HUP

metrics_json() { ww_curl -s -m 20 "$BASE/metrics?format=json"; }
metrics_prom() { ww_curl -s -m 20 "$BASE/metrics?format=prometheus"; }
poller() {
    while true; do
        metrics_json | python3 -I -c 'import json,sys,time
try: d=json.load(sys.stdin)
except Exception: sys.exit(0)
keep=("generated_tokens","reasoning_tokens","prompt_tokens","prefix_reused_tokens","draft_proposed","draft_accepted","spec",
      "requests_started","requests_completed","active","waiting","swapped","decoding","prefilling","ttft_count","ttft_ms_sum",
      "prefill_count","prefill_ms_sum")
print(json.dumps({"t":time.time(),**{k:d.get(k) for k in keep}}))' >> "$RES/tool/metrics-poll.jsonl" 2>/dev/null
        sleep 2
    done
}
residency() {
    for f in "${SHARDS[@]}"; do /home/theo/.local/bin/fincore -b -n -o RES,SIZE,FILE "$f"; done \
        | awk '{printf "%s %.1f%% (%d/%d bytes)\n", $3, 100*$1/$2, $1, $2}'
}
host_facts() {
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
    } >> "$RES/host-facts.txt" 2>&1
}
gate() {
    local t0=$SECONDS dl dirty io res ok
    while :; do
        ok=1
        dl=$(pgrep -fc 'hf download' || true)
        dirty=$(awk '/^nr_dirty /{print $2}' /proc/vmstat)
        io=$(sed -n 's/^some avg10=\([0-9.]*\).*/\1/p' /proc/pressure/io)
        res=$(residency | awk '{gsub("%","",$2); if ($2+0 < 99.9) n++} END{print n+0}')
        [ "$dl" -eq 0 ] || ok=0
        [ "$dirty" -lt 20000 ] || ok=0
        awk -v v="$io" 'BEGIN{exit !(v < 0.5)}' || ok=0
        if [ "$res" -ne 0 ]; then note "gate: shards not fully resident, reading them once"; for f in "${SHARDS[@]}"; do cat "$f" > /dev/null; done; ok=0; fi
        [ $ok = 1 ] && { note "gate ok: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"; return 0; }
        note "gate wait: dl=$dl dirty=$dirty io_avg10=$io nonresident=$res"
        [ $((SECONDS - t0)) -gt 2400 ] && { note "gate timeout"; return 1; }
        sleep 30
    done
}
xid_check() {
    local now; now=$(xid_count)
    [ "$now" = "$(sed -n 's/^xid_before=//p' "$RES/session.meta")" ] || { note "STOP: Xid changed ($now)"; exit 3; }
}

# ---- boot ----
note "boot $WW_IMAGE"
t0=$SECONDS
server_up || { note "boot failed"; exit 2; }
note "serving after $((SECONDS - t0)) s"
docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | grep -v -E 'KEY' | sort > "$RES/engine-env.txt"
xid_check

# ---- identity: greedy planning C1 ----
note "identity: greedy planning C1"
python3 -I "$ROOT/tools/app_build.py" --base "$BASE" --log-cmd "docker logs -t --since {since} $SERVICE" \
    --tasks planning --transcripts "$RES/transcripts-greedy" > "$RES/greedy.jsonl" 2> "$RES/greedy.err" || note "greedy rc=$?"
sha=$(tail -1 "$RES/greedy.jsonl" | python3 -I -c 'import json,sys; print(json.load(sys.stdin).get("sha256",""))' 2>/dev/null)
echo "greedy_sha=$sha" >> "$RES/session.meta"
if [[ $sha == 61da3309f2d4* ]]; then note "greedy sha ${sha:0:12} ok"; else note "GREEDY HASH ${sha:0:12} != 61da3309f2d4"; exit 4; fi
xid_check

# ---- live API checks ----
note "api_conformance.py (live)"
uv run --no-project --with openai --with anthropic python "$ROOT/tools/api_conformance.py" --base "$BASE" \
    > "$RES/api-conformance.log" 2>&1; note "api_conformance rc=$?"
note "live_checks.py"
BASE=$BASE python3 -I "$RES/live_checks.py" "$RES/live-checks.jsonl" > "$RES/live-checks.log" 2>&1; lrc=$?
note "live_checks rc=$lrc ($(tail -1 "$RES/live-checks.log"))"
xid_check

# ---- llm-inference-bench, the previous session's command ----
ww_curl -s -m 30 -H 'Content-Type: application/json' -X POST "$BASE/admin/flags" \
    -d '{"set":{"WW_METRICS_FORMAT":"prometheus"}}' > "$RES/tool/flag-set.json"
note "flag set: $(cat "$RES/tool/flag-set.json" | head -c 200)"
gate || exit 1
host_facts "before the tool run"
metrics_json > "$RES/tool/metrics-before.json"; metrics_prom > "$RES/tool/metrics-before.prom"
CMD=("$TOOL/.venv/bin/python" -I "$TOOL/llm_decode_bench.py" --host http://127.0.0.1 --port 8001 --model 'DeepSeek V4.1 Flash'
     --concurrency 1,2,4,6 --contexts 0,65536,131072 --duration 30 --max-tokens 2048 --display-mode plain
     --output "$RES/tool/decode.json" --no-resume --no-calibration-cache --hw-monitor-interval 2
     --standalone-prefill --prefill-contexts 32768,131072 --prefill-duration 20)
printf '%q ' "${CMD[@]}" > "$RES/tool/COMMAND.txt"; echo >> "$RES/tool/COMMAND.txt"
harness_bg poller; POLLER=$HARNESS_BG_PID
note "tool run"
(cd "$RES/tool" && python3 "$ROOT/tools/ww_measure.py" run bench-compat-tool -- "${CMD[@]}") > "$RES/tool/console.log" 2>&1
note "tool rc=$?"
kill "$POLLER" 2>/dev/null; POLLER=""
metrics_json > "$RES/tool/metrics-after.json"; metrics_prom > "$RES/tool/metrics-after.prom"
host_facts "after the tool run"
ww_curl -s -m 30 -X POST "$BASE/admin/flags/reset" > "$RES/tool/flag-reset.json"
xid_check
docker logs -t "$SERVICE" > "$RES/server.log" 2>&1
note "fatal lines: $(python3 -I "$HERE/prefix_grid.py" scan "$RES/server.log")"
scrub_key "$RES"/*.log "$RES"/tool/*.log "$RES"/tool/*.json
note "session complete"
