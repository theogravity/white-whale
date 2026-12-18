#!/bin/bash
# Step 2b: nsys capture of one cold ~196k prompt per arm on a held candidate boot (WW_PROMPT_LANES=2, WW_NVTX=1,
# WW_PREFILL_TIMING=1): T (same-session pairs, threaded), P (same-session, one thread), S (serial). A 6 s window
# starting DELAY s (default 6, i.e. past position ~49k where the pairs start) into each prompt. Captures stay in
# /tmp/ww-lt-nsys (they embed the API key); derived tables come back here.
S=$(cd "$(dirname "$0")" && pwd)
WT=/home/theo/src/ww-lanes-threaded
# The worktree has no deploy/.env: take the production checkout's env file (API key, machine setup), as tools/ww does.
export WW_ENV_FILE=${WW_ENV_FILE:-$(sed -n 's/^WW_ENV_FILE=//p' /home/theo/llm/white-whale/deploy/.env | sed "s|^~|$HOME|")} WW_PROD_REPO=/home/theo/llm/white-whale
export WW_BENCH_OUT=$S/N WW_IMAGE=${WW_IMAGE:-$(cat "$S/image")}
mkdir -p "$WW_BENCH_OUT" /tmp/ww-lt-nsys
source "$WT/benchmarks/harness/lib.sh"
install_restore_trap
export WW_EXTRA_COMPOSE="-f $S/nsys-lanes.yml"
log() { echo "$(date -Is) N: $*" | tee -a "$OUT/runs.log" >> "$S/run.log"; }
server_up WW_PROMPT_LANES=2 WW_PREFILL_TIMING=1 WW_NVTX=1 || { log "boot failed"; exit 1; }
log "booted under nsys"
auth_header_file
NS=/opt/nsys/target-linux-x64/nsys
flags() { ww_curl -s -m 30 -X POST "$BASE/admin/flags$1" -H 'content-type: application/json' ${2:+-d "$2"}; echo; }
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,20261390 > "$OUT/warm.jsonl" 2>&1
seed=20261400
for arm in ${ARMS:-T P S}; do
    case $arm in
        S) flags /reset ;;
        P) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"1","WW_PROMPT_LANES_THREADED":"0"}}' ;;
        T) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"1","WW_PROMPT_LANES_THREADED":"1"}}' ;;
    esac >> "$OUT/flags.log" 2>&1
    docker logs "$SERVICE" 2>&1 | wc -l > "$OUT/logline-$arm-$seed"
    ( sleep "${DELAY:-6}"; docker exec "$SERVICE" $NS start --session=ds4 --sample=none -o "/out/lt-$arm" --force-overwrite=true >> "$OUT/nsys.log" 2>&1
      sleep "${DUR:-6}"; docker exec "$SERVICE" $NS stop --session=ds4 >> "$OUT/nsys.log" 2>&1 ) &
    cap=$!
    python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 62000,$seed > "$OUT/$arm-$seed.jsonl" 2> "$OUT/$arm-$seed.err"
    wait $cap
    log "arm $arm: $(grep -h ttft_s "$OUT/$arm-$seed.jsonl" | head -1 | cut -c1-160)"
    seed=$((seed + 10))
done
save_log N
gzip -f "$OUT/N.server.log"
scrub_key "$OUT"/*.json "$OUT"/*.log 2>/dev/null
server_down
for arm in ${ARMS:-T P S}; do
    [ -f "/tmp/ww-lt-nsys/lt-$arm.nsys-rep" ] || continue
    nsys export --type sqlite --force-overwrite true -o "/tmp/ww-lt-nsys/lt-$arm.sqlite" "/tmp/ww-lt-nsys/lt-$arm.nsys-rep" >> "$OUT/export.log" 2>&1
    python3 "$S/nsys_lanes.py" "/tmp/ww-lt-nsys/lt-$arm.sqlite" > "$OUT/lanes-$arm.txt" 2>&1
done
log "done (Xid $(xid_count))"
