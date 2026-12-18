#!/bin/bash
# Step 2 (plan): pair / serial on one held boot. Candidate image, production settings + harness pins +
# WW_PROMPT_LANES=2 WW_PREFILL_TIMING=1 WW_STEP_TIMING=1 [+ $EXTRA]. Runtime arms through /admin/flags; every arm sends
# two cold prompts (cold_prefill.py --timing-only, ~60k and ~196k tokens) with a seed pair of its own.
#   $1 = label (default P); WW_IMAGE from the session env (image file X).
S=$(cd "$(dirname "$0")" && pwd)
WT=/home/theo/src/ww-lanes-threaded
# The worktree has no deploy/.env: take the production checkout's env file (API key, machine setup), as tools/ww does.
export WW_ENV_FILE=${WW_ENV_FILE:-$(sed -n 's/^WW_ENV_FILE=//p' /home/theo/llm/white-whale/deploy/.env | sed "s|^~|$HOME|")} WW_PROD_REPO=/home/theo/llm/white-whale
label=${1:-P}; shift
# Remaining args: ARMS=<space list> and boot ENV=VAL extras.
BOOT=()
for a in "$@"; do case $a in ARMS=*) ARMS=${a#ARMS=}; ARMS=${ARMS//,/ } ;; *) BOOT+=("$a") ;; esac; done
export WW_BENCH_OUT=$S/$label WW_IMAGE=${WW_IMAGE:-$(cat "$S/image")}
mkdir -p "$WW_BENCH_OUT"
source "$WT/benchmarks/harness/lib.sh"
install_restore_trap
log() { echo "$(date -Is) $label: $*" | tee -a "$OUT/runs.log" >> "$S/run.log"; }
x0=$(xid_count)
# shellcheck disable=SC2086
server_up WW_PROMPT_LANES=2 WW_PREFILL_TIMING=1 WW_STEP_TIMING=1 "${BOOT[@]}" || { log "boot failed"; exit 1; }
log "booted $WW_IMAGE (Xid $x0 -> $(xid_count))"
auth_header_file
harness_bg vram_sampler "$OUT/vram.txt"
flags() { ww_curl -s -m 30 -X POST "$BASE/admin/flags$1" -H 'content-type: application/json' ${2:+-d "$2"}; echo; }
metrics() { ww_curl -s -m 30 "$BASE/metrics" > "$OUT/metrics-$1.json"; }
python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 5000,20261290 > "$OUT/warm.jsonl" 2>&1
metrics boot
seed=20261300
for arm in ${ARMS:-S P T S T S2 U2 S2 U2}; do
    case $arm in
        S) flags /reset ;;
        P) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"1","WW_PROMPT_LANES_THREADED":"0"}}' ;;
        T) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"1","WW_PROMPT_LANES_THREADED":"1"}}' ;;
        U|U2) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"0","WW_PROMPT_LANES_THREADED":"1"}}' ;;
        S2) flags /reset ;;
        L) flags "" '{"set":{"WW_ROUTER_DRAIN_LAZY":"1"}}' ;;
        PL) flags "" '{"set":{"WW_PROMPT_LANES_SAME_SESSION":"1","WW_PROMPT_LANES_THREADED":"0","WW_ROUTER_DRAIN_LAZY":"1"}}' ;;
    esac >> "$OUT/flags.log" 2>&1
    ww_curl -s -m 30 "$BASE/admin/flags" > "$OUT/flags-$arm-$seed.json"
    echo "$(date -Is) arm $arm seed $seed" >> "$OUT/arms.log"
    docker logs "$SERVICE" 2>&1 | wc -l > "$OUT/logline-$arm-$seed"
    measure_begin "pairs-$arm"
    case $arm in
        *2) python3 "$S/six_cold.py" --base "$BASE" --clients 2 --words 62000 --seed "$seed" --max-tokens 16 > "$OUT/$arm-$seed.jsonl" 2> "$OUT/$arm-$seed.err" ;;
        *) python3 "$REPO/tools/cold_prefill.py" --base "$BASE" --timing-only 19000,$seed 62000,$((seed + 1)) > "$OUT/$arm-$seed.jsonl" 2> "$OUT/$arm-$seed.err" ;;
    esac
    measure_end
    metrics "$arm-$seed"
    log "arm $arm seed $seed: $(python3 -c "
import json,sys
for l in open('$OUT/$arm-$seed.jsonl'):
    if l.startswith('{'):
        d=json.loads(l); print(f\"{d.get('prompt_tokens')} tok {d.get('ttft_s')} s;\", end=' ')
")"
    seed=$((seed + 10))
    x=$(xid_count); [ "$x" = "$x0" ] || { log "Xid changed $x0 -> $x: stop"; break; }
done
save_log "$label"
gzip -f "$OUT/$label.server.log"
scrub_key "$OUT"/*.json "$OUT"/*.log 2>/dev/null
server_down
log "done (Xid $(xid_count))"
