#!/bin/bash
# Session hyperflare-tiers-20261221 smoke (S*, not timed for the report): one boot of the WW-matched tiers (hf_lib.sh),
# the boot log's cache lines, VRAM and host RAM; then one cold ~401k essay (long_ctx.sh CLIENTS=1 WORDS=127000 WAVES=1,
# the suite's seed 4242) re-sent unchanged, and the suite's six-essay fixture twice (CLIENTS=6 WAVES=1): the prime
# seconds of each pass and the /metrics cache-tier counters after each; teardown hf_down. Run through session.sh (GPU job
# lock, production stopped and restored with the rotation tool).
REPO=/home/theo/src/ww-hyperflare-tiers
S=$REPO/benchmarks/results/agents/hyperflare-tiers-20261221
O=$S/smoke; mkdir -p "$O"
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
label=$1
H=$REPO/benchmarks/harness
source $H/lib.sh
source $S/hf_lib.sh
install_restore_trap
harness_at_exit hf_down
load_key
auth_header_file
xb=$(xid_count)
hf_evict_engram
{ echo "start $(date -Is) xid_before=$xb engram_resident_before_boot=$(hf_resident)"; echo "args=${HF_ARGS[*]}"; } > "$O/$label.meta"
t0=$(date +%s)
if hf_up; then up=1; else up=0; fi
echo "up=$up boot_to_serving_s=$(( $(date +%s) - t0 ))" >> "$O/$label.meta"
docker logs hyperflare 2>&1 | grep -E 'cache|KV|transfers|memory' >> "$O/$label.meta"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv -i 1,2 >> "$O/$label.meta"
free -g >> "$O/$label.meta"; docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' hyperflare >> "$O/$label.meta" 2>&1
snap() {
    ww_curl -s -m 20 http://127.0.0.1:8001/metrics | grep -E '^flare_' > "$O/$label.prom-$1.txt"
    { echo "--- $1 $(date -Is) prefix_disk=$(hf_prefix_du)"; free -g | head -2
      grep -E '^flare_(host_cache_(restores_total|hits_total|reused_tokens_total|stored_total|memory_bytes|memory_records|per_rank_records_total)|cache_(hits|reused_tokens)_total|free_(device_)?kv_pages|(total|device)_kv_pages|cached_checkpoints)' "$O/$label.prom-$1.txt"; } >> "$O/$label.meta"
}
if [ $up = 1 ]; then
    snap boot
    for step in e1:1 e1r:1 e6:6 e6r:6; do
        n=${step%%:*}; c=${step#*:}
        env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=1 CLIENTS=$c bash $H/long_ctx.sh "$label-$n" > "$O/$label-$n.out" 2>&1
        echo "$n: $(tail -1 "$O/$label-$n.out")" >> "$O/$label.meta"
        snap "$n"
    done
fi
docker logs -t hyperflare > "$O/$label.server.log" 2>&1
hf_down
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
echo "xid_after=$(xid_count) end $(date -Is)" >> "$O/$label.meta"
[ $up = 1 ]
