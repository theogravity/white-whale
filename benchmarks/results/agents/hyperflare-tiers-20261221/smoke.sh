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
# tier variants compared before the session (the report's "Tier choice"), all with the 192G prefix disk tier:
# S1 = --kv-cache-extend 21500000 + 6G prefix memory (no key file: boot only); S2 = --kv-cache-extend 39300000 (~48 GiB
# of host RAM) + 6G; S3 = --kv-cache-extend auto + 54G; S4 and later = the session's configuration (flag omitted, 54G)
case $label in
    S1) export HF_KV_EXTEND=21500000 HF_PREFIX_MEM=6G ;;
    S2) export HF_KV_EXTEND=39300000 HF_PREFIX_MEM=6G ;;
    S3) export HF_KV_EXTEND=auto HF_PREFIX_MEM=54G ;;
esac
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
    # e1 / e1r: one essay, re-sent unchanged; e6: the six essays; x6 (six other essays, seed 999) and p6 (the suite's
    # six-client 404k prime) push ~4.8M more cold tokens through, more than either variant's device KV, as the suite's
    # prime and coding phases do before its essays; e6r: the six essays re-sent unchanged
    UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
    for step in e1:1:4242 e1r:1:4242 e6:6:4242 x6:6:999 p6 e6r:6:4242; do
        IFS=: read -r n c seed <<< "$step"
        if [ "$n" = p6 ]; then
            $UV six_streams.py --baseline --local-size --seed 26611502719397 --input 404000 --output 128 --rounds 1 > "$O/$label-p6.jsonl" 2> "$O/$label-p6.err"
            echo "p6 rc=$?" >> "$O/$label.meta"; snap p6; continue
        fi
        env -u SHELLOPTS SERVER=external WORDS=127000 WAVES=1 CLIENTS=$c SEED=$seed bash $H/long_ctx.sh "$label-$n" > "$O/$label-$n.out" 2>&1
        echo "$n: $(tail -1 "$O/$label-$n.out")" >> "$O/$label.meta"
        snap "$n"
    done
fi
docker logs -t hyperflare > "$O/$label.server.log" 2>&1
hf_down
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
echo "xid_after=$(xid_count) end $(date -Is)" >> "$O/$label.meta"
[ $up = 1 ]
