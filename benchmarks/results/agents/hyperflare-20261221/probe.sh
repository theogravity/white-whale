#!/bin/bash
# Session hyperflare-20261221 probe run (P0): one boot of the model card's configuration (hf_lib.sh), then probe_api.py
# (one request per request shape the fixtures send; not timed), the boot log, VRAM and host RAM; teardown hf_down.
REPO=/home/theo/src/ww-hyperflare
S=$REPO/benchmarks/results/agents/hyperflare-20261221
O=$S/probe; mkdir -p "$O"
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
label=$1
source $REPO/benchmarks/harness/lib.sh
source $S/hf_lib.sh
install_restore_trap
harness_at_exit hf_down
load_key
auth_header_file
xb=$(xid_count)
hf_evict_engram
{ echo "start $(date -Is) xid_before=$xb engram_resident_before_boot=$(hf_resident)"; } > "$O/$label.meta"
t0=$(date +%s)
if hf_up; then up=1; else up=0; fi
echo "up=$up boot_to_serving_s=$(( $(date +%s) - t0 ))" >> "$O/$label.meta"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv -i 1,2 >> "$O/$label.meta"
free -g >> "$O/$label.meta"; docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' hyperflare >> "$O/$label.meta" 2>&1
if [ $up = 1 ]; then
    API_KEY=$API_KEY timeout 1800 python3 -I "$S/${PROBE_SCRIPT:-probe_api.py}" > "$O/$label.probe.jsonl" 2> "$O/$label.probe.err"
    echo "probe_rc=$?" >> "$O/$label.meta"
    [ -n "${PROBE_SMOKE:-}" ] && source "$S/${PROBE_SMOKE_FILE:-smoke.sh}"
    ww_curl -s -m 20 http://127.0.0.1:8001/metrics > "$O/$label.metrics.prom"
    ww_curl -s -m 20 'http://127.0.0.1:8001/metrics?format=json' > "$O/$label.metrics.json"
fi
docker logs -t hyperflare > "$O/$label.server.log" 2>&1
hf_down
files=(); for f in "$O/$label".*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
echo "xid_after=$(xid_count) end $(date -Is)" >> "$O/$label.meta"
[ $up = 1 ]
