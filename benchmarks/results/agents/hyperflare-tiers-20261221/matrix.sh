#!/bin/bash
# 2026-12-21 session hyperflare-20261221: session cmp-20261221's matrix.sh (results/agents/session-cmp-20261221/matrix.sh)
# with the fixture unchanged, for the `hyperflare` engine (labels HM1 / HM2): boot hf_lib.sh hf_up (the model card's
# 2x 96 GB configuration; the core's Engram files evicted from the page cache before the boot, residency recorded),
# teardown hf_down; /metrics saved as Prometheus text (flare_*) and JSON. The White Whale and vLLM branches are removed.
# The matrix (session decode-matrix, 2026-12-16): per context 4k / 25k / 32k / 128k / 400k (tools/edit_scaling.py
# --functions 112 / 700 / 894 / 3360 / 10080 --distinct): benchmarks/harness/decode.sh SERVER=external
# CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1: one untimed cold wave of the six prompts
# (the prime), then per client count one warm-up wave and two measured waves.
# matrix.sh <label> [hyperflare]
REPO=/home/theo/src/ww-hyperflare-tiers
S=$REPO/benchmarks/results/agents/hyperflare-tiers-20261221
O=$S/runs
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
label=$1; engine=${2:-hyperflare}
[ "$engine" = hyperflare ] || { echo "this session's matrix.sh runs the hyperflare engine only" >&2; exit 2; }
H=$REPO/benchmarks/harness
source $H/lib.sh
source $S/hf_lib.sh
install_restore_trap   # nested under session.sh: takes its own engine and helpers down; session.sh restores
harness_at_exit hf_down
bgkill() { local p; for p in "$@"; do [ -n "$p" ] || continue; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
CONTEXTS=${CONTEXTS:-"4k:112 25k:700 32k:894 128k:3360 400k:10080"}
host_state() {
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
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
load_key
auth_header_file
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
snap() {
    ww_curl -s -m 20 http://127.0.0.1:8001/metrics | grep -E '^flare_' > "$O/$label.prom-$1.txt"
    ww_curl -s -m 20 'http://127.0.0.1:8001/metrics?format=json' > "$O/$label.metrics-$1.json"
    stamp "phase_$1"
}
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    echo "uptime: $(uptime)"; free -g | head -2; df -h /home | tail -1
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
}
fatal_re=$HF_FATAL_RE
CNAME=$HF_NAME
faulted() { docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
ok() { ! faulted; }
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=$engine"
echo "image=$HF_IMAGE image_id=$(docker image inspect $HF_IMAGE --format '{{.Id}}') harness=$(git -C $REPO rev-parse --short HEAD)"
echo "core=$HF_CORE args=${HF_ARGS[*]}"
echo "contexts=$CONTEXTS"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
rc=0; crc=0
hf_evict_engram; echo "engram_resident_before_boot=$(hf_resident)" >> "$O/$label.meta"
stamp boot_start
t0=$(date +%s)
if hf_up; then up=1; else up=0; fi
echo "boot_to_serving_s=$(( $(date +%s) - t0 ))" >> "$O/$label.meta"
stamp serving
host_state serving
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ] && [ $rc = 0 ]; then
    snap boot
    ww_curl -s -m 900 -H 'Content-Type: application/json' http://127.0.0.1:8001/v1/chat/completions \
        -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' \
        > "$O/$label.warmup.json"; stamp warmup
    for cf in $CONTEXTS; do
        ctx=${cf%%:*}; nf=${cf#*:}
        ok || break
        stamp "ctx_${ctx}_start"
        timeout 3600 env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 VARY=7 MAX_TOKENS=1500 \
            DISTINCT=1 PRIME=1 FUNCTIONS=$nf bash $H/decode.sh "$label-$ctx" > "$O/$label-$ctx.summary" 2>&1; r=$?
        echo "ctx_${ctx}_rc=$r functions=$nf $(date -Is)" >> "$O/$label.meta"; [ $r = 0 ] || crc=$((crc + 1))
        for c in 1 2 3 4 5 6; do [ "$(grep -c '"shared_tok_s"' "$O/$label-$ctx-c$c.jsonl" 2>/dev/null)" = 3 ] || { crc=$((crc + 1)); echo "ctx_${ctx}_c${c}_incomplete" >> "$O/$label.meta"; }; done
        snap "ctx-$ctx"; host_state "ctx-$ctx"
    done
    snap final
    host_state final
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $CNAME > "$O/$label.server.log" 2>&1
hf_down
bgkill $smi
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
log="$O/$label.server.log"
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") warn_lines=$(grep -ciE 'warn' "$log") error_lines=$(grep -ciE 'error' "$log") client_failures=$crc" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
exit $rc
