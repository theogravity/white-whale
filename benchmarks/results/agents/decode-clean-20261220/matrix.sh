#!/bin/bash
# Session decode-clean (2026-12-20; from decode-400k-bisect-20261220/matrix.sh: sampler adds nr_dirty, /mnt/models reads, /home writes; copied from decode-check-20261220/matrix.sh, plus a 15 s host sampler): one run = one FRESH White Whale boot, then the decode matrix (session decode-matrix
# 2026-12-16's matrix.sh, native part) at ~25k and ~400k. Differences from that script: settings = the harness
# production.env (origin/main, all prompt-path flags and F5 on) + the matrix's pins, instead of a production container
# read-out; a 250 ms free-VRAM sampler; /admin/flags recorded; per-client-count windows (jsonl birth / mtime).
# matrix.sh <label>   (WW_IMAGE set by session.sh; ARM_ENV="ENV=VAL ..." added after the pins)
REPO=/tmp/ww-bis2
S=$REPO/benchmarks/results/agents/decode-clean-20261220
O=$S/runs
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
export WW_IMAGE=${WW_IMAGE:?set WW_IMAGE}
label=$1
H=$REPO/benchmarks/harness
export WW_EXTRA_COMPOSE="-f $S/core-compose.yml"
source $H/lib.sh
install_restore_trap   # nested under session.sh: takes its own engine and helpers down; session.sh restores
PINS=(WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536 WW_MOE_STATS=0 WW_STEP_TIMING=1)
bgkill() { local p; for p in "$@"; do [ -n "$p" ] || continue; pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done; }
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
CONTEXTS=${CONTEXTS:-"25k:700 400k:10080"}
host_state() {
    {
        echo "# host state during $label ($(date -Is)), $1"
        uptime; free -g
        echo "--- /proc/pressure/io"; cat /proc/pressure/io
        echo "--- /proc/pressure/memory"; cat /proc/pressure/memory
        echo "--- page-cache residency of the two Engram shards (fincore -b)"
        fincore -b "${SHARDS[@]}"
    } > "$O/host-state-$label-$1.txt" 2>&1
    echo "engram_resident_$1=$(fincore -b -n -o RES,SIZE "${SHARDS[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f%%", 100*r/s}')" >> "$O/$label.meta"
}
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label"
load_key
auth_header_file
stamp() { echo "$1 $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')" >> "$O/$label.meta"; }
snap() { ww_curl -s -m 20 http://127.0.0.1:8001/metrics > "$O/$label.metrics-$1.json"; stamp "phase_$1"; }
ambient() {
    nvidia-smi --query-gpu=timestamp,index,name,power.limit,power.draw,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,memory.used,utilization.gpu,clocks_event_reasons.active --format=csv -i 1,2
    echo "uptime: $(uptime)"; free -g | head -2; df -h /home | tail -1
    docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
}
fatal_re=$FATAL_RE
CNAME=$SERVICE
faulted() { [ -e "$O/HANG-$label" ] || docker logs $CNAME 2>&1 | grep -qE "$fatal_re" || [ "$(xid_count)" != "$xb" ] || ! docker ps -q -f name="^$CNAME\$" | grep -q .; }
ok() { ! faulted; }
xb=$(xid_count)
{
echo "start $(date -Is) label=$label engine=native"
echo "image=$WW_IMAGE image_id=$(docker image inspect $WW_IMAGE --format '{{.Id}}') revision=$(docker image inspect $WW_IMAGE --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') settings=production.env(sha256 $(sha256sum $H/production.env | cut -c1-16)) ${PINS[*]} arm=[${ARM_ENV:-}] harness=$(git -C $REPO rev-parse --short HEAD)"
echo "contexts=$CONTEXTS"
echo "xid_before=$xb"
} > "$O/$label.meta"
ambient > "$O/$label.ambient" 2>&1
harness_bg nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader -i 1,2 -l 5 > "$O/$label.smi.csv" 2>&1; smi=$HARNESS_BG_PID
harness_bg nvidia-smi --query-gpu=timestamp,index,memory.free,memory.used --format=csv,noheader,nounits -lms 250 -i 1,2 -f "$O/$label.vram250.csv"; vr=$HARNESS_BG_PID
harness_bg bash -c 'while :; do echo "t=$(date +%s) io=$(sed -n 2p /proc/pressure/io | cut -d" " -f2) mem=$(sed -n 1p /proc/pressure/memory | cut -d" " -f2) engram_res_pages=$(fincore -b -n -o RES "$0" "$1" 2>/dev/null | awk "{r+=\$1} END {print r}") memfree_kb=$(awk "/^MemFree/{print \$2}" /proc/meminfo) dirty_kb=$(awk "/^Dirty/{print \$2}" /proc/meminfo) pgmajfault=$(awk "/^pgmajfault/{print \$2}" /proc/vmstat) nr_dirty=$(awk "/^nr_dirty /{print \$2}" /proc/vmstat) models_rd_sect=$(awk "{print \$3}" /sys/block/nvme1n1/stat) home_wr_sect=$(awk "{print \$7}" /sys/block/nvme3n1/stat)"; sleep 15; done' "${SHARDS[@]}" > "$O/$label.host15.txt"; hs=$HARNESS_BG_PID
rc=0; crc=0; wd=
stamp boot_start
read -ra ARM <<< "${ARM_ENV:-}"   # extra ENV=VAL of an attribution arm (session.sh ARM_<run>)
if server_up "${PINS[@]}" "${ARM[@]}"; then up=1; else up=0; fi
if [ $up = 1 ]; then
    docker exec $SERVICE env | grep -E '^CUDA_|^WW_|^RAYON' | grep -vi key | sort > "$O/$label.env"
    ww_curl -s -m 20 http://127.0.0.1:8001/admin/flags > "$O/$label.flags.json"
    harness_bg env -u SHELLOPTS bash $H/hang/hang_watchdog.sh "$O" "$label"; wd=$HARNESS_BG_PID
fi
stamp serving
host_state serving
if [ $up = 1 ]; then
    t=$(date +%s.%N); cat "${SHARDS[@]}" > /dev/null
    echo "engram_read_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$O/$label.meta"
    host_state warm
fi
echo "vram_after_boot $(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')" >> "$O/$label.meta"
if [ $up = 1 ]; then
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
        for c in 1 2 3 4 5 6; do
            f="$O/$label-$ctx-c$c.jsonl"
            [ "$(grep -c '"shared_tok_s"' "$f" 2>/dev/null)" = 3 ] || { crc=$((crc + 1)); echo "ctx_${ctx}_c${c}_incomplete" >> "$O/$label.meta"; }
            echo "window $label-$ctx-c$c $(stat -c '%W %Y' "$f" 2>/dev/null)" >> "$O/$label.meta"
        done
        f="$O/$label-$ctx-prime.jsonl"; echo "window $label-$ctx-prime $(stat -c '%W %Y' "$f" 2>/dev/null)" >> "$O/$label.meta"
        snap "ctx-$ctx"; host_state "ctx-$ctx"
    done
    snap final
    host_state final
else rc=1; echo "boot failed" >> "$O/$label.meta"; fi
bgkill "$wd"
faulted && touch "$O/FAULT-$label"
sleep 3
docker logs -t $CNAME > "$O/$label.server.log" 2>&1
ls -la "$O/prefix-scratch" > "$O/$label.prefixls" 2>&1; du -sh "$O/prefix-scratch" >> "$O/$label.meta" 2>&1
server_down
bgkill $smi $vr $hs
files=(); for f in "$O/$label".* "$O/$label"-*; do [ -f "$f" ] && files+=("$f"); done; scrub_key "${files[@]}"
log="$O/$label.server.log"
n=0; mkdir -p "$O/cores"; for f in "$O"/prefix-scratch/core.*; do [ -e "$f" ] || continue; cp -a "$f" "$O/cores/$label.$(basename $f)"; n=$((n+1)); done; echo "cores_copied=$n" >> "$O/$label.meta"
docker run --rm -v "$O/prefix-scratch:/p" alpine:3 sh -c 'rm -rf /p/*' 2>/dev/null || rm -rf "$O"/prefix-scratch/*
xa=$(xid_count)
journalctl -k -b --no-pager 2>/dev/null | grep -i xid | tail -n $((xa-xb)) > "$O/$label.xid"
echo "fatal_lines=$(grep -cE "$fatal_re" "$log") out_of_memory_lines=$(grep -ci 'out of memory' "$log") moe_oom_retry_lines=$(grep -c 'MoE allocation OOM' "$log") exhausted=$(grep -c 'recovery=exhausted' "$log") request_error_lines=$(grep -c 'request error id=' "$log") preempt_lines=$(grep -ci 'preempt' "$log") client_failures=$crc hang=$([ -e $O/HANG-$label ] && echo 1 || echo 0)" >> "$O/$label.meta"
{ echo "xid_after=$xa"; echo "rc=$rc end $(date -Is) home_free=$(df --output=avail -BG /home | tail -1 | tr -d ' ')"; } >> "$O/$label.meta"
[ "$xa" != "$xb" ] && touch "$O/FAULT-$label"
gzip -f "$log"
echo $rc > "$O/DONE-$label"
exit $rc
