#!/bin/bash
# Session smaller-hosts-20261221 driver (plan: benchmarks/harness/plans/smaller-hosts-20261221.md).
# usage: session.sh [CFG...]   CFG = 192 | 128 (default "192 128"), or a trial name <192|128><letter> (e.g. 128r) that
#   adds $S/extra-<CFG>.env as a fourth --env-file after deploy/ram-<n>gb.env
# Holds the GPU job lock (fd 9) for its life; waits for an idle production; records production's env (no key); stops
# production with tools/ww down; per configuration: host check, host settings, Xid, page-cache drop of the pack, capped
# boot (compose.yml + TP2 profile + deploy/ram-<cfg>gb.env + memcap override), sampler, Engram warm-up through the
# container, workload, teardown, fault check. EXIT trap: capped engine down, production restored with tools/ww up
# (no cap), docker inspect memory limits recorded.
R=/home/theo/llm/white-whale
S=$R/benchmarks/results/agents/smaller-hosts-20261221
cd "$R" || exit 2
CFGS=${*:-"192 128"}
PACK=/mnt/models/dsv41-flash-1214-exl3
SHARDS=($PACK/model-00047-of-00048.safetensors $PACK/model-00048-of-00048.safetensors)
IMG=white-whale:latest
FATAL_RE='error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable|engine down:|step hang:|out of memory|panicked'
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 600 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$S NO_RESTORE=1 WW_IMAGE=$IMG
log() { echo "$(date -Is) $*" | tee -a "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
clean_env() { local u=(-u SHELLOPTS) n; for n in $(compgen -e); do case $n in WW_*|DS4_*) u+=(-u "$n");; esac; done; env "${u[@]}" "$@"; }
settings() { env -u SHELLOPTS bash "$S/host_settings.sh" | grep -v '^#'; }
resident() { fincore -b -n -o RES,SIZE "${SHARDS[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f%%", 100*r/s}'; }
dirty() { awk '$1=="nr_dirty"{print $2}' /proc/vmstat; }
io10() { awk '/^some/{split($2,a,"="); print a[2]}' /proc/pressure/io; }
scrub() { python3 -I - "$@" <<'PY'
import sys; sys.path.insert(0, "/home/theo/llm/white-whale/tools"); import ww_env
k = ww_env.api_key()
for p in sys.argv[1:]:
    try:
        t = open(p, errors="surrogateescape").read()
    except (OSError, UnicodeDecodeError):
        continue
    if k and k in t:
        open(p, "w", errors="surrogateescape").write(t.replace(k, "$API_KEY"))
PY
}
mcompose() { local cfg=$1 extra=(); shift
    [ -e "$S/extra-$cfg.env" ] && extra=(--env-file "$S/extra-$cfg.env")
    docker compose -p ww-smallhost-$cfg --env-file deploy/.env --env-file "$HOME/llm/models/.env" --env-file deploy/ram-${cfg:0:3}gb.env "${extra[@]}" \
        -f compose.yml -f deploy/profiles/tp2-prefill.yml -f "$S/$cfg/memcap.yml" "$@"; }
memsnap() { # memsnap CFG TAG
    local C=$S/$1 cg; cg=$(cat "$C/cgroup" 2>/dev/null)
    { echo "# $2 $(date -Is)"; for f in memory.current memory.peak memory.max memory.swap.max; do echo "$f $(cat $cg/$f 2>/dev/null)"; done
      echo "--- memory.stat"; grep -E '^(anon|file|kernel|kernel_stack|pagetables|shmem|file_mapped|file_dirty|file_writeback|unevictable|active_anon|inactive_anon|active_file|inactive_file|slab|workingset_refault_file|pgmajfault) ' $cg/memory.stat
      echo "--- memory.events"; cat $cg/memory.events; echo "--- io.pressure"; cat $cg/io.pressure; echo "--- memory.pressure"; cat $cg/memory.pressure
      echo "engram_resident=$(resident)"; echo "--- host"; free -g | head -2; cat /proc/pressure/io; } > "$C/mem-$2.txt" 2>&1
    log "[$1] mem $2: current=$(awk '{printf "%.1f", $1/2^30}' $cg/memory.current 2>/dev/null)G peak=$(awk '{printf "%.1f", $1/2^30}' $cg/memory.peak 2>/dev/null)G $(awk '$1~/^(anon|file|shmem|unevictable)$/{printf "%s=%.1fG ", $1, $2/2^30}' $cg/memory.stat 2>/dev/null) oom_kill=$(awk '$1=="oom_kill"{print $2}' $cg/memory.events 2>/dev/null) engram=$(resident)"
}
metrics() { python3 -I -c "
import sys,json,urllib.request; sys.path.insert(0,'$R/tools'); import ww_env
r=urllib.request.Request('http://127.0.0.1:8001/metrics',headers=ww_env.auth_headers(ww_env.api_key()))
print(json.dumps(json.load(urllib.request.urlopen(r,timeout=20))))" > "$1" 2>&1; }
alive() { docker ps -q -f name='^white-whale-bench$' | grep -q .; }
faulted() { local C=$S/$1; ! alive || docker logs white-whale-bench 2>&1 | grep -qE "$FATAL_RE" || [ "$(xid)" != "$X0" ] \
    || [ "$(awk '$1=="oom_kill"{print $2}' "$(cat $C/cgroup)/memory.events" 2>/dev/null || echo 0)" != 0 ]; }
step() { # step CFG NAME CMD...: run, record rc and seconds, stop on fault
    local cfg=$1 name=$2 t rc; shift 2; t=$(date +%s.%N)
    "$@"; rc=$?
    echo "step $name rc=$rc s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$S/$cfg/steps.txt"; log "[$cfg] step $name rc=$rc"
    [ $rc = 0 ] || FAILS=$((FAILS + 1))
    if faulted "$cfg"; then log "[$cfg] FAULT after $name"; FAULT=1; return 1; fi
}
final() {
    log "final: capped engine down, production restore"
    for c in $CFGS; do [ -e "$S/$c/memcap.yml" ] && mcompose "$c" down --timeout 240 >> "$S/run.log" 2>&1; done
    docker ps -aq -f name='^white-whale-bench$' | grep -q . && { docker stop -t 240 white-whale-bench; docker rm white-whale-bench; } >> "$S/run.log" 2>&1
    if ! prod_up; then clean_env python3 -I tools/ww up >> "$S/restore.out" 2>&1; log "ww up rc=$?"; fi
    local h=000; for _ in $(seq 1 120); do h=$(health); [ "$h" = 200 ] && break; sleep 5; done
    log "production health $h; $(docker inspect white-whale --format 'image={{.Config.Image}} memory={{.HostConfig.Memory}} memswap={{.HostConfig.MemorySwap}} started={{.State.StartedAt}}' 2>&1)"
    settings > "$S/host-settings-end.txt"
    log "end: Xid $(xid) (X0 $X0); host settings $(cmp -s "$S/host-settings-start.txt" "$S/host-settings-end.txt" && echo unchanged || echo CHANGED)"
    touch "$S/SESSION-DONE"
}
run_cfg() {
    local cfg=$1 C=$S/$1 mem t0 cid cg smp h
    case ${cfg:0:3} in 192) mem=${CAP192:-163g};; 128) mem=${CAP128:-104g};; *) log "unknown cfg $cfg"; return 2;; esac
    rm -rf "$C"; mkdir -p "$C/prefix-scratch"; FAILS=0; FAULT=0
    printf 'services:\n  white-whale:\n    container_name: white-whale-bench\n    restart: "no"\n    mem_limit: %s\n    memswap_limit: %s\n' "$mem" "$mem" > "$C/memcap.yml"
    # host check (benchmark rule): nr_dirty < 100k pages and io some avg10 < 1, up to 20 min
    for _ in $(seq 1 40); do [ "$(dirty)" -lt 100000 ] && awk "BEGIN{exit !($(io10) < 1)}" && break; log "[$cfg] host busy: nr_dirty=$(dirty) io=$(io10)"; sleep 30; done
    settings > "$C/host-settings.txt"; cmp -s "$S/host-settings-start.txt" "$C/host-settings.txt" || { log "[$cfg] host settings changed: stop"; return 3; }
    [ "$(xid)" = "$X0" ] || { log "[$cfg] Xid changed: stop"; return 3; }
    { echo "# host check $(date -Is)"; grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat; cat /proc/pressure/io; free -g | head -2; env -u SHELLOPTS bash tools/ww_build.sh --status 2>&1 | grep '^builds'; } > "$C/host-check.txt"
    python3 -I "$S/evict.py" "$PACK" > "$C/evict.txt" 2>&1
    log "[$cfg] host nr_dirty=$(dirty) io_some10=$(io10); pack page cache dropped: engram resident $(resident)"
    WW_HOST_PREFIX_DIR=$C/prefix-scratch mcompose "$cfg" config > "$C/compose-config.yml" 2>&1; scrub "$C/compose-config.yml"
    t0=$(date +%s.%N)
    WW_HOST_PREFIX_DIR=$C/prefix-scratch mcompose "$cfg" up -d > "$C/up.out" 2>&1 || { log "[$cfg] compose up failed"; cat "$C/up.out" >> "$S/run.log"; return 1; }
    cid=$(docker inspect white-whale-bench --format '{{.Id}}'); cg=/sys/fs/cgroup/system.slice/docker-$cid.scope; echo "$cg" > "$C/cgroup"
    docker inspect white-whale-bench --format 'image={{.Config.Image}} id={{.Image}} memory={{.HostConfig.Memory}} memswap={{.HostConfig.MemorySwap}}' > "$C/inspect.txt"
    log "[$cfg] up: $(cat "$C/inspect.txt"); memory.max=$(cat $cg/memory.max) swap.max=$(cat $cg/memory.swap.max)"
    env -u SHELLOPTS bash "$S/sampler.sh" "$cg" "$C/samples.csv" & smp=$!
    h=000; for _ in $(seq 1 240); do h=$(health); [ "$h" = 200 ] && break; alive || break; sleep 5; done
    echo "boot_s=$(echo "$(date +%s.%N) - $t0" | bc) health=$h" > "$C/boot.txt"; log "[$cfg] $(cat "$C/boot.txt")"
    memsnap "$cfg" boot
    if [ "$h" != 200 ] || faulted "$cfg"; then log "[$cfg] boot FAILED"; FAULT=1
    else
        docker exec white-whale-bench env | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$C/env.txt"
        LC_ALL=C diff "$S/production-before.env" "$C/env.txt" > "$C/envdiff.txt"; log "[$cfg] env diff vs production: $(grep -E '^[<>]' "$C/envdiff.txt" | tr '\n' ' ')"
        metrics "$C/metrics-boot.json"
        # Engram warm-up through the container (charged to its cgroup): a host that has served a while
        t=$(date +%s.%N); docker exec white-whale-bench cat "${SHARDS[@]}" > /dev/null
        echo "engram_warm_s=$(echo "$(date +%s.%N) - $t" | bc)" >> "$C/boot.txt"; memsnap "$cfg" warm
        export WW_BENCH_OUT=$C
        step $cfg warmup python3 "$R/tools/cold_prefill.py" --timing-only 5000,602047 > "$C/warm.jsonl" 2> "$C/warm.err" &&
        step $cfg cold60k python3 "$R/tools/cold_prefill.py" --timing-only 19000,5817 > "$C/cold.jsonl" 2> "$C/cold.err" &&
        step $cfg cold196k python3 "$R/tools/cold_prefill.py" --timing-only 62000,5818 >> "$C/cold.jsonl" 2>> "$C/cold.err" &&
        { memsnap "$cfg" cold; true; } &&
        step $cfg dec25k env -u SHELLOPTS SERVER=external CLIENTS="1 6" WAVES=2 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1 FUNCTIONS=700 bash "$R/benchmarks/harness/decode.sh" "$cfg-25k" > "$C/25k.summary" 2>&1 &&
        { memsnap "$cfg" 25k; true; } &&
        step $cfg dec400k env -u SHELLOPTS SERVER=external CLIENTS="1" WAVES=2 VARY=7 MAX_TOKENS=1500 DISTINCT=1 PRIME=1 FUNCTIONS=10080 bash "$R/benchmarks/harness/decode.sh" "$cfg-400k" > "$C/400k.summary" 2>&1 &&
        { memsnap "$cfg" 400k; true; } &&
        step $cfg chat3 python3 -I "$S/chat3.py" "$R/tools" > "$C/chat3.jsonl" 2>&1 &&
        step $cfg image python3 -I "$S/image1.py" "$R/tools" > "$C/image1.json" 2>&1
        metrics "$C/metrics-final.json"; memsnap "$cfg" final
    fi
    docker logs -t white-whale-bench > "$C/server.log" 2>&1
    echo "fatal_lines=$(grep -cE "$FATAL_RE" "$C/server.log") request_error_lines=$(grep -c 'request error' "$C/server.log") fails=$FAILS fault=$FAULT xid=$(xid) X0=$X0" >> "$C/boot.txt"
    log "[$cfg] $(tail -1 "$C/boot.txt")"
    mcompose "$cfg" down --timeout 240 >> "$C/down.out" 2>&1
    kill $smp 2>/dev/null; wait $smp 2>/dev/null
    scrub "$C"/*.txt "$C"/*.json "$C"/*.jsonl "$C"/*.log "$C"/*.out "$C"/*.err "$C"/*.summary
    du -sh "$C/prefix-scratch" >> "$C/boot.txt" 2>&1; rm -rf "$C/prefix-scratch"
    gzip -f "$C/server.log"
    [ $FAULT = 0 ] && [ $FAILS = 0 ]
}
X0=$(xid); echo "$X0" > "$S/X0"
settings > "$S/host-settings-start.txt"
log "session start pid $$; Xid $X0; $(grep cpu_cap "$S/host-settings-start.txt"); image $IMG ($(docker image inspect $IMG --format '{{.Id}}' | cut -c1-19)); cfgs $CFGS"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$S/production-before.env"
docker inspect white-whale --format 'image={{.Config.Image}} id={{.Image}} memory={{.HostConfig.Memory}} memswap={{.HostConfig.MemorySwap}} started={{.State.StartedAt}}' > "$S/production-before.txt" 2>&1
trap final EXIT
trap 'log "signal: stopping"; exit 130' INT TERM HUP
if prod_up; then clean_env python3 -I tools/ww down >> "$S/restore.out" 2>&1; log "ww down rc=$?"; fi
docker ps -aq -f name='^white-whale$' | grep -q . && { log "production container still present: stop + rm"; docker stop -t 240 white-whale; docker rm white-whale; } >> "$S/run.log" 2>&1
for cfg in $CFGS; do
    run_cfg "$cfg"; rc=$?; log "[$cfg] done rc=$rc"
    [ $rc = 0 ] || { touch "$S/ATTENTION-$cfg"; [ $rc = 3 ] && break; }
done
log "loop done"
