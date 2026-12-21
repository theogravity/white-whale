#!/bin/bash
# Session cmp-20261221 driver (2026-12-21): White Whale only, production's configuration including decode-KV reuse
# (WW_PREFIX_OWN_OUTPUT_KV=1), compared with the existing vLLM data (cmp-20261220 V1 / V2, decode-matrix-20261216 V1b / V2).
# From session cmp-20261220's session.sh (arms N1 / N2 through arm.sh -> cmp/final.sh) and session decode-matrix's
# session.sh (runs through matrix.sh), merged into one queue: N1 (comparison suite), M1 (decode matrix), N2 (comparison
# suite + quality), M2 (decode matrix); each a fresh boot of white-whale:c346924. Holds the GPU job lock (fd 9) for its
# whole life, so every harness call it starts inherits it (WW_GPU_LOCK_FD). Sequence:
#   wait for an idle production (idle_check.py, up to 30 min) -> record production (before) -> native-flags.env
#   (production's own WW_* values: no key, no setup names, no build revision; to cmp/ and runs/) -> stop production with
#   the rotation tool -> per run: host check (benchmark rule since 2026-12-21: nr_dirty, /proc/pressure/io, Engram
#   page-cache residency, running builds; waits up to 20 min for a quiet host), host settings equal to the start, Xid
#   unchanged, then the run -> restore production with the rotation tool (EXIT trap) -> record production (after).
# A fault (Xid change, fatal log line, hang, dead container, /home < 80 GiB) or a host-settings change stops the queue.
cd /home/theo/src/ww-cmp3 || exit 2
S=$PWD/benchmarks/results/agents/session-cmp-20261221
O=$S/cmp
IMG=${IMG:-white-whale:c346924}
RUNS=${RUNS:-"N1 M1 N2 M2"}
SETUP_VARS=(WW_HOST_PREFIX_DIR WW_PLANS_DIR WW_GPUS WW_PORT WW_MODEL_DIR WW_CUDA_DIR WW_HOST_CUDA_TARGET WW_API_KEY
            WW_TP2_IMAGE WW_EXTRA_COMPOSE WW_RUN_UID WW_RUN_GID WW_CPUEXP_DIR WW_PREFILL_CHUNK RAYON_NUM_THREADS)
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 600 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$S
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
mcli() {
    local unset=(-u SHELLOPTS) n
    for n in $(compgen -e); do case $n in WW_*|DS4_*) unset+=(-u "$n") ;; esac; done
    env "${unset[@]}" MODEL_CLI_NO_UPDATE=1 model-cli "$@" < /dev/null
}
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
settings() { env -u SHELLOPTS bash "$S/host_settings.sh" | grep -v '^#'; }
dirty() { awk '$1=="nr_dirty"{print $2}' /proc/vmstat; }
io10() { awk '/^some/{split($2,a,"="); print a[2]}' /proc/pressure/io; }
resident() { fincore -b -n -o RES,SIZE "${SHARDS[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f%%", 100*r/s}'; }
builds() { env -u SHELLOPTS bash tools/ww_build.sh --status 2>/dev/null | grep '^builds' | tr '\n' ' '; }
hostcheck() { # hostcheck RUN: wait (<= 20 min) for nr_dirty < 100k pages and io some avg10 < 1; record the state
    local i d p
    for i in $(seq 1 40); do
        d=$(dirty); p=$(io10)
        [ "$d" -lt 100000 ] && awk "BEGIN{exit !($p < 1)}" && break
        log "host busy before $1: nr_dirty=$d io_some_avg10=$p; waiting"; sleep 30
    done
    { echo "# host check before $1 ($(date -Is))"; grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat
      echo "--- /proc/pressure/io"; cat /proc/pressure/io; echo "engram_resident=$(resident)"
      echo "$(builds)"; uptime; free -g | head -2; } > "$S/host-check-$1.txt"
    log "host check $1: nr_dirty=$(dirty) io_some_avg10=$(io10) engram_resident=$(resident) $(builds)"
}
record() { # record before|after: production container, mounts, env (no key), /health
    {
        docker inspect white-whale --format '{{.Config.Image}} {{.Image}} {{.State.Health.Status}} {{.State.StartedAt}}'
        docker inspect white-whale --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'
        echo "health=$(health)"
    } > "$O/production-$1.txt" 2>&1
    docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$O/production-$1.env"
}
restore() {
    local c
    for c in white-whale-bench dsv41-flash-exl3; do
        docker ps -aq -f name="^$c\$" | grep -q . && { log "$c still present: stop + rm"; docker stop -t 240 "$c" >> "$S/run.log" 2>&1; docker rm "$c" >> "$S/run.log" 2>&1; }
    done
    if ! prod_up; then
        log "production not up: model-cli llm switch white-whale"
        mcli llm switch white-whale >> "$S/restore.out" 2>&1; log "model-cli switch rc=$?"
    fi
    local h=000
    for _ in $(seq 1 60); do h=$(health); [ "$h" = 200 ] && break; sleep 5; done
    log "production health $h; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
final() {
    restore
    prod_up && record after
    settings > "$S/host-settings-end.txt"
    log "end: Xid $(xid) (X0 $X0); /home free $(free_g)G; host settings $(cmp -s "$S/host-settings-start.txt" "$S/host-settings-end.txt" && echo unchanged || echo CHANGED)"
    touch "$S/SESSION-DONE"
}
X0=$(xid); echo "$X0" > "$S/X0"
settings > "$S/host-settings-start.txt"
log "session start (pid $$); Xid $X0; cpu cap $(cat /sys/class/hwmon/hwmon5/power1_cap) uW; /home free $(free_g)G; harness $(git rev-parse --short HEAD); image $IMG ($(docker image inspect $IMG --format '{{.Id}}' | cut -c1-19)); runs $RUNS"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead"
record before
cp "$O/production-before.env" "$S/runs/production-before.env"
grep -E '^WW_' "$O/production-before.env" | grep -vE '^WW_BUILD_REVISION=' | while IFS= read -r kv; do
    n=${kv%%=*}; [[ " ${SETUP_VARS[*]} " == *" $n "* ]] || printf '%s\n' "$kv"
done > "$O/native-flags.env"
cp "$O/native-flags.env" "$S/runs/native-flags.env"
log "production before: $(head -1 "$O/production-before.txt"); native flags $(wc -l < "$O/native-flags.env"); $(grep -E '^WW_PREFIX_OWN_OUTPUT_KV=' "$O/native-flags.env")"
trap final EXIT
trap 'log "signal: stopping"; exit 130' INT TERM HUP
if prod_up; then
    log "model-cli llm stop"; mcli llm stop >> "$S/restore.out" 2>&1; log "model-cli stop rc=$?"
    prod_up && { log "production still up after stop: abort"; exit 3; }
fi
for run in $RUNS; do
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $run: stop"; touch "$S/ATTENTION"; break; }
    settings > "$S/host-settings-before-$run.txt"
    cmp -s "$S/host-settings-start.txt" "$S/host-settings-before-$run.txt" || { log "host settings changed before $run: stop"; touch "$S/ATTENTION"; break; }
    [ "$(free_g)" -ge 80 ] || { log "/home free $(free_g)G < 80G before $run: stop"; touch "$S/ATTENTION"; break; }
    hostcheck "$run"
    case $run in
        N1) log "arm N1 native"; env -u SHELLOPTS bash "$S/arm.sh" N1 native WW_IMAGE="$IMG" > "$S/arm-N1.out" 2>&1; rc=$? ;;
        N2) log "arm N2 native QUALITY=1"; env -u SHELLOPTS bash "$S/arm.sh" N2 native QUALITY=1 WW_IMAGE="$IMG" > "$S/arm-N2.out" 2>&1; rc=$? ;;
        M*) log "matrix $run native"; WW_IMAGE="$IMG" env -u SHELLOPTS bash "$S/matrix.sh" "$run" native > "$S/matrix-$run.out" 2>&1; rc=$?
            log "matrix $run end rc=$rc fault=$([ -e "$S/runs/FAULT-$run" ] && echo 1 || echo 0) $(grep -E 'client_failures|xid_after|env_unexpected_diff|engram_resident|_incomplete|ctx_.*_rc' "$S/runs/$run.meta" | tr '\n' ' ')"
            [ -e "$S/runs/FAULT-$run" ] && rc=5 ;;
        *) log "unknown run $run"; continue ;;
    esac
    log "run $run rc=$rc"
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $run: stop"; touch "$S/ATTENTION"; break; }
    [ $rc = 0 ] || { log "ATTENTION: run $run rc=$rc: stop"; touch "$S/ATTENTION"; break; }
done
log "session loop done"
