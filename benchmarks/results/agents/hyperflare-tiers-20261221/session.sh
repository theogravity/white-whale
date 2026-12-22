#!/bin/bash
# Session hyperflare-tiers-20261221 driver: session hyperflare-20261221's session.sh with paths changed, a smoke run type
# (S* = smoke.sh) and a host-RAM sampler (mem.log: `free -m` every 10 s for the whole session). Its header follows.
# Session hyperflare-20261221 driver (2026-12-21): Hyperflare only (the `flare` runtime on Local Inference Lab's 2.65 bpw
# TrellisMX core, the model card's 2x 96 GB configuration), compared with existing White Whale (cmp-20261221) and vLLM
# (cmp-20261220, decode-matrix-20261216) data; neither is re-run. From session cmp-20261221's session.sh: the GPU job lock
# (fd 9) for the whole session, idle check, production recorded and stopped with the rotation tool, then per run a host
# check (nr_dirty < 100k pages, /proc/pressure/io some avg10 < 1 %, waits up to 20 min; the core's Engram page-cache
# residency; running builds), host settings equal to the start, Xid unchanged, then the run; production restored with
# the rotation tool by the EXIT trap and recorded (after).
# Runs (RUNS, default "H1 HM1 H2 HM2"): P0 = probe.sh (API compatibility, not timed), H1 / H2 = arm.sh -> cmp/final.sh
# (H2 with QUALITY=1), HM1 / HM2 = matrix.sh. Each a fresh boot.
# A fault (Xid change, fatal log line, dead container, /home < 80 GiB) or a host-settings change stops the queue.
cd /home/theo/src/ww-hyperflare-tiers || exit 2
S=$PWD/benchmarks/results/agents/hyperflare-tiers-20261221
O=$S/cmp
RUNS=${RUNS:-"H1 HM1 H2 HM2"}
source "$S/hf_lib.sh"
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
builds() { env -u SHELLOPTS bash tools/ww_build.sh --status 2>/dev/null | grep '^builds' | tr '\n' ' '; }
hostcheck() {
    local i d p
    for i in $(seq 1 40); do
        d=$(dirty); p=$(io10)
        [ "$d" -lt 100000 ] && awk "BEGIN{exit !($p < 1)}" && break
        log "host busy before $1: nr_dirty=$d io_some_avg10=$p; waiting"; sleep 30
    done
    { echo "# host check before $1 ($(date -Is))"; grep -E '^nr_dirty |^nr_writeback ' /proc/vmstat
      echo "--- /proc/pressure/io"; cat /proc/pressure/io; echo "hyperflare_engram_resident=$(hf_resident)"
      echo "$(builds)"; uptime; free -g | head -2; } > "$S/host-check-$1.txt"
    log "host check $1: nr_dirty=$(dirty) io_some_avg10=$(io10) hyperflare_engram_resident=$(hf_resident) $(builds)"
}
record() {
    {
        docker inspect white-whale --format '{{.Config.Image}} {{.Image}} {{.State.Health.Status}} {{.State.StartedAt}}'
        docker inspect white-whale --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'
        echo "health=$(health)"
    } > "$O/production-$1.txt" 2>&1
    docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$O/production-$1.env"
}
restore() {
    local c
    for c in hyperflare white-whale-bench dsv41-flash-exl3; do
        docker ps -aq -f name="^$c\$" | grep -q . && { log "$c still present: stop + rm"; docker stop -t 120 "$c" >> "$S/run.log" 2>&1; docker rm "$c" >> "$S/run.log" 2>&1; }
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
    kill "$MEMPID" 2>/dev/null
    restore
    prod_up && record after
    settings > "$S/host-settings-end.txt"
    log "end: Xid $(xid) (X0 $X0); /home free $(free_g)G; host settings $(cmp -s "$S/host-settings-start.txt" "$S/host-settings-end.txt" && echo unchanged || echo CHANGED)"
    touch "$S/SESSION-DONE"
}
rm -f "$S/SESSION-DONE"
( while sleep 10; do echo "$(date -Is) $(free -m | awk '/^Mem:/{print "used_mib=" $3, "avail_mib=" $7, "shared_mib=" $5, "buffcache_mib=" $6}') $(free -m | awk '/^Swap:/{print "swap_used_mib=" $3}') prefix_disk=$(hf_prefix_du)"; done >> "$S/mem.log" ) &
MEMPID=$!
X0=$(xid); echo "$X0" > "$S/X0"
settings > "$S/host-settings-start.txt"
log "session start (pid $$); Xid $X0; cpu cap $(cat /sys/class/hwmon/hwmon5/power1_cap) uW; /home free $(free_g)G; harness $(git rev-parse --short HEAD); image $HF_IMAGE; runs $RUNS"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead"
prod_up && record before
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
        S*) log "smoke $run $HF_KV_EXTEND"; env -u SHELLOPTS bash "$S/smoke.sh" "$run" > "$S/smoke-$run.out" 2>&1; rc=$? ;;
        P*) log "probe $run"; env -u SHELLOPTS bash "$S/probe.sh" "$run" > "$S/probe-$run.out" 2>&1; rc=$? ;;
        H1) log "arm H1 hyperflare LLMBENCH=1"; env -u SHELLOPTS bash "$S/arm.sh" H1 hyperflare LLMBENCH=1 > "$S/arm-H1.out" 2>&1; rc=$? ;;
        H2) log "arm H2 hyperflare QUALITY=1"; env -u SHELLOPTS bash "$S/arm.sh" H2 hyperflare QUALITY=1 > "$S/arm-H2.out" 2>&1; rc=$? ;;
        HM*) log "matrix $run hyperflare"; env -u SHELLOPTS bash "$S/matrix.sh" "$run" hyperflare > "$S/matrix-$run.out" 2>&1; rc=$?
            log "matrix $run end rc=$rc fault=$([ -e "$S/runs/FAULT-$run" ] && echo 1 || echo 0) $(grep -E 'client_failures|xid_after|engram_resident|boot_to_serving|_incomplete|ctx_.*_rc' "$S/runs/$run.meta" | tr '\n' ' ')"
            [ -e "$S/runs/FAULT-$run" ] && rc=5 ;;
        *) log "unknown run $run"; continue ;;
    esac
    log "run $run rc=$rc"
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $run: stop"; touch "$S/ATTENTION"; break; }
    [ $rc = 0 ] || { log "ATTENTION: run $run rc=$rc: stop"; touch "$S/ATTENTION"; break; }
done
log "session loop done"
