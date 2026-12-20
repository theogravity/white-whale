#!/bin/bash
# Session cmp-20261220 driver: session cmp-1214's Part 2 only (results/agents/session-cmp-1214-20261215/session.sh with
# its queue reduced to the four arms, plus session V's record() / native-flags.env step). Holds the GPU job lock (fd 9)
# for its whole life, so every harness call it starts inherits it (WW_GPU_LOCK_FD). Sequence:
#   wait for an idle production (idle_check.py, up to 30 min) -> record production (before) -> native-flags.env
#   (production's own WW_* values: no key, no setup names, no build revision) -> stop production with the rotation tool
#   -> arm.sh N1 native, V1 vllm, N2 native QUALITY=1, V2 vllm QUALITY=1 (each one fresh boot of cmp/final.sh)
#   -> restore production with the rotation tool (EXIT trap, also on a fault or signal) -> record production (after).
# A fault (Xid change, fatal log line, hang, dead container, /home < 80 GiB) stops the arm sequence.
# Production on this host is started by the model-rotation tool (~/llm/models/white-whale.yml); the restore uses the same
# tool, with every WW_* name stripped from its environment (lib.sh production_env's rule).
cd /home/theo/src/ww-cmp2 || exit 2
S=$PWD/benchmarks/results/agents/session-cmp-20261220
O=$S/cmp
IMG=${IMG:-white-whale:3688164}
SETUP_VARS=(WW_HOST_PREFIX_DIR WW_PLANS_DIR WW_GPUS WW_PORT WW_MODEL_DIR WW_CUDA_DIR WW_HOST_CUDA_TARGET WW_API_KEY
            WW_TP2_IMAGE WW_EXTRA_COMPOSE WW_RUN_UID WW_RUN_GID WW_CPUEXP_DIR WW_PREFILL_CHUNK RAYON_NUM_THREADS)
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 600 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
printf 'pid=%s comm=%s since=%s\n' "$$" "$(cat /proc/$$/comm)" "$(date -Is)" > "${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$S
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
mcli() {
    local unset=(-u SHELLOPTS) n
    for n in $(compgen -e); do case $n in WW_*|DS4_*) unset+=(-u "$n") ;; esac; done
    env "${unset[@]}" MODEL_CLI_NO_UPDATE=1 model-cli "$@" < /dev/null
}
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
record() { # record before|after: production container, mounts, env (no key), /health
    {
        docker inspect white-whale --format '{{.Config.Image}} {{.Image}} {{.State.Health.Status}} {{.State.StartedAt}}'
        docker inspect white-whale --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'
        echo "health=$(health)"
    } > "$O/production-$1.txt" 2>&1
    docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | LC_ALL=C sort > "$O/production-$1.env"
}
restore() {
    if ! prod_up; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 240 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        docker ps -aq -f name='^dsv41-flash-exl3$' | grep -q . && { log "vLLM container still present: stop"; docker stop -t 240 dsv41-flash-exl3 >> "$S/run.log" 2>&1; docker rm dsv41-flash-exl3 >> "$S/run.log" 2>&1; }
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
    log "end: Xid $(xid) (X0 $X0); /home free $(df -h --output=avail /home | tail -1)"
    touch "$S/SESSION-DONE"
}
X0=$(xid); echo "$X0" > "$S/X0"
log "session start (pid $$); Xid $X0; cpu cap $(cat /sys/class/hwmon/hwmon5/power1_cap) uW; /home free $(df -h --output=avail /home | tail -1); harness $(git rev-parse --short HEAD); image $IMG"
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && log "production idle" || log "production still busy after 30 min: going ahead"
record before
grep -E '^WW_' "$O/production-before.env" | grep -vE '^WW_BUILD_REVISION=' | while IFS= read -r kv; do
    n=${kv%%=*}; [[ " ${SETUP_VARS[*]} " == *" $n "* ]] || printf '%s\n' "$kv"
done > "$O/native-flags.env"
log "production before: $(head -1 "$O/production-before.txt"); native flags $(wc -l < "$O/native-flags.env")"
trap final EXIT
trap 'log "signal: stopping"; exit 130' INT TERM HUP
if prod_up; then
    log "model-cli llm stop"; mcli llm stop >> "$S/restore.out" 2>&1; log "model-cli stop rc=$?"
    prod_up && { log "production still up after stop: abort"; exit 3; }
fi
for spec in "N1 native" "V1 vllm" "N2 native QUALITY=1" "V2 vllm QUALITY=1"; do
    # shellcheck disable=SC2086
    set -- $spec
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $1: stop"; touch "$S/ATTENTION"; break; }
    log "arm $spec"
    label=$1; shift
    env -u SHELLOPTS bash "$S/arm.sh" "$label" "$@" WW_IMAGE="$IMG" > "$S/arm-$label.out" 2>&1; rc=$?
    log "arm $label rc=$rc"
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $label: stop"; touch "$S/ATTENTION"; break; }
    [ $rc = 0 ] || { log "ATTENTION: arm $label rc=$rc: stop"; touch "$S/ATTENTION"; break; }
done
log "session loop done"
