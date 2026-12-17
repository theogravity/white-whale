#!/bin/bash
# Session prompt-lanes-threaded driver (plan: benchmarks/harness/plans/prompt-lanes-threaded.md; shape of session
# cmp-1214's driver). Holds the GPU job lock (fd 9) for its whole life, so every GPU test and harness driver it starts
# inherits it (WW_GPU_LOCK_FD). Stages are popped one at a time from $S/queue (first line):
#   SH:<script> [args]  run $S/<script> (env -u SHELLOPTS bash), output $S/<script-stem>[-args].out
#   DOWN                stop production (production checkout's tools/ww down, every WW_* name stripped)
#   UP                  restore production when it is down (tools/ww up, same rule)
#   END                 exit (the EXIT trap restores production)
# Nested harness drivers run with NO_RESTORE=1 (this driver restores once, at its end, on any exit path).
WT=/home/theo/src/ww-lanes-threaded
PROD=/home/theo/llm/white-whale
S=$WT/benchmarks/results/agents/prompt-lanes-threaded-20261217
cd "$WT" || exit 2
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -n 9 || { echo "$(date -Is) GPU job lock busy" >> "$S/run.log"; exit 75; }
export WW_GPU_LOCK_FD=9 WW_SESSION_DIR=$S NO_RESTORE=1
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
prod_up() { docker ps --format '{{.Names}}' | grep -qx white-whale; }
ww() {
    local unset=(-u SHELLOPTS -u NO_RESTORE) n
    for n in $(compgen -e); do case $n in WW_GPU_LOCK|WW_GPU_LOCK_FD) ;; WW_*|DS4_*) unset+=(-u "$n") ;; esac; done
    (cd "$PROD" && env "${unset[@]}" WW_GPU_LOCK_FD=9 tools/ww "$@" < /dev/null)
}
health() { curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8001/health; }
restore() {
    if ! prod_up; then
        docker ps -q -f name='^white-whale-bench$' | grep -q . && { log "bench container still up: stop"; docker stop -t 240 white-whale-bench >> "$S/run.log" 2>&1; docker rm white-whale-bench >> "$S/run.log" 2>&1; }
        log "production not up: tools/ww up"
        ww up >> "$S/restore.out" 2>&1; log "tools/ww up rc=$?"
    fi
    local h=000
    for _ in $(seq 1 90); do h=$(health); [ "$h" = 200 ] && break; sleep 5; done
    log "production health $h; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ')"
}
stop_prod() {
    prod_up || { log "production already down"; return 0; }
    log "tools/ww down"; ww down >> "$S/restore.out" 2>&1; log "tools/ww down rc=$?"
    prod_up && { log "production still up after down"; return 1; }
    return 0
}
final() {
    restore
    log "end: Xid $(xid); /home free $(df -h --output=avail /home | tail -1)"
}
trap final EXIT
X0=$(xid)
log "session start (pid $$); Xid $X0; power cap $(cat /sys/class/hwmon/hwmon5/power1_cap 2>/dev/null); /home free $(df -h --output=avail /home | tail -1)"
nvidia-smi -q -d CLOCK -i 1,2 > "$S/clocks-start.txt" 2>&1
IDLE_MAX=${IDLE_MAX:-5400}
idle=0
while :; do
    st=$(head -1 "$S/queue" 2>/dev/null)
    if [ -z "$st" ]; then
        [ $idle = 0 ] && log "queue empty: waiting (up to ${IDLE_MAX}s)"
        sleep 10; idle=$((idle + 10))
        [ $idle -ge "$IDLE_MAX" ] && { log "idle timeout"; break; }
        continue
    fi
    idle=0
    sed -i 1d "$S/queue"
    log "stage $st"
    x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) before $st: stop"; touch "$S/ATTENTION"; break; }
    case $st in
        SH:*) a=${st#SH:}; f=${a%% *}; args=; [ "$a" != "$f" ] && args=${a#* }
              # shellcheck disable=SC2086
              env -u SHELLOPTS bash "$S/$f" $args > "$S/${f%.sh}${args:+-${args// /_}}.out" 2>&1; rc=$?
              log "$st rc=$rc"
              x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $st: stop"; touch "$S/ATTENTION"; break; }
              [ $rc = 0 ] || { [ -s "$S/queue" ] && cat "$S/queue" >> "$S/queue.held"; : > "$S/queue"; touch "$S/ATTENTION"; log "ATTENTION: $st rc=$rc (queue moved to queue.held)"; } ;;
        DOWN) stop_prod || { : > "$S/queue"; touch "$S/ATTENTION"; } ;;
        UP) restore ;;
        END) break ;;
        *) log "unknown stage $st" ;;
    esac
done
log "session loop done"
