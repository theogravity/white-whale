#!/bin/bash
# session.sh <label:engine[:lite]>...  session V: waits for an idle production (no foreign request in flight or in the
# last 90 s) and the harness GPU lock (held for the whole session: one GPU job), runs final.sh per spec in order
# (interleaved N1 V1 N2 V2 N3 V3), stops on a fault (Xid change, fatal log line, hang, dead container) or when /home
# falls below 80 GiB free, then restores production (tools/ww up without any harness setting; fallback
# model-cli switch white-whale) and records its state.
REPO=/home/theo/llm/white-whale
O=$REPO/benchmarks/results/agents/final-vllm-20261213
export WW_BENCH_OUT=$O WW_SESSION_DIR=$O NO_RESTORE=1
source $REPO/benchmarks/harness/lib.sh
log() { echo "$(date -Is) $*" >> $O/runner.log; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
restore() {
    log "restoring production"
    production_env "$REPO/tools/ww" up >> $O/runner.log 2>&1
    production_running || { log "tools/ww up failed: model-cli switch white-whale"; production_env model-cli switch white-whale >> $O/runner.log 2>&1; }
    docker inspect white-whale --format '{{.Config.Image}} {{.Image}} {{json .Config.Cmd}} {{.HostConfig.NetworkMode}} {{.HostConfig.Runtime}} {{.State.Health.Status}}' > $O/production-after.txt 2>&1
    docker inspect white-whale --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}' >> $O/production-after.txt 2>&1
    docker exec white-whale env 2>/dev/null | grep -E '^(WW_|CUDA_|RAYON|NVIDIA_VISIBLE)' | grep -vi key | sort > $O/production-after.env
    log "session done; $(docker ps --format '{{.Names}} {{.Image}} {{.Status}}' | grep '^white-whale ') xid=$(xid_count) home_free=$(free_g)G"
    touch $O/SESSION-DONE
}
exec 9>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
for _ in $(seq 1 360); do flock -n 9 && break; sleep 10; done
flock -n 9 || { log "GPU lock busy for 1 h: not started"; touch $O/SESSION-STOPPED; exit 3; }
for _ in $(seq 1 60); do python3 -I $O/idle_check.py >> $O/idle.log 2>&1 && break; sleep 30; done
python3 -I $O/idle_check.py >> $O/idle.log 2>&1 || { log "production busy for 30 min: not started"; touch $O/SESSION-STOPPED; exit 3; }
trap restore EXIT
log "session start: $*; xid=$(xid_count) home_free=$(free_g)G harness=$(git -C $REPO rev-parse --short HEAD)"
stop_production
for spec in "$@"; do
    IFS=: read -r label engine lite <<< "$spec"
    [ "$(free_g)" -ge 80 ] || { log "stop before $label: /home free $(free_g)G < 80G"; touch $O/SESSION-STOPPED; break; }
    for _ in $(seq 1 30); do apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i 1,2); [ -z "$apps" ] && break; sleep 2; done
    log "begin $label $engine${lite:+ lite}; gpu1/2 apps: [${apps}] home_free=$(free_g)G"
    LITE=$([ "$lite" = lite ] && echo 1 || echo 0) env -u SHELLOPTS bash $O/final.sh "$label" "$engine"
    rc=$(cat $O/DONE-$label 2>/dev/null)
    log "end $label rc=$rc fault=$([ -e $O/FAULT-$label ] && echo 1 || echo 0) $(grep -E 'prime_wall_s|client_failures|xid_after' $O/$label.meta | tr '\n' ' ') home_free=$(free_g)G"
    [ -e $O/FAULT-$label ] && { log "stop after $label (fault)"; touch $O/SESSION-STOPPED; break; }
done
