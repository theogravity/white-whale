#!/bin/bash
# Session hyperflare-20261221 arm (session cmp-20261221's arm.sh; the leftover-container check is the Hyperflare
# container's): usage arm.sh LABEL hyperflare [VAR=VAL ...] (e.g. QUALITY=1). Refuses when /home has < 80 GiB free;
# waits for GPUs 1, 2 to have no compute process; runs cmp/final.sh (one fresh boot); afterwards makes sure no Hyperflare
# container is left. Exit status: final.sh's rc, or 5 on a fault (Xid change, fatal log line, dead container), so the
# session queue stops and the driver restores production.
S=$(cd "$(dirname "$0")" && pwd); O=$S/cmp
label=$1; engine=$2; shift 2
log() { echo "$(date -Is) $*" >> "$S/run.log"; }
free_g() { df --output=avail -BG /home | tail -1 | tr -d ' G'; }
hf_left() {
    docker ps -aq -f name='^hyperflare$' | grep -q . || return 0
    log "hyperflare container still present: stopping and removing it"
    docker stop -t 120 hyperflare >/dev/null 2>&1; docker rm hyperflare >/dev/null 2>&1
}
[ "$(free_g)" -ge 80 ] || { log "arm $label refused: /home free $(free_g)G < 80G"; exit 4; }
apps=
for _ in $(seq 1 30); do apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader -i 1,2); [ -z "$apps" ] && break; sleep 2; done
log "begin $label $engine [$*]; gpu1/2 apps: [${apps}] home_free=$(free_g)G xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)"
env "$@" env -u SHELLOPTS bash "$O/final.sh" "$label" "$engine"; rc=$?
hf_left
log "end $label rc=$rc fault=$([ -e "$O/FAULT-$label" ] && echo 1 || echo 0) $(grep -E 'prime_wall_s|client_failures|xid_after|engram_resident|boot_to_serving|quality_rc|qneedles' "$O/$label.meta" | tr '\n' ' ') home_free=$(free_g)G"
[ -e "$O/FAULT-$label" ] && exit 5
exit $rc
