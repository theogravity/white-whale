#!/bin/bash
# Retry session.sh while another job holds the GPU job lock (exit 75), every 6 minutes, up to ~6 h.
D=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 60); do
    img=$(docker image inspect white-whale:latest --format '{{.Id}}' 2>/dev/null)
    tag=$(docker images --format '{{.Repository}}:{{.Tag}} {{.ID}}' | awk -v id="${img#sha256:}" 'index(id,$2)==1 && $1!="white-whale:latest" && $1!="white-whale:previous"{print $1; exit}')
    echo "$(date -Is) attempt $i image ${tag:-white-whale:latest}" >> "$D/wait.log"
    WW_IMAGE=${tag:-white-whale:latest} env -u SHELLOPTS bash "$D/session.sh" "$@" >> "$D/session.out" 2>&1
    rc=$?
    echo "$(date -Is) session rc=$rc" >> "$D/wait.log"
    [ $rc = 75 ] || exit $rc
    sleep 360
done
