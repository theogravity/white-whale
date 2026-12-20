#!/bin/bash
# Run session.sh with the given steps, retrying every 5 min while another job holds the GPU job lock (exit 75).
D=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 96); do
    env -u SHELLOPTS bash "$D/session.sh" "$@"
    rc=$?
    [ $rc = 75 ] || break
    echo "$(date -Is) lock held by another job (exit 75): retry in 5 min"
    sleep 300
done
echo "$(date -Is) queue.sh: session.sh rc=$rc"
exit $rc
