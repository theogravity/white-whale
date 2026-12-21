#!/bin/bash
# Start session.sh when the GPU job lock is free (exit 75 = busy: retry every 5 min).
D=$(cd "$(dirname "$0")" && pwd)
while :; do
    env -u SHELLOPTS bash "$D/session.sh" "$@"; rc=$?
    [ $rc = 75 ] || { echo "$(date -Is) session.sh rc=$rc"; exit $rc; }
    echo "$(date -Is) GPU busy, retry in 300 s"; sleep 300
done
