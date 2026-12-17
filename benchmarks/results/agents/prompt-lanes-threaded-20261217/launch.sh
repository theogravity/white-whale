#!/bin/bash
# Start session.sh as soon as the GPU job lock is free (exit 75 = held by another job: retry every 3 min).
S=$(cd "$(dirname "$0")" && pwd)
while :; do
    env -u SHELLOPTS bash "$S/session.sh"; rc=$?
    [ $rc = 75 ] || break
    sleep 180
done
echo "$(date -Is) launch: session.sh rc=$rc" >> "$S/run.log"
