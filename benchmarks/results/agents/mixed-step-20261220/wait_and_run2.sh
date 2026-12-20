#!/bin/bash
# Part 2: wait for part 1's waiter (wait_and_run.sh) to exit, then run session2.sh, retrying while another job holds
# the GPU job lock (exit 75), every 6 minutes, up to ~6 h. Same image as part 1 (run/session.log's first line).
D=$(cd "$(dirname "$0")" && pwd)
while [ -n "${WAIT_PID:-}" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
img=$(sed -n 's/.*session start: image \([^ ]*\) .*/\1/p' "$D/run/session.log" | head -1)
for i in $(seq 1 60); do
    echo "$(date -Is) part 2 attempt $i image $img" >> "$D/wait.log"
    WW_IMAGE=$img env -u SHELLOPTS bash "$D/session2.sh" "$@" >> "$D/session2.out" 2>&1
    rc=$?
    echo "$(date -Is) part 2 session rc=$rc" >> "$D/wait.log"
    [ $rc = 75 ] || exit $rc
    sleep 360
done
