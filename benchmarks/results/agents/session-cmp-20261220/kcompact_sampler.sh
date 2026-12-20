#!/bin/bash
# Session cmp-20261220 side monitor (started 01:14 PST during N1, after N1's slow six-client prime): every 30 s the
# CPU time of kcompactd0 and the compaction counters of /proc/vmstat, until the session driver ends.
S=$(cd "$(dirname "$0")" && pwd)
while [ ! -e "$S/SESSION-DONE" ]; do
    echo "$(date -Is) kcompactd_cpu=$(ps -o time= -p "$(pgrep -x kcompactd0)" | tr -d ' ') $(grep -E '^compact_(stall|fail|success|daemon_wake|migrate_scanned)' /proc/vmstat | tr '\n' ' ') $(free -g | awk '/Mem:/ {print "used="$3" free="$4" cache="$6" avail="$7}')"
    sleep 30
done >> "$S/kcompact.log"
