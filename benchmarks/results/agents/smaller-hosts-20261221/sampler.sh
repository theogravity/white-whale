#!/bin/bash
# Session smaller-hosts-20261221 sampler: sampler.sh CGROUP_DIR OUT.csv
# Every 5 s: cgroup memory.current / peak, memory.stat anon / file / shmem / file_mapped / unevictable / active_file /
# inactive_file, memory.events max / oom / oom_kill, container io / memory pressure (some avg10), host io pressure
# (some / full avg10), nr_dirty; every third sample the page-cache residency of the two Engram shards (fincore, %).
CG=$1; OUT=$2
SHARDS=(/mnt/models/dsv41-flash-1214-exl3/model-00047-of-00048.safetensors /mnt/models/dsv41-flash-1214-exl3/model-00048-of-00048.safetensors)
echo "ts,current_gib,peak_gib,anon_gib,file_gib,shmem_gib,file_mapped_gib,unevictable_gib,active_file_gib,inactive_file_gib,ev_max,ev_oom,ev_oom_kill,cg_io_some10,cg_io_full10,cg_mem_some10,host_io_some10,host_io_full10,nr_dirty,engram_res_pct" > "$OUT"
i=0; res=
while [ -e "$CG/memory.current" ]; do
    st=$(awk '$1~/^(anon|file|shmem|file_mapped|unevictable|active_file|inactive_file)$/{printf "%s=%.3f ", $1, $2/2^30}' "$CG/memory.stat")
    g() { echo "$st" | tr ' ' '\n' | awk -F= -v k="$1" '$1==k{print $2}'; }
    ev() { awk -v k="$1" '$1==k{print $2}' "$CG/memory.events"; }
    p() { awk -v k="$2" '$1==k{split($2,a,"="); print a[2]}' "$1"; }
    if [ $((i % 3)) = 0 ]; then res=$(fincore -b -n -o RES,SIZE "${SHARDS[@]}" 2>/dev/null | awk '{r+=$1; s+=$2} END {if (s) printf "%.1f", 100*r/s}'); fi
    echo "$(date +%s),$(awk '{printf "%.3f", $1/2^30}' "$CG/memory.current"),$(awk '{printf "%.3f", $1/2^30}' "$CG/memory.peak"),$(g anon),$(g file),$(g shmem),$(g file_mapped),$(g unevictable),$(g active_file),$(g inactive_file),$(ev max),$(ev oom),$(ev oom_kill),$(p "$CG/io.pressure" some),$(p "$CG/io.pressure" full),$(p "$CG/memory.pressure" some),$(p /proc/pressure/io some),$(p /proc/pressure/io full),$(awk '$1=="nr_dirty"{print $2}' /proc/vmstat),$res" >> "$OUT" 2>/dev/null
    i=$((i + 1)); sleep 5
done
