#!/bin/bash
# Host facts (sessions decode-400k-bisect, decode-clean): kernel, driver, uptime, CPU governor / boost / frequency, THP, memory,
# swap, pressure, block-device activity, other heavy processes. Read-only.
echo "# $(date -Is)"
echo "kernel=$(uname -r)"; echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
echo "uptime=$(uptime)"; echo "boot=$(uptime -s)"
echo "governor=$(sort /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | uniq -c | tr '\n' ' ')"
echo "epp=$(sort /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 2>/dev/null | uniq -c | tr '\n' ' ')"
echo "boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null) amd_pstate=$(cat /sys/devices/system/cpu/amd_pstate/status 2>/dev/null)"
echo "cpu_mhz_mean=$(awk '/^cpu MHz/{s+=$4;n++} END {printf "%.0f", s/n}' /proc/cpuinfo)"
echo "thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
echo "vmstat: $(grep -E '^(nr_dirty|nr_writeback|pgmajfault) ' /proc/vmstat | tr '\n' ' ')"
echo "engram_resident_bytes=$(fincore -b -n -o RES /mnt/models/dsv41-flash-1214-exl3/model-0004[78]-of-00048.safetensors | awk '{r+=$1} END {print r}') of 110910335536"
echo "--- free -g"; free -g
echo "--- meminfo"; grep -E '^(MemFree|Cached|Dirty|Writeback|AnonHugePages|Shmem|Mlocked|HugePages_Total|SwapFree|SwapTotal)' /proc/meminfo
echo "--- buddyinfo (Normal zones)"; grep Normal /proc/buddyinfo
echo "--- pressure"; for r in cpu io memory; do echo "$r: $(tr '\n' ' ' < /proc/pressure/$r)"; done
echo "--- loadavg $(cat /proc/loadavg)"
echo "--- top CPU processes"; ps -eo pid,pcpu,etime,comm --sort=-pcpu | head -8
echo "--- dd / block writers"; ps -eo pid,etime,args | grep -E '[d]d if=|[f]io |[r]sync ' | head
echo "--- block devices"; lsblk -d -o NAME,SIZE,TRAN,MODEL | grep -v loop
echo "--- docker"; docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
