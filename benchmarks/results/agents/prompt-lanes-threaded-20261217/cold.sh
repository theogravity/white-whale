#!/bin/bash
# Step 3 (plan): one cold arm through prompts.sh (fresh boot, empty prefix tier), the cmp-1214 prompts (seed sets
# a = 602041.. and b = 5817..). $1 = arm label, $2 = image, rest = ENV=VAL. PLAN=1: also the planning fixture
# (tools/app_build.py --tasks planning, greedy C1) on the same boot before it goes down.
S=$(cd "$(dirname "$0")" && pwd)
WT=/home/theo/src/ww-lanes-threaded
# The worktree has no deploy/.env: take the production checkout's env file (API key, machine setup), as tools/ww does.
export WW_ENV_FILE=${WW_ENV_FILE:-$(sed -n 's/^WW_ENV_FILE=//p' /home/theo/llm/white-whale/deploy/.env | sed "s|^~|$HOME|")} WW_PROD_REPO=/home/theo/llm/white-whale
label=$1; image=$2; shift 2
export WW_BENCH_OUT=$S/cold WW_IMAGE=$image SEED=602041
mkdir -p "$WW_BENCH_OUT"
export PROMPTS=${PROMPTS:-"19000,602041 62000,602042 19000,5817 62000,5818"}
log() { echo "$(date -Is) $label: $*" >> "$S/run.log"; }
x0=$(journalctl -k -b 2>/dev/null | grep -ci xid)
if [ "${PLAN:-0}" = 1 ]; then export KEEP=1; fi
env -u SHELLOPTS bash "$WT/benchmarks/harness/prompts.sh" "$label" "$@"
rc=$?
log "prompts rc=$rc: $(grep -h "" "$WW_BENCH_OUT/summary.log" | tail -${N:-4} | tr '\n' '|') Xid $x0 -> $(journalctl -k -b 2>/dev/null | grep -ci xid)"
if [ "${PLAN:-0}" = 1 ]; then
    source "$WT/benchmarks/harness/lib.sh"
    install_restore_trap
    load_key
    measure_begin "plan-$label"
    (cd "$WT/tools" && python3 app_build.py --tasks planning --base "$BASE" > "$WW_BENCH_OUT/$label-planning.jsonl" 2> "$WW_BENCH_OUT/$label-planning.err")
    measure_end
    log "planning: $(grep -h '"summary": true' "$WW_BENCH_OUT/$label-planning.jsonl" | python3 -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['sha256'][:12], d['hashes'])")"
    docker logs white-whale-bench > "$WW_BENCH_OUT/$label-planning.server.log" 2>&1; gzip -f "$WW_BENCH_OUT/$label-planning.server.log"
    server_down
fi
exit $rc
