#!/bin/bash
# clients.sh OUT BASE: one real multi-turn agent task per client (Claude Code, omp) through LiteLLM against the held
# engine, each in a fresh scratch copy of a small repo under /tmp; /metrics and the engine log saved per client.
# Keys come from the rotation tool's printed launch environment and are exported, never printed.
OUT=$1; BASE=$2; SERVICE=${SERVICE:-white-whale-bench}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
source "$REPO/tools/ww_env.sh"
SCR=/tmp/ww-reuse-clients
env_of() {  # export the VAR=value prefix of a harness launch command (the command itself is not run)
    local txt pre
    txt=$(model-cli llm harness "$1" white-whale 2>/dev/null) || return 1  # explicit id: production is stopped
    pre=${txt%%"$1" --*}
    eval "export $pre"
}
TASK='This repository holds a small Python tool. Step by step: (1) list the files; (2) read own_recall.py and ww_env.py; (3) read tests/test_own_recall.py; (4) add a --seed-offset option (integer, default 0) to own_recall.py that is added to the conversation number in filler() and plan(), and pass it through run_conv; (5) add one unit test for it to tests/test_own_recall.py; (6) run python3 -m py_compile on both files. Then reply with a two-line summary of the change.'
for client in claude omp; do
    d=$SCR/$client; rm -rf "$d"; mkdir -p "$d/tests"
    cp "$REPO/tools/own_recall.py" "$REPO/tools/ww_env.py" "$d/"; cp "$REPO/tests/test_own_recall.py" "$d/tests/"
    sed -i 's/^import _sandbox.*$//' "$d/tests/test_own_recall.py"
    ( cd "$d" && git init -q && git add -A && git -c user.email=t@t -c user.name=t commit -qm base )
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$client.metrics-before.json"
    since=$(date -u +%Y-%m-%dT%H:%M:%SZ); t0=$(date +%s)
    (
        # A clean client environment: no variable of the calling Claude Code session (a child session otherwise
        # routes through its parent; first attempt 2026-12-21 01:31 ran on the parent's model).
        for v in $(compgen -e | grep -E '^(CLAUDE|ANTHROPIC|MODEL_CLI_OMP|TYPESAFE)'); do unset "$v"; done
        env_of "$client" || { echo "no harness environment for $client" >&2; exit 3; }
        cd "$d"
        if [ "$client" = claude ]; then
            timeout 900 claude -p "$TASK" --model "$ANTHROPIC_DEFAULT_SONNET_MODEL" --dangerously-skip-permissions \
                --max-turns 20 --output-format json
        else
            timeout 900 omp -p --no-session --extension "$HOME/.cache/model-cli/omp-provider.mjs" \
                --model 'model-cli-omp-litellm-white-whale/DeepSeek V4.1 Flash (Rust TP2)' --thinking auto "$TASK"
        fi
    ) > "$OUT/$client.out" 2> "$OUT/$client.err"
    rc=$?
    ww_curl -s -m 10 "$BASE/metrics" > "$OUT/$client.metrics-after.json"
    docker logs -t --since "$since" "$SERVICE" 2>&1 | gzip > "$OUT/$client.engine.log.gz"
    ( cd "$d" && git diff --stat ) > "$OUT/$client.diffstat" 2>&1
    echo "$client rc=$rc s=$(( $(date +%s) - t0 )) restores: $(zcat "$OUT/$client.engine.log.gz" | grep -o 'prefix grid restore=[a-z_-]*' | sort | uniq -c | tr '\n' ' ')"
done
