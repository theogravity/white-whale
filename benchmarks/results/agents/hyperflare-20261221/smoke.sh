#!/bin/bash
# Session hyperflare-20261221 smoke (P2, not timed): every fixture client of cmp/final.sh in miniature against the
# running Hyperflare (sourced by probe.sh after hf_up; O, S, REPO set there). One line per client with its rc.
H=$REPO/benchmarks/harness
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
sm() { local n=$1; shift; local r=0; timeout 900 "$@" > "$O/smoke-$n.out" 2>&1 || r=$?; echo "smoke_$n rc=$r $(date -Is)" >> "$O/$label.meta"; }
sm six $UV six_streams.py --baseline --local-size --seed 26611502719397 --input 12000 --output 64 --rounds 1
sm edit env -u SHELLOPTS WW_GPUS=1,2 SERVER=external CLIENTS="1 2" WAVES=2 VARY=7 FUNCTIONS=112 bash $H/decode.sh smoke-edit
sm cold python3 $REPO/tools/cold_prefill.py --no-metrics --timing-only 5000,602047
sm essay env -u SHELLOPTS SERVER=external WORDS=2000 WAVES=1 CLIENTS=2 bash $H/long_ctx.sh smoke-essay
sm needle python3 -I $S/cmp/needle_hash.py --seed 3901 --words 2000 --depths 0.3
sm app $UV app_build.py --base http://127.0.0.1:8001 --chat-template-kwargs '{"enable_thinking": true, "reasoning_effort": "high"}' --tasks plan-configurator-state --max-tokens 1024
sm app_t1 $UV app_build.py --base http://127.0.0.1:8001 --chat-template-kwargs '{"enable_thinking": true, "reasoning_effort": "high"}' --tasks plan-configurator-state --max-tokens 1024 --temperature 1 --seed-base 1000
harness_bg python3 -I "$S/ctk_proxy.py" 8002 http://127.0.0.1:8001 "$O/$label-ctk-proxy.log"; px=$HARNESS_BG_PID; sleep 1
sm needles_proxy python3 "$REPO/tools/needles.py" --base http://127.0.0.1:8002 --seed 3901 --words 2000 --depths 0.3
sm lensweep env PORT=8002 SERVED_MODEL="DeepSeek V4.1 Flash" python3 -I /mnt/models/dsv41-flash-1214-exl3/recipe/bench/len_sweep.py
sm toolcall env PORT=8002 SERVED_MODEL="DeepSeek V4.1 Flash" python3 -I /mnt/models/dsv41-flash-1214-exl3/recipe/bench/test-toolcall.py
sm image env PORT=8002 SERVED_MODEL="DeepSeek V4.1 Flash" python3 -I /mnt/models/dsv41-flash-1214-exl3/recipe/bench/test-image.py
sm gsm5 env PORT=8002 SERVED_MODEL="DeepSeek V4.1 Flash" N_GSM=5 SKIP_HE=1 OUT=$O/smoke-gsm5.jsonl EVALDATA=$HOME/dsv41-evaldata python3 -I $HOME/src/deepseek-flash-v4.1-dual-rtx-6000/bench/quality_probe_sandboxed.py
kill "$px" 2>/dev/null
