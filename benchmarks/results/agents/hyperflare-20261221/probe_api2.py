#!/usr/bin/env python3
"""Session hyperflare-20261221 probe 2 (after P0): the request shapes P0 left open. Same output format as probe_api.py."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
from probe_api import summ, call, M, Q  # noqa: E402  (probe_api runs its checks on import: guarded below)
b = lambda **kw: {"model": M, "messages": Q, "max_tokens": 200, "temperature": 0, **kw}
summ("top-level thinking enabled only", b(thinking={"type": "enabled"}))
summ("top-level thinking disabled only", b(thinking={"type": "disabled"}))
summ("top-level think_style none (app_build, needles.py)", b(think_style="none"))
summ("unknown top-level field", b(foo_bar=1))
summ("ctk enable_thinking false", b(chat_template_kwargs={"enable_thinking": False}))
summ("ctk enable_thinking true + reasoning_effort high", b(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"}))
summ("ctk reasoning_effort high", b(chat_template_kwargs={"reasoning_effort": "high"}))
summ("top-level reasoning_effort high", b(reasoning_effort="high"))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
summ("tool call, reasoning_effort high, stream", {"model": M, "messages": [{"role": "user", "content": "What's the weather in Paris? Use the tool."}],
     "tools": tools, "max_tokens": 400, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
     "reasoning_effort": "high"}, stream=True)
msgs = [{"role": "user", "content": "Write a haiku about rivers."}]
for name, extra in (("tokenize reasoning_effort none", {"reasoning_effort": "none"}),
                    ("tokenize ctk enable_thinking false", {"chat_template_kwargs": {"enable_thinking": False}}),
                    ("tokenize no thinking field", {})):
    t = summ(name, {"model": M, "messages": msgs, "add_generation_prompt": True, **extra}, path="/tokenize")
    try:
        from six_streams import chat_ids, load_tokenizer
        import ww_env
        tok = load_tokenizer(Path(ww_env.model_file("tokenizer.json")))
        local = chat_ids(tok, msgs)
        print(json.dumps(dict(check=name + ": equals local thinking-off chat_ids", equal=t.get("tokens") == local,
                              local_tail=local[-6:], served_tail=(t.get("tokens") or [])[-6:], n_local=len(local), n_served=len(t.get("tokens") or []))), flush=True)
    except Exception as e:  # noqa: BLE001
        print(json.dumps(dict(check="tokenize local compare", error=repr(e))), flush=True)
