#!/usr/bin/env python3
"""Session hyperflare-tiers-20261221 (copied from session hyperflare-20261221): headline.json for the infographic: engine -> metric -> {value, unit}, from
cmp/three_way.json (suite rows), matrix-cmp.json (decode matrix), llmbench/llmbench.json (llm-inference-bench) and
quality.json (this session's quality phase plus the White Whale / vLLM values of the comparison reports).
Every value is a mean of the engine's runs as in the report (vLLM prefill-dominated rows: run V1).
Usage: python3 -I make_headline.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = json.loads((HERE / "cmp" / "three_way.json").read_text())
M = json.loads((HERE / "matrix-cmp.json").read_text())
L = json.loads((HERE / "llmbench" / "llmbench.json").read_text())
Q = json.loads((HERE / "quality.json").read_text())
ENG = {"hyperflare": "hyperflare", "white_whale": "white_whale", "vllm": "vllm"}

ROWS = {  # headline metric -> (three_way row, unit)
    "cold_prefill_60k": ("Cold prefill rate 60k (tok/s, mean of seed sets a and b)", "tok/s"),
    "cold_prefill_196k": ("Cold prefill rate 196k (tok/s)", "tok/s"),
    "cold_prefill_505k": ("Cold prefill rate 505k (tok/s)", "tok/s"),
    "cold_ttft_60k": ("Cold TTFT 60k (s)", "s"),
    "cold_ttft_196k": ("Cold TTFT 196k (s)", "s"),
    "cold_ttft_505k": ("Cold TTFT 505k (s)", "s"),
    "warm_repeat_ttft_60k": ("Warm exact-repeat TTFT 60k (s)", "s"),
    "warm_repeat_ttft_196k": ("Warm exact-repeat TTFT 196k (s)", "s"),
    "warm_repeat_ttft_505k": ("Warm exact-repeat TTFT 505k (s)", "s"),
    "six_client_404k_prime_last_first_token": ("Six-client 404k cold prime: last first token (s)", "s"),
    "decode_c1_404k": ("C1 404k coding decode, mean of waves 1-2 (tok/s)", "tok/s"),
    "decode_c6_404k": ("C6 404k coding decode, mean of waves 1-2 (tok/s)", "tok/s"),
    "edits_25k_c1": ("25.6k edits C1, measured wave (tok/s)", "tok/s"),
    "edits_25k_c6": ("25.6k edits C6, measured wave (tok/s)", "tok/s"),
    "edits_25k_c6_median_first_token": ("25.6k edits C6, measured wave, median first token (s)", "s"),
    "essays_400k_cold_prime": ("400k essays pass 1: cold prime of six ~401k (s)", "s"),
    "essays_400k_restore_six_cached": ("400k essays pass 2: restore six cached ~401k (s)", "s"),
    "planning_c1_t0": ("Planning C1, T = 0 (tok/s; Hyperflare samples at T = 1)", "tok/s"),
    "planning_c1_t1_seed1000": ("Planning C1, T = 1, seed base 1000 (tok/s)", "tok/s"),
    "planning_c3_t1_aggregate": ("Planning C3, T = 1, aggregate (tok/s)", "tok/s"),
    "agent_turns_tool_median_ttft": ("Agent turns: tool turns, median TTFT (s)", "s"),
    "agent_turns_user_median_ttft": ("Agent turns: user turns, median TTFT (s)", "s"),
    "needles_400k_hits": ("400k needles: hits of 5", "of 5"),
    "boot_to_serving": ("Boot to serving (s)", "s"),
}
out = {
    "caveat": ("Not a like-for-like weight comparison: Hyperflare runs Local Inference Lab's 2.65-bit TrellisMX core, "
               "White Whale and vLLM run Diffbot's 3-bit EXL3 pack of the same DeepSeek V4.1 Flash 1214 weights. "
               "Routed experts: 2.654 against 3.0 bits per weight (11.5 % fewer); per decoded token that is ~3–9 % fewer weight "
               "bytes, because the ~7.6 GiB of non-routed weights read per step are 8-bit in both (FP8 / MXFP8). "
               "Hyperflare's core also fixes sampling at temperature 1, so its 'T = 0' rows are sampled. White Whale "
               "and vLLM were not re-run (sessions cmp-20261221, cmp-20261220, decode-matrix-20261216)."),
    "engines": {
        "hyperflare": {"bpw": 2.65, "weights": "TrellisMX 2.654 bpw routed experts, MXFP8 rest", "runtime": "flare 0.7.5-lil-dcp",
                       "measured": "2026-12-21 (session hyperflare-tiers-20261221, runs H1 / H2, HM1 / HM2; KV cache tiers matched to White Whale production: --prefix-cache-memory 54G, --prefix-cache-disk 192G)"},
        "white_whale": {"bpw": 3.0, "weights": "EXL3 3 bpw routed experts, FP8 rest", "runtime": "white-whale:c346924 (v1.5.0)",
                        "measured": "2026-12-21 (session cmp-20261221)"},
        "vllm": {"bpw": 3.0, "weights": "EXL3 3 bpw routed experts, FP8 rest", "runtime": "vLLM nightly + recipe stack 7227aac",
                 "measured": "2026-12-20 suite (cmp-20261220), 2026-12-16 matrix (decode-matrix-20261216)"},
    },
    "metrics": {e: {} for e in ENG},
}
for key, (row, unit) in ROWS.items():
    r = T[row]
    for e in ENG:
        out["metrics"][e][key] = {"value": r[e]["mean"], "unit": unit}
    out["metrics"]["vllm"][key]["basis"] = r["vllm"]["basis"]
for cell, v in M.items():
    ctx, c = cell.split(":")
    for e in ENG:
        out["metrics"][e][f"matrix_{ctx}_{c.lower()}_aggregate"] = {"value": v[e], "unit": "tok/s"}
    out["metrics"]["hyperflare"][f"matrix_{ctx}_{c.lower()}_aggregate"]["valid_waves_per_run"] = v["hyperflare_valid_waves"]
for ctx, vals in L["prefill"].items():
    for e in ENG:
        out["metrics"][e][f"llmbench_prefill_{int(ctx) // 1024}k"] = {"value": vals.get(e), "unit": "tok/s"}
for key, vals in L["decode"].items():
    ctx, c = key.split(":")
    lab = "0k" if ctx == "0" else f"{int(ctx) // 1024}k"
    for e in ENG:
        out["metrics"][e][f"llmbench_decode_{lab}_c{c}"] = {"value": vals["aggregate_tok_s"].get(e), "unit": "tok/s"}
for e in ENG:
    g = L["gsm8k"].get(e)
    if g:
        out["metrics"][e]["llmbench_gsm8k_200"] = {"value": round(g["accuracy"] * 100, 1), "unit": "%"}
for e, qs in Q.items():
    for k, v in qs.items():
        out["metrics"][e][k] = v
(HERE / "headline.json").write_text(json.dumps(out, indent=1))
print("wrote headline.json:", {e: len(v) for e, v in out["metrics"].items()})
