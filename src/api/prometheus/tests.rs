use super::*;

const SCRAPER: &str = "application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.4,*/*;q=0.1";

#[test]
fn negotiate_keeps_json_unless_the_request_prefers_the_text_format() {
    use Format::{Json, Prometheus};
    for (accept, query, default, want) in [
        // Every existing consumer: no header, curl / httpx / reqwest `*/*`, explicit JSON, a browser.
        (None, None, Json, Json),
        (Some("*/*"), None, Json, Json),
        (Some("application/json"), None, Json, Json),
        (Some("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"), None, Json, Json),
        // Prometheus scrapers and explicit text.
        (Some(SCRAPER), None, Json, Prometheus),
        (Some("text/plain"), None, Json, Prometheus),
        (Some("text/plain; version=0.0.4"), None, Json, Prometheus),
        (Some("application/openmetrics-text; version=1.0.0"), None, Json, Prometheus),
        (Some("Text/Plain"), None, Json, Prometheus),
        // JSON named at least as high wins; q=0 refuses.
        (Some("application/json, text/plain"), None, Json, Json),
        (Some("application/json;q=0.5, text/plain;q=0.9"), None, Json, Prometheus),
        (Some("text/plain;q=0"), None, Json, Json),
        // WW_METRICS_FORMAT=prometheus: what a request that names neither gets.
        (None, None, Prometheus, Prometheus),
        (Some("*/*"), None, Prometheus, Prometheus),
        (Some("application/json"), None, Prometheus, Json),
        // The query wins over everything.
        (Some(SCRAPER), Some("format=json"), Prometheus, Json),
        (Some("application/json"), Some("a=1&format=prometheus"), Json, Prometheus),
        (None, Some("other=1"), Json, Json),
    ] {
        assert_eq!(negotiate(accept, query, default), Ok(want), "{accept:?} {query:?} {default:?}");
    }
    assert!(negotiate(None, Some("format=xml"), Format::Json).unwrap_err().contains("json or prometheus"));
}

#[test]
fn the_flag_parses_strictly_and_a_runtime_value_wins() {
    assert_eq!(parse(None), Ok(Format::Json));
    assert_eq!(parse(Some("")), Ok(Format::Json));
    assert_eq!(parse(Some("json")), Ok(Format::Json));
    assert_eq!(parse(Some("prometheus")), Ok(Format::Prometheus));
    for bad in ["Prometheus", "text", "1", " json"] {
        assert!(parse(Some(bad)).is_err(), "{bad}");
    }
    assert_eq!((encode(None), encode(Some("json")), encode(Some("prometheus"))), (0, 0, 1));
    // A test-owned cell, never the process-wide one (every `/metrics` test reads that).
    let cell = crate::runtime_flags::Override::new();
    assert_eq!(configured_in(&cell), boot());
    cell.set(Some(encode(Some("prometheus"))));
    assert_eq!(configured_in(&cell), Format::Prometheus);
    cell.set(Some(encode(Some("json"))));
    assert_eq!(configured_in(&cell), Format::Json);
}

/// One sample line: (name, labels, value).
pub(crate) type Line = (String, Vec<(String, String)>, f64);

/// A strict reader of the text format 0.0.4 as this module writes it: every sample belongs to a
/// family declared by `# HELP` and `# TYPE` before it (histogram / summary samples by their
/// suffix), names and label names are valid, values parse, no series repeats.
pub(crate) fn parse_exposition(text: &str) -> Vec<Line> {
    let valid_name = |n: &str| {
        let mut c = n.chars();
        c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_' || f == ':')
            && c.all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ':')
    };
    let mut types: std::collections::HashMap<String, String> = Default::default();
    let mut helped: std::collections::HashSet<String> = Default::default();
    let mut seen: std::collections::HashSet<String> = Default::default();
    let mut out = vec![];
    assert!(text.ends_with('\n'), "the exposition ends with a newline");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split(' ').next().unwrap();
            assert!(valid_name(name), "{line}");
            assert!(helped.insert(name.into()), "HELP twice: {line}");
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let mut parts = rest.split(' ');
            let (name, kind) = (parts.next().unwrap(), parts.next().unwrap());
            assert!(["counter", "gauge", "histogram", "summary", "untyped"].contains(&kind), "{line}");
            assert!(types.insert(name.into(), kind.into()).is_none(), "TYPE twice: {line}");
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let (series, value) = line.rsplit_once(' ').unwrap_or_else(|| panic!("no value: {line}"));
        let value: f64 = value.parse().unwrap_or_else(|_| panic!("bad value: {line}"));
        assert!(value.is_finite(), "{line}");
        let (name, labels) = match series.split_once('{') {
            Some((n, rest)) => {
                let body = rest.strip_suffix('}').unwrap_or_else(|| panic!("unclosed labels: {line}"));
                let labels: Vec<(String, String)> = body
                    .split(',')
                    .map(|kv| {
                        let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("bad label: {line}"));
                        assert!(valid_name(k) && !k.contains(':'), "{line}");
                        let v = v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).expect("quoted value");
                        (k.to_string(), v.to_string())
                    })
                    .collect();
                (n, labels)
            }
            None => (series, vec![]),
        };
        assert!(valid_name(name), "{line}");
        let family = ["_bucket", "_sum", "_count"]
            .iter()
            .filter_map(|s| name.strip_suffix(s))
            .find(|base| matches!(types.get(*base).map(String::as_str), Some("histogram" | "summary")))
            .unwrap_or(name);
        assert!(types.contains_key(family) && helped.contains(family), "sample before its family: {line}");
        assert!(seen.insert(series.to_string()), "series twice: {line}");
        out.push((name.to_string(), labels, value));
    }
    out
}

/// The value of `name` with every label in `labels`.
pub(crate) fn value(lines: &[Line], name: &str, labels: &[(&str, &str)]) -> Option<f64> {
    lines
        .iter()
        .find(|(n, l, _)| n == name && labels.iter().all(|(k, v)| l.iter().any(|(a, b)| a == k && b == v)))
        .map(|l| l.2)
}

fn sample() -> Metrics {
    let mut m = Metrics {
        max_seqs: 6,
        active: 3,
        prefilling: 1,
        swapped: 1,
        processed_tokens: 300_000,
        requests_started: 12,
        requests_completed: 9,
        requests_cancelled: 1,
        generated_tokens: 54_321,
        reasoning_tokens: 40_000,
        prompt_tokens: 200_000,
        prefix_reused_tokens: 150_000,
        draft_proposed: 900,
        draft_accepted: 600,
        ttft_ms_sum: 2500.0,
        ttft_count: 10,
        prefill_ms_sum: 2000.0,
        prefill_count: 10,
        uptime_s: 42.5,
        ..Default::default()
    };
    m.queue.depth = 2;
    m.spec.learned = crate::model::SourceCounts { proposed: 800, accepted: 550, rounds: 400 };
    m.spec.lookup = crate::model::SourceCounts { proposed: 100, accepted: 50, rounds: 10 };
    m.build = live::Build { engine: "White Whale", version: "1.5.0", revision: "abc\"d".into(), image_label: None };
    m.health = live::Health { status: 200, ok: true, reason: None };
    m.gpu = vec![live::Gpu { index: 0, mem_used: 5, mem_total: 10 }, live::Gpu { index: 1, mem_used: 6, mem_total: 10 }];
    m
}
use super::super::live;

#[test]
fn the_exposition_parses_and_carries_the_counters() {
    let m = sample();
    let text = render(&m, 524_288);
    let lines = parse_exposition(&text);
    let v = |name: &str, labels: &[(&str, &str)]| value(&lines, name, labels).unwrap_or_else(|| panic!("{name}"));
    // Native names.
    assert_eq!(v("white_whale_generation_tokens_total", &[]), 54_321.0);
    assert_eq!(v("white_whale_prompt_tokens_total", &[("source", "computed")]), 200_000.0);
    assert_eq!(v("white_whale_prompt_tokens_total", &[("source", "cached")]), 150_000.0);
    assert_eq!(v("white_whale_requests_running", &[]), 3.0);
    assert_eq!(v("white_whale_requests_waiting", &[]), 2.0);
    assert_eq!(v("white_whale_requests_swapped", &[]), 1.0);
    assert_eq!(v("white_whale_kv_capacity_tokens", &[]), 6.0 * 524_288.0);
    assert_eq!(v("white_whale_spec_rounds_total", &[("source", "learned")]), 400.0);
    assert_eq!(v("white_whale_spec_accepted_tokens_total", &[("source", "lookup")]), 50.0);
    assert_eq!(v("white_whale_request_prefill_seconds_sum", &[]), 2.0);
    assert_eq!(v("white_whale_time_to_first_token_seconds_count", &[]), 10.0);
    assert_eq!(v("white_whale_gpu_memory_used_bytes", &[("gpu", "1")]), 6.0);
    assert_eq!(v("white_whale_build_info", &[("version", "1.5.0"), ("revision", "abc\\\"d")]), 1.0);
    // The vLLM aliases.
    assert_eq!(v("vllm:num_requests_running", &[]), 3.0);
    assert_eq!(v("vllm:num_requests_waiting", &[]), 3.0, "queued + swapped");
    assert_eq!(v("vllm:generation_tokens_total", &[]), 54_321.0);
    assert_eq!(v("vllm:prompt_tokens_total", &[]), 350_000.0);
    assert_eq!(v("vllm:prompt_tokens_by_source_total", &[("source", "local_compute")]), 200_000.0);
    assert_eq!(v("vllm:request_success_total", &[]), 9.0);
    assert_eq!(v("vllm:request_prefill_time_seconds_count", &[]), 10.0);
    assert_eq!(v("vllm:request_prefill_time_seconds_bucket", &[("le", "+Inf")]), 10.0);
    assert_eq!(v("vllm:spec_decode_num_drafts_total", &[]), 410.0);
    assert_eq!(v("vllm:spec_decode_num_draft_tokens_total", &[]), 900.0);
    assert_eq!(v("vllm:spec_decode_num_accepted_tokens_total", &[]), 600.0);
    let usage = v("vllm:kv_cache_usage_perc", &[]);
    assert!((usage - 300_000.0 / (6.0 * 524_288.0)).abs() < 1e-12);
    assert_eq!(usage, v("white_whale_kv_usage_ratio", &[]));
}

/// What llm-inference-bench (commit 13ffdf582ef2) needs to treat the server as vLLM with metrics:
/// `vllm:` in the first 2,000 bytes, and every series it reads matched by its `METRIC_RE`
/// (`^((?:(?:sglang|vllm):|flare_)\w+)(?:\{([^}]*)\})?\s+([\d.eE+-]+)`).
#[test]
fn llm_inference_bench_finds_the_vllm_names() {
    let text = render(&sample(), 524_288);
    assert!(text[..2000].contains("vllm:"), "detection reads the first 2,000 bytes");
    let tool_re = |line: &str| -> Option<(String, f64)> {
        let name_len = line.strip_prefix("vllm:")?.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))? + 5;
        let rest = &line[name_len..];
        let rest = match rest.strip_prefix('{') {
            Some(r) => &r[r.find('}')? + 1..],
            None => rest,
        };
        let value = rest.trim_start();
        (value.len() < rest.len() && !value.is_empty() && value.chars().all(|c| c.is_ascii_digit() || ".eE+-".contains(c)))
            .then(|| (line[..name_len].to_string(), value.parse().unwrap()))
    };
    let found: std::collections::HashSet<String> = text.lines().filter_map(tool_re).map(|(n, _)| n).collect();
    for name in [
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "vllm:kv_cache_usage_perc",
        "vllm:generation_tokens_total",
        "vllm:prompt_tokens_total",
        "vllm:prompt_tokens_by_source_total",
        "vllm:prompt_tokens_cached_total",
        "vllm:request_success_total",
        "vllm:request_prefill_time_seconds_sum",
        "vllm:request_prefill_time_seconds_count",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ] {
        assert!(found.contains(name), "{name} not readable by the tool");
    }
}

/// An idle engine renders zeros (no division by zero, no NaN).
#[test]
fn an_idle_engine_renders_zeros() {
    let lines = parse_exposition(&render(&Metrics::default(), 0));
    assert_eq!(value(&lines, "vllm:kv_cache_usage_perc", &[]), Some(0.0));
    assert_eq!(value(&lines, "white_whale_expert_cache_usage_ratio", &[]), Some(0.0));
    assert_eq!(value(&lines, "white_whale_up", &[]), Some(1.0), "the default health is up");
    assert!(value(&lines, "white_whale_gpu_memory_used_bytes", &[]).is_none(), "no device, no family");
}
