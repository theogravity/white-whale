//! `GET /metrics` in the Prometheus text format (API.md "Prometheus format"), next to the JSON body
//! every existing consumer reads (`ww-top`, the harness, the tests).
//!
//! - **Choice per request** (`negotiate`): `?format=prometheus|json` wins; else an `Accept` header
//!   that names `text/plain` or `application/openmetrics-text` above `application/json` (what
//!   Prometheus scrapers send) gets this format; else (`*/*`, no header, a browser) the
//!   `WW_METRICS_FORMAT` default, `json` unless set.
//! - **Names:** engine-native `white_whale_*` families, then (first in the body, so a client that
//!   sniffs the first 2 KB for `vllm:` finds them) the vLLM names llm-inference-bench reads, as
//!   compatibility aliases of the same counters.
//! - Rendered from the same `Metrics` sample as the JSON body; nothing new is measured here.
use super::Metrics;
use std::fmt::Write as _;

/// The `/metrics` representation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Format {
    #[default]
    Json,
    Prometheus,
}
impl Format {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "json" => Some(Self::Json),
            "prometheus" => Some(Self::Prometheus),
            _ => None,
        }
    }
    fn code(self) -> u64 {
        match self {
            Self::Json => 0,
            Self::Prometheus => 1,
        }
    }
    fn from_code(code: u64) -> Self {
        if code == 1 {
            Self::Prometheus
        } else {
            Self::Json
        }
    }
}

/// `WW_METRICS_FORMAT`: `None` / empty = json; else `json` or `prometheus` exactly.
pub(crate) fn parse(v: Option<&str>) -> Result<Format, String> {
    match v {
        None | Some("") => Ok(Format::Json),
        Some(s) => Format::parse(s)
            .ok_or_else(|| format!("WW_METRICS_FORMAT must be empty, json or prometheus, got {s:?}")),
    }
}

/// The runtime-flag encoding (`runtime_flags::FLAGS`).
pub(crate) fn encode(v: Option<&str>) -> u64 {
    parse(v).unwrap_or_default().code()
}

fn boot() -> Format {
    static BOOT: std::sync::OnceLock<Format> = std::sync::OnceLock::new();
    // The boot check (`runtime_flags::FLAGS` `valid`) failed the boot on a bad value.
    *BOOT.get_or_init(|| parse(crate::env::var("WW_METRICS_FORMAT").ok().as_deref()).unwrap_or_default())
}

/// The default representation in effect: a runtime override wins over the boot environment.
/// Read once per `/metrics` request.
pub(crate) fn configured() -> Format {
    configured_in(&crate::runtime_flags::METRICS_FORMAT)
}
fn configured_in(cell: &crate::runtime_flags::Override) -> Format {
    cell.get().map_or_else(boot, Format::from_code)
}

/// The representation one request gets: `?format=` wins, then an `Accept` header that prefers one
/// of the two explicitly, then `default`. `Err` = an unknown `format` value (400).
pub(crate) fn negotiate(accept: Option<&str>, query: Option<&str>, default: Format) -> Result<Format, String> {
    if let Some(query) = query {
        for pair in query.split('&') {
            if let Some(value) = pair.strip_prefix("format=") {
                return Format::parse(value)
                    .ok_or_else(|| format!("format must be json or prometheus, got {value:?}"));
            }
        }
    }
    let Some(accept) = accept else { return Ok(default) };
    // The highest q each side names explicitly (wildcards name neither; q=0 refuses).
    let (mut json, mut text) = (0.0f32, 0.0f32);
    for range in accept.split(',') {
        let mut parts = range.split(';');
        let media = parts.next().unwrap_or("").trim().to_ascii_lowercase();
        let q = parts
            .filter_map(|p| p.trim().strip_prefix("q=").map(str::trim))
            .find_map(|q| q.parse::<f32>().ok())
            .unwrap_or(1.0);
        match media.as_str() {
            "application/json" => json = json.max(q),
            "text/plain" | "application/openmetrics-text" => text = text.max(q),
            _ => {}
        }
    }
    Ok(if text > 0.0 && text > json {
        Format::Prometheus
    } else if json > 0.0 {
        Format::Json
    } else {
        default
    })
}

/// The body's `Content-Type` (the text format 0.0.4, which Prometheus accepts for every `Accept` it
/// sends, OpenMetrics included).
pub(crate) const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// One exposition, family by family (`# HELP`, `# TYPE`, samples).
struct Out(String);
impl Out {
    fn family(&mut self, name: &str, kind: &str, help: &str) {
        let _ = writeln!(self.0, "# HELP {name} {help}");
        let _ = writeln!(self.0, "# TYPE {name} {kind}");
    }
    fn sample(&mut self, name: &str, labels: &[(&str, &str)], value: impl Into<Value>) {
        self.0.push_str(name);
        if !labels.is_empty() {
            self.0.push('{');
            for (i, (k, v)) in labels.iter().enumerate() {
                if i > 0 {
                    self.0.push(',');
                }
                let _ = write!(self.0, "{k}=\"{}\"", escape(v));
            }
            self.0.push('}');
        }
        let _ = writeln!(self.0, " {}", value.into());
    }
    /// `family` + one unlabelled sample.
    fn one(&mut self, name: &str, kind: &str, help: &str, value: impl Into<Value>) {
        self.family(name, kind, help);
        self.sample(name, &[], value);
    }
    /// A histogram with only the `+Inf` bucket (the engine keeps sums and counts, not bucket
    /// counts): valid exposition, and what clients that read `_sum` / `_count` need.
    fn inf_histogram(&mut self, name: &str, help: &str, sum: f64, count: u64) {
        self.family(name, "histogram", help);
        self.sample(&format!("{name}_bucket"), &[("le", "+Inf")], count);
        self.sample(&format!("{name}_sum"), &[], sum);
        self.sample(&format!("{name}_count"), &[], count);
    }
    /// A summary without quantiles (`_sum`, `_count`).
    fn summary(&mut self, name: &str, help: &str, sum: f64, count: u64) {
        self.family(name, "summary", help);
        self.sample(&format!("{name}_sum"), &[], sum);
        self.sample(&format!("{name}_count"), &[], count);
    }
}

/// A sample value: integers print exactly, floats in plain decimal (never NaN or infinite here).
enum Value {
    Int(u64),
    Float(f64),
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Self::Int(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Self::Int(v as u64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Self::Float(if v.is_finite() { v } else { 0.0 })
    }
}
impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
        }
    }
}

fn escape(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// The derived values both blocks share.
struct Derived {
    /// Requests resident in a slot (prefill, decode, draining).
    running: u64,
    /// Not resident: queued (waiting list + intake) plus swapped out (vLLM counts its preempted
    /// requests as waiting).
    waiting: u64,
    /// KV rows the resident sessions hold, and the slot capacity `WW_MAX_SEQS` x the window.
    kv_tokens: u64,
    kv_capacity: u64,
    rounds: u64,
}
impl Derived {
    fn of(m: &Metrics, window: usize) -> Self {
        Self {
            running: m.active as u64,
            waiting: m.queue.depth + m.swapped as u64,
            kv_tokens: m.processed_tokens as u64,
            kv_capacity: (m.max_seqs * window) as u64,
            rounds: m.spec.learned.rounds + m.spec.lookup.rounds,
        }
    }
    fn kv_usage(&self) -> f64 {
        if self.kv_capacity == 0 {
            0.0
        } else {
            (self.kv_tokens as f64 / self.kv_capacity as f64).min(1.0)
        }
    }
}

/// The exposition of one `/metrics` sample. `window`: the served context window (tokens).
pub(super) fn render(m: &Metrics, window: usize) -> String {
    let d = Derived::of(m, window);
    let mut o = Out(String::with_capacity(8192));
    vllm_aliases(&mut o, m, &d);
    native(&mut o, m, &d);
    o.0
}

/// The vLLM names llm-inference-bench reads (`metric_name`, `has_prefill_server_metrics`), with
/// vLLM's meaning, from White Whale's counters. First in the body: the tool detects the engine
/// from the first 2,000 bytes.
fn vllm_aliases(o: &mut Out, m: &Metrics, d: &Derived) {
    o.0.push_str(
        "# White Whale: the vllm:* families below are compatibility aliases of the white_whale_* \
         counters further down, for clients that read vLLM's names (API.md, Prometheus format).\n",
    );
    o.one("vllm:num_requests_running", "gauge", "Alias of white_whale_requests_running.", d.running);
    o.one(
        "vllm:num_requests_waiting",
        "gauge",
        "Requests not resident: white_whale_requests_waiting + white_whale_requests_swapped.",
        d.waiting,
    );
    o.one("vllm:kv_cache_usage_perc", "gauge", "Alias of white_whale_kv_usage_ratio (0-1).", d.kv_usage());
    o.one(
        "vllm:prompt_tokens_total",
        "counter",
        "Prompt tokens, computed plus restored from the prefix cache.",
        m.prompt_tokens + m.prefix_reused_tokens,
    );
    o.family(
        "vllm:prompt_tokens_by_source_total",
        "counter",
        "Prompt tokens by source: local_compute = prefilled, local_cache_hit = restored.",
    );
    o.sample("vllm:prompt_tokens_by_source_total", &[("source", "local_compute")], m.prompt_tokens);
    o.sample("vllm:prompt_tokens_by_source_total", &[("source", "local_cache_hit")], m.prefix_reused_tokens);
    o.one(
        "vllm:prompt_tokens_cached_total",
        "counter",
        "Prompt tokens restored from the prefix cache.",
        m.prefix_reused_tokens,
    );
    o.one("vllm:generation_tokens_total", "counter", "Alias of white_whale_generation_tokens_total.", m.generated_tokens);
    o.one(
        "vllm:request_success_total",
        "counter",
        "Alias of white_whale_requests_completed_total.",
        m.requests_completed,
    );
    o.inf_histogram(
        "vllm:request_prefill_time_seconds",
        "Admission to first token (white_whale_request_prefill_seconds).",
        m.prefill_ms_sum / 1e3,
        m.prefill_count,
    );
    o.inf_histogram(
        "vllm:time_to_first_token_seconds",
        "Arrival to first token (white_whale_time_to_first_token_seconds).",
        m.ttft_ms_sum / 1e3,
        m.ttft_count,
    );
    o.one("vllm:spec_decode_num_drafts_total", "counter", "Draft rounds, learned + lookup.", d.rounds);
    o.one(
        "vllm:spec_decode_num_draft_tokens_total",
        "counter",
        "Draft tokens proposed, learned + lookup.",
        m.draft_proposed,
    );
    o.one(
        "vllm:spec_decode_num_accepted_tokens_total",
        "counter",
        "Draft tokens accepted, learned + lookup.",
        m.draft_accepted,
    );
}

fn native(o: &mut Out, m: &Metrics, d: &Derived) {
    let version = m.build.version;
    let image = m.build.image_label.as_deref().unwrap_or("");
    o.family("white_whale_build_info", "gauge", "Engine build: version, revision, image label.");
    o.sample(
        "white_whale_build_info",
        &[("version", version), ("revision", &m.build.revision), ("image", image)],
        1u64,
    );
    o.one("white_whale_up", "gauge", "1 while GET /health answers 200, else 0.", u64::from(m.health.ok));
    o.one("white_whale_uptime_seconds", "gauge", "Seconds since the engine started serving.", m.uptime_s);
    o.one("white_whale_max_sequences", "gauge", "Resident request slots (WW_MAX_SEQS).", m.max_seqs);
    o.one("white_whale_requests_running", "gauge", "Requests resident in a slot (prefill, decode).", d.running);
    o.one("white_whale_requests_prefilling", "gauge", "Resident requests still in their prompt.", m.prefilling);
    o.one("white_whale_requests_waiting", "gauge", "Requests queued for admission.", m.queue.depth);
    o.one("white_whale_requests_swapped", "gauge", "Requests suspended to the swap tier.", m.swapped);
    o.one("white_whale_requests_started_total", "counter", "Requests admitted.", m.requests_started);
    o.one(
        "white_whale_requests_completed_total",
        "counter",
        "Requests answered without an error.",
        m.requests_completed,
    );
    o.one(
        "white_whale_requests_cancelled_total",
        "counter",
        "Requests whose client went away.",
        m.requests_cancelled,
    );
    o.one("white_whale_request_errors_total", "counter", "Error responses of requests.", m.request_errors.total);
    o.family("white_whale_http_responses_total", "counter", "HTTP error responses by status class.");
    o.sample("white_whale_http_responses_total", &[("class", "4xx")], m.errors.http_4xx);
    o.sample("white_whale_http_responses_total", &[("class", "5xx")], m.errors.http_5xx);
    o.one(
        "white_whale_generation_tokens_total",
        "counter",
        "Output tokens committed, thinking included (end-of-sequence counted as in usage).",
        m.generated_tokens,
    );
    o.one(
        "white_whale_reasoning_tokens_total",
        "counter",
        "Output tokens inside thinking segments.",
        m.reasoning_tokens,
    );
    o.family("white_whale_prompt_tokens_total", "counter", "Prompt tokens: computed (prefilled) or cached (restored).");
    o.sample("white_whale_prompt_tokens_total", &[("source", "computed")], m.prompt_tokens);
    o.sample("white_whale_prompt_tokens_total", &[("source", "cached")], m.prefix_reused_tokens);
    o.one(
        "white_whale_kv_tokens",
        "gauge",
        "KV rows held by the resident requests (prompt and output).",
        d.kv_tokens,
    );
    o.one(
        "white_whale_kv_capacity_tokens",
        "gauge",
        "Resident slots x the context window.",
        d.kv_capacity,
    );
    o.one(
        "white_whale_kv_usage_ratio",
        "gauge",
        "white_whale_kv_tokens / white_whale_kv_capacity_tokens.",
        d.kv_usage(),
    );
    o.summary(
        "white_whale_time_to_first_token_seconds",
        "Arrival (headers received) to the first output token.",
        m.ttft_ms_sum / 1e3,
        m.ttft_count,
    );
    o.summary(
        "white_whale_request_prefill_seconds",
        "Admission (prefix restore included) to the first output token.",
        m.prefill_ms_sum / 1e3,
        m.prefill_count,
    );
    for (name, help, pick) in [
        ("white_whale_spec_draft_tokens_total", "Draft tokens proposed, by source.", 0),
        ("white_whale_spec_accepted_tokens_total", "Draft tokens accepted, by source.", 1),
        ("white_whale_spec_rounds_total", "Draft rounds, by source.", 2),
    ] {
        o.family(name, "counter", help);
        for (source, c) in [("learned", &m.spec.learned), ("lookup", &m.spec.lookup)] {
            let v = [c.proposed, c.accepted, c.rounds][pick];
            o.sample(name, &[("source", source)], v);
        }
    }
    let e = &m.expert_cache;
    o.one("white_whale_expert_cache_hits_total", "counter", "Expert cache full-slot hits.", e.hits);
    o.one("white_whale_expert_cache_misses_total", "counter", "Expert cache full-slot misses.", e.misses);
    o.one("white_whale_expert_cache_evictions_total", "counter", "Expert cache slots evicted.", e.evictions);
    o.one("white_whale_expert_cache_resident_experts", "gauge", "Resident full-slot equivalents.", e.resident_experts);
    o.one("white_whale_expert_cache_capacity_experts", "gauge", "The cache budget in full slots.", e.capacity);
    let usage = if e.capacity == 0 { 0.0 } else { e.resident_experts as f64 / e.capacity as f64 };
    o.one("white_whale_expert_cache_usage_ratio", "gauge", "Resident / capacity (above 1 when grown).", usage);
    let t = &m.prefix_tier;
    o.one("white_whale_prefix_tier_ram_bytes", "gauge", "Prefix tier RAM bytes.", t.ram_bytes);
    o.one("white_whale_prefix_tier_ram_capacity_bytes", "gauge", "WW_PREFIX_RAM_MIB in bytes.", t.ram_capacity);
    o.one("white_whale_prefix_tier_disk_bytes", "gauge", "Prefix tier snapshot files.", t.disk_bytes);
    o.one("white_whale_prefix_tier_disk_capacity_bytes", "gauge", "WW_PREFIX_DISK_MIB in bytes.", t.disk_capacity);
    o.one("white_whale_prefix_tier_restores_total", "counter", "Snapshots restored at admission.", t.restores);
    o.one("white_whale_prefix_tier_restore_tokens_total", "counter", "Prompt tokens they covered.", t.restore_tokens);
    o.one("white_whale_prefix_tier_stores_total", "counter", "Snapshot entries saved.", t.stores);
    if !m.gpu.is_empty() {
        o.family("white_whale_gpu_memory_used_bytes", "gauge", "Device memory in use (cudaMemGetInfo).");
        for g in &m.gpu {
            o.sample("white_whale_gpu_memory_used_bytes", &[("gpu", &g.index.to_string())], g.mem_used);
        }
        o.family("white_whale_gpu_memory_total_bytes", "gauge", "Device memory.");
        for g in &m.gpu {
            o.sample("white_whale_gpu_memory_total_bytes", &[("gpu", &g.index.to_string())], g.mem_total);
        }
    }
    o.one(
        "white_whale_runtime_flags_generation",
        "gauge",
        "Runtime flag changes applied (0 = boot values).",
        m.runtime_flags_generation,
    );
}

#[cfg(test)]
pub(super) mod tests;
