//! Image content blocks to preprocessed images: the block shapes of the three wires, the image
//! sources and their policy, the limits, and the expansion of each placeholder into its span
//! (design note §2b, §3 "Remote URLs" / "Limits", §5 steps 1–2, §7).
//!
//! | Block | Source |
//! |---|---|
//! | OpenAI `image_url` | `image_url.url` or `image_url` as a string (`detail` ignored) |
//! | Responses `input_image` | `image_url` (a string or `{url}`); `file_id` is refused |
//! | Anthropic `image` | `source.type` `base64` (`source.data`) or `url` (`source.url`) |
//!
//! | URL | Accepted when |
//! |---|---|
//! | `data:<type>;base64,<payload>` | always (base64 only, as the reference) |
//! | `http://`, `https://` | `WW_IMAGE_URL_FETCH=1` (default) and the host is in `WW_IMAGE_URL_DOMAINS` (empty = any; every redirect hop is checked too) |
//! | `file://` | the resolved path is under `WW_IMAGE_LOCAL_PATH` (unset = refused) |

use super::decode::{dimensions, preprocess, DEFAULT_MAX_PIXELS};
use super::plan::{plan, ImagePlan, Preprocessed, IMAGE_TOKEN_ID};
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use rayon::prelude::*;
use serde_json::Value;
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// vLLM's default limit for an unset modality: images per prompt.
pub const DEFAULT_MAX_PER_REQUEST: usize = 999;
/// `VLLM_IMAGE_FETCH_TIMEOUT`.
pub const DEFAULT_FETCH_TIMEOUT_S: u64 = 5;
/// URL fetches of one request that run at once.
const FETCH_THREADS: usize = 8;

/// The image intake settings (boot-only, read with the server config).
#[derive(Clone, Debug)]
pub struct Policy {
    /// `WW_VISION` (default 1): 0 keeps the text-only placeholder for image blocks.
    pub enabled: bool,
    /// `WW_IMAGE_URL_FETCH` (default 1): fetch `http(s)` image URLs.
    pub url_fetch: bool,
    /// `WW_IMAGE_URL_DOMAINS`: the hosts `http(s)` images may come from, lower case; empty = any.
    pub url_domains: Vec<String>,
    /// `WW_IMAGE_FETCH_TIMEOUT_S` (default 5): connect, redirects and body together.
    pub fetch_timeout: Duration,
    /// `WW_IMAGE_LOCAL_PATH`: the directory `file://` images must resolve under (canonical); None =
    /// `file://` refused.
    pub local_path: Option<PathBuf>,
    /// `WW_IMAGE_MAX_PER_REQUEST` (default 999).
    pub max_per_request: usize,
    /// `WW_IMAGE_MAX_PIXELS` (default 178,956,970): checked from the header, before decoding.
    pub max_pixels: u64,
    /// `WW_IMAGE_MAX_MIB` in bytes; None = no cap on the raw bytes (default).
    pub max_bytes: Option<u64>,
    /// `WW_IMAGE_URL_INSECURE_TLS` (default 0): `https` image fetches accept invalid certificates
    /// (self-signed, expired, another host's). Plain `http` is unaffected.
    pub insecure_tls: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            enabled: true,
            url_fetch: true,
            url_domains: vec![],
            fetch_timeout: Duration::from_secs(DEFAULT_FETCH_TIMEOUT_S),
            local_path: None,
            max_per_request: DEFAULT_MAX_PER_REQUEST,
            max_pixels: DEFAULT_MAX_PIXELS,
            max_bytes: None,
            insecure_tls: false,
        }
    }
}

impl Policy {
    /// The settings from the environment (the boot check has validated every integer and switch).
    pub fn from_env() -> Result<Self> {
        let local_path = match crate::env::flag("WW_IMAGE_LOCAL_PATH").filter(|p| !p.trim().is_empty()) {
            None => None,
            Some(p) => Some(
                std::fs::canonicalize(p.trim())
                    .ok()
                    .filter(|c| c.is_dir())
                    .with_context(|| format!("WW_IMAGE_LOCAL_PATH={p:?} is not an existing directory"))?,
            ),
        };
        let insecure_tls = crate::env::bool01_or("WW_IMAGE_URL_INSECURE_TLS", false);
        if insecure_tls {
            eprintln!("warning: image URL fetch accepts invalid TLS certificates (WW_IMAGE_URL_INSECURE_TLS=1)");
        }
        Ok(Self {
            insecure_tls,
            enabled: crate::env::bool01_or("WW_VISION", true),
            url_fetch: crate::env::bool01_or("WW_IMAGE_URL_FETCH", true),
            url_domains: parse_domains(&crate::env::flag("WW_IMAGE_URL_DOMAINS").unwrap_or_default()),
            fetch_timeout: Duration::from_secs(crate::env::int_or("WW_IMAGE_FETCH_TIMEOUT_S", DEFAULT_FETCH_TIMEOUT_S)),
            local_path,
            max_per_request: crate::env::int_or("WW_IMAGE_MAX_PER_REQUEST", DEFAULT_MAX_PER_REQUEST as u64) as usize,
            max_pixels: crate::env::int_or("WW_IMAGE_MAX_PIXELS", DEFAULT_MAX_PIXELS),
            max_bytes: crate::env::int_opt("WW_IMAGE_MAX_MIB").filter(|m| *m > 0).map(|m| m << 20),
        })
    }
}

/// `WW_IMAGE_URL_DOMAINS`: comma-separated host names, compared exactly and case-insensitively.
pub fn parse_domains(raw: &str) -> Vec<String> {
    raw.split(',').map(|d| d.trim().to_ascii_lowercase()).filter(|d| !d.is_empty()).collect()
}

/// An image the policy refuses (`/metrics` `vision.url_refused`).
#[derive(Debug)]
pub struct Refused(pub String);
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Refused {}

fn refused(msg: impl Into<String>) -> anyhow::Error {
    Refused(msg.into()).into()
}

/// Where an image block's bytes are: inline base64 or a URL.
#[derive(Debug, PartialEq)]
enum Source<'a> {
    Base64(&'a str),
    Url(&'a str),
}

/// A URL given as a string or as `{url}`.
fn url_of(v: &Value) -> Option<&str> {
    v.as_str().or_else(|| v["url"].as_str())
}

/// The source of an image block of any wire (module table).
fn source(block: &Value) -> Result<Source<'_>> {
    match block["type"].as_str() {
        Some("image_url") => match url_of(&block["image_url"]) {
            Some(url) if !url.is_empty() => Ok(Source::Url(url)),
            _ => bail!("the image_url block has no url"),
        },
        Some("input_image") => {
            if block.get("file_id").is_some_and(|f| !f.is_null()) {
                return Err(refused("input_image file_id is not supported: this server stores no files; send image_url"));
            }
            match url_of(&block["image_url"]) {
                Some(url) if !url.is_empty() => Ok(Source::Url(url)),
                _ => bail!("the input_image block has no image_url"),
            }
        }
        Some("image") => {
            let source = &block["source"];
            match source["type"].as_str() {
                Some("base64") => Ok(Source::Base64(source["data"].as_str().context("image source.data must be a base64 string")?)),
                Some("url") => match source["url"].as_str() {
                    Some(url) if !url.is_empty() => Ok(Source::Url(url)),
                    _ => bail!("the image source has no url"),
                },
                Some("file") => Err(refused("image source type file is not supported: this server stores no files")),
                // The reference also takes a bare `source.data` / `source.url`.
                None if source["data"].is_string() => Ok(Source::Base64(source["data"].as_str().unwrap())),
                None if source["url"].is_string() => Ok(Source::Url(source["url"].as_str().unwrap())),
                Some(other) => bail!("unsupported image source type {other}"),
                None => bail!("the image block does not contain a valid source"),
            }
        }
        other => bail!("not an image block: {}", other.unwrap_or("(no type)")),
    }
}

/// Base64 with or without padding; ASCII whitespace (line breaks some clients insert) is ignored.
fn base64_bytes(payload: &str) -> Result<Vec<u8>> {
    const ENGINE: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new()
            .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
    );
    let compact: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    ENGINE.decode(compact.as_bytes()).map_err(|e| anyhow!("invalid base64 image data: {e}"))
}

fn check_size(len: u64, policy: &Policy) -> Result<()> {
    if let Some(max) = policy.max_bytes {
        if len > max {
            bail!("the image is {len} bytes, over the limit of {} MiB (WW_IMAGE_MAX_MIB)", max >> 20);
        }
    }
    Ok(())
}

/// The raw bytes of an image block, through the URL policy (module table).
pub fn load(block: &Value, policy: &Policy) -> Result<Vec<u8>> {
    let bytes = match source(block)? {
        Source::Base64(data) => base64_bytes(data)?,
        Source::Url(url) => {
            let scheme = url.split_once(':').map(|(s, _)| s.to_ascii_lowercase()).unwrap_or_default();
            match scheme.as_str() {
                "data" => {
                    let (header, payload) = url.split_once(',').context("malformed data URL (no comma)")?;
                    if !header.contains(";base64") {
                        bail!("unsupported data URL encoding: {header} (only base64 data URLs are accepted)");
                    }
                    base64_bytes(payload)?
                }
                "http" | "https" => fetch(url, policy)?,
                "file" => read_local(url, policy)?,
                _ => {
                    return Err(refused(format!(
                        "unsupported image URL {}: send a data: URL, an http(s) URL or a file:// URL under \
                         WW_IMAGE_LOCAL_PATH",
                        truncate(url)
                    )))
                }
            }
        }
    };
    check_size(bytes.len() as u64, policy)?;
    Ok(bytes)
}

fn truncate(url: &str) -> String {
    let end = url.char_indices().nth(80).map_or(url.len(), |(i, _)| i);
    if end < url.len() {
        format!("{}...", &url[..end])
    } else {
        url.into()
    }
}

fn host_allowed(domains: &[String], url: &reqwest::Url) -> bool {
    domains.is_empty() || url.host_str().is_some_and(|h| domains.iter().any(|d| d.eq_ignore_ascii_case(h)))
}

/// The fetch client's settings from the policy: the timeout and, with `WW_IMAGE_URL_INSECURE_TLS=1`,
/// no certificate or host-name verification.
fn client_builder(policy: &Policy) -> reqwest::blocking::ClientBuilder {
    reqwest::blocking::Client::builder()
        .timeout(policy.fetch_timeout)
        .danger_accept_invalid_certs(policy.insecure_tls)
        .danger_accept_invalid_hostnames(policy.insecure_tls)
}

/// `http(s)`: fetched with redirects followed (each hop checked against the domain list), within
/// `WW_IMAGE_FETCH_TIMEOUT_S`, the body capped by `WW_IMAGE_MAX_MIB` when set.
fn fetch(url: &str, policy: &Policy) -> Result<Vec<u8>> {
    if !policy.url_fetch {
        return Err(refused("http(s) image URLs are refused on this server (WW_IMAGE_URL_FETCH=0); send a data: URL"));
    }
    let parsed = reqwest::Url::parse(url).with_context(|| format!("invalid image URL {}", truncate(url)))?;
    if !host_allowed(&policy.url_domains, &parsed) {
        return Err(refused(format!(
            "image host {} is not allowed (WW_IMAGE_URL_DOMAINS)",
            parsed.host_str().unwrap_or("(none)")
        )));
    }
    let domains = policy.url_domains.clone();
    let hop_refused = Arc::new(AtomicBool::new(false));
    let flag = hop_refused.clone();
    let client = client_builder(policy)
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 10 {
                attempt.error("too many redirects")
            } else if !host_allowed(&domains, attempt.url()) {
                flag.store(true, Ordering::Relaxed);
                let host = attempt.url().host_str().unwrap_or("(none)").to_owned();
                attempt.error(format!("redirect to image host {host} is not allowed (WW_IMAGE_URL_DOMAINS)"))
            } else {
                attempt.follow()
            }
        }))
        .build()
        .context("cannot build the HTTP client")?;
    let response = client.get(parsed).send();
    let mut response = match response {
        Ok(r) => r,
        Err(e) if hop_refused.load(Ordering::Relaxed) => return Err(refused(format!("{:#}", anyhow!(e)))),
        Err(e) if e.is_timeout() => {
            bail!("fetching the image timed out after {} s (WW_IMAGE_FETCH_TIMEOUT_S)", policy.fetch_timeout.as_secs())
        }
        Err(e) => return Err(anyhow!(e).context("cannot fetch the image")),
    };
    let status = response.status();
    if !status.is_success() {
        bail!("fetching the image answered HTTP {status}");
    }
    if let (Some(len), Some(_)) = (response.content_length(), policy.max_bytes) {
        check_size(len, policy)?;
    }
    let mut bytes = vec![];
    let read = match policy.max_bytes {
        Some(max) => (&mut response).take(max + 1).read_to_end(&mut bytes),
        None => response.read_to_end(&mut bytes),
    };
    read.map_err(|e| {
        if e.kind() == std::io::ErrorKind::TimedOut || e.to_string().contains("timed out") {
            anyhow!("fetching the image timed out after {} s (WW_IMAGE_FETCH_TIMEOUT_S)", policy.fetch_timeout.as_secs())
        } else {
            anyhow!(e).context("cannot read the image response")
        }
    })?;
    Ok(bytes)
}

/// `file://`: only a path that resolves (symbolic links followed) under `WW_IMAGE_LOCAL_PATH`.
fn read_local(url: &str, policy: &Policy) -> Result<Vec<u8>> {
    let Some(root) = &policy.local_path else {
        return Err(refused("file:// image URLs are refused on this server (WW_IMAGE_LOCAL_PATH is unset)"));
    };
    let path = reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.to_file_path().ok())
        .with_context(|| format!("invalid file URL {}", truncate(url)))?;
    let resolved = std::fs::canonicalize(&path).ok();
    match resolved {
        Some(p) if p.starts_with(root) && p.is_file() => {
            check_size(std::fs::metadata(&p)?.len(), policy)?;
            std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))
        }
        _ => Err(refused(format!("file {} is not a readable file under WW_IMAGE_LOCAL_PATH", path.display()))),
    }
}

/// One image of a request, ready for the session: the span its placeholder expands into.
#[derive(Clone)]
pub struct ImageSpan {
    /// First prompt position of the span (`IMAGE_START`).
    pub start: usize,
    /// Positions (`plan.tokens()`).
    pub len: usize,
    pub plan: ImagePlan,
    /// SHA-256 of the raw image bytes (the prefix key mixes it in, design note §3).
    #[allow(dead_code)] // read by the model path (vision phase V3)
    pub digest: [u8; 32],
    #[allow(dead_code)] // read by the model path (vision phase V3)
    pub source: Arc<ImageSource>,
}

/// One image's bytes with its plan and digest; the pixels are decoded lazily, at most once
/// (design note §5 amendment: a resent history must not decode images whose KV the prefix tier
/// already holds). The model path calls `prefetch` at admission for spans the restore does not
/// cover and `preprocessed` when a chunk embeds the span.
pub struct ImageSource {
    pub bytes: Vec<u8>,
    pub plan: ImagePlan,
    /// SHA-256 of `bytes`.
    pub digest: [u8; 32],
    /// `WW_IMAGE_MAX_PIXELS` at intake.
    pub max_pixels: u64,
    cell: std::sync::OnceLock<Result<Preprocessed, String>>,
    prefetching: AtomicBool,
}

impl ImageSource {
    /// From the raw bytes: header-only size, plan and digest (no pixel decode).
    pub fn new(bytes: Vec<u8>, max_pixels: u64) -> Result<Self> {
        let (w, h) = dimensions(&bytes, max_pixels)?;
        let plan = plan(w, h)?;
        let digest = <sha2::Sha256 as sha2::Digest>::digest(&bytes).into();
        Ok(Self { bytes, plan, digest, max_pixels, cell: Default::default(), prefetching: AtomicBool::new(false) })
    }

    /// The decoded patches: decoded on the first call (concurrent callers wait for that one
    /// decode), cached afterwards, the error included.
    pub fn preprocessed(&self) -> Result<&Preprocessed> {
        self.cell
            .get_or_init(|| {
                let started = Instant::now();
                let out = preprocess(&self.bytes, self.max_pixels).map_err(|e| format!("{e:#}"));
                stats::decoded(started.elapsed());
                if out.is_err() {
                    stats::failed(false);
                }
                out
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    /// Start the decode on the rayon pool unless it has started or finished (idempotent).
    #[allow(dead_code)] // called at admission by the model path (vision phase V3)
    pub fn prefetch(self: &Arc<Self>) {
        if self.cell.get().is_some() || self.prefetching.swap(true, Ordering::AcqRel) {
            return;
        }
        let me = self.clone();
        rayon::spawn(move || {
            let _ = me.preprocessed();
        });
    }

    /// The decode has run (tests).
    #[cfg(test)]
    pub fn decoded(&self) -> bool {
        self.cell.get().is_some()
    }
}

impl std::fmt::Debug for ImageSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageSpan").field("start", &self.start).field("len", &self.len).field("plan", &self.plan).finish()
    }
}

/// A request's image after intake: the grid only (token counting) or the bytes with a lazy decode.
pub enum Intaken {
    Counted(ImagePlan),
    Loaded(Arc<ImageSource>),
}

impl Intaken {
    pub fn plan(&self) -> &ImagePlan {
        match self {
            Self::Counted(p) => p,
            Self::Loaded(s) => &s.plan,
        }
    }
}

/// Every image block of a request, in prompt order: the per-request limit first, then the bytes
/// (URL fetches up to `FETCH_THREADS` at once), then the header: size, plan and digest. No pixel is
/// decoded here (`ImageSource::preprocessed` does it later); `count` keeps only the plan. An error
/// names the first failing image (1-based, prompt order) and the reason.
pub fn intake(blocks: &[Value], policy: &Policy, count: bool) -> Result<Vec<Intaken>> {
    if blocks.len() > policy.max_per_request {
        bail!(
            "the request has {} images, over the limit of {} per request (WW_IMAGE_MAX_PER_REQUEST)",
            blocks.len(),
            policy.max_per_request
        );
    }
    if blocks.is_empty() {
        return Ok(vec![]);
    }
    let mut loaded: Vec<Option<Result<Vec<u8>>>> = (0..blocks.len()).map(|_| None).collect();
    for (chunk, out) in blocks.chunks(FETCH_THREADS).zip(loaded.chunks_mut(FETCH_THREADS)) {
        std::thread::scope(|s| {
            let handles: Vec<_> = chunk.iter().map(|b| s.spawn(move || load(b, policy))).collect();
            for (h, slot) in handles.into_iter().zip(out.iter_mut()) {
                *slot = Some(h.join().unwrap_or_else(|_| Err(anyhow!("the image loader panicked"))));
            }
        });
    }
    let results: Vec<Result<Intaken>> = loaded
        .into_par_iter()
        .map(|bytes| {
            let bytes = bytes.expect("every image was loaded")?;
            if count {
                let (w, h) = dimensions(&bytes, policy.max_pixels)?;
                Ok(Intaken::Counted(plan(w, h)?))
            } else {
                Ok(Intaken::Loaded(Arc::new(ImageSource::new(bytes, policy.max_pixels)?)))
            }
        })
        .collect();
    let mut out = Vec::with_capacity(results.len());
    let mut first: Option<anyhow::Error> = None;
    for (i, r) in results.into_iter().enumerate() {
        match r {
            Ok(img) => out.push(img),
            Err(e) => {
                stats::failed(e.downcast_ref::<Refused>().is_some());
                first.get_or_insert_with(|| e.context(format!("image {}", i + 1)));
            }
        }
    }
    match first {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

/// Replace each placeholder id (`IMAGE_TOKEN_ID`) of the encoded prompt by its span: `plan.tokens()`
/// copies of the id. Returns the expanded ids and, for loaded images, the spans; only the plans are
/// read (no pixel is decoded). The number of
/// placeholders must equal the number of images (ordinary text never encodes to the id).
pub fn expand(ids: Vec<u32>, images: &[Intaken]) -> Result<(Vec<u32>, Vec<ImageSpan>)> {
    let found = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    ensure!(found == images.len(), "the prompt has {found} image placeholders for {} images", images.len());
    if images.is_empty() {
        return Ok((ids, vec![]));
    }
    let extra: usize = images.iter().map(|i| i.plan().tokens() - 1).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut spans = vec![];
    let mut next = images.iter();
    for id in ids {
        if id != IMAGE_TOKEN_ID {
            out.push(id);
            continue;
        }
        let image = next.next().expect("counted above");
        let (start, len) = (out.len(), image.plan().tokens());
        out.resize(start + len, IMAGE_TOKEN_ID);
        if let Intaken::Loaded(src) = image {
            spans.push(ImageSpan { start, len, plan: src.plan, digest: src.digest, source: src.clone() });
        }
    }
    Ok((out, spans))
}

/// `/metrics` `vision`: process-wide counters.
pub mod stats {
    use super::*;

    static IMAGES: AtomicU64 = AtomicU64::new(0);
    static IMAGE_TOKENS: AtomicU64 = AtomicU64::new(0);
    static FAILURES: AtomicU64 = AtomicU64::new(0);
    static URL_REFUSED: AtomicU64 = AtomicU64::new(0);
    static DECODE_US: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, Default, serde::Serialize)]
    pub struct Vision {
        /// `WW_VISION`.
        pub enabled: bool,
        /// `WW_IMAGE_URL_INSECURE_TLS`: `https` fetches skip certificate verification.
        pub insecure_tls: bool,
        /// Images of admitted (non-counting) requests, and the prompt positions their spans took.
        pub images: u64,
        pub image_tokens: u64,
        /// Images refused or undecodable (counting requests included; a lazy decode failure counts once).
        pub failures: u64,
        /// Of those, refused by the source policy (URL fetch off, domain list, `file://`, `file_id`).
        pub url_refused: u64,
        /// Wall time of the pixel decodes that ran (`ImageSource::preprocessed`), summed, ms.
        pub decode_ms_total: f64,
    }

    pub fn stats(enabled: bool, insecure_tls: bool) -> Vision {
        Vision {
            enabled,
            insecure_tls,
            images: IMAGES.load(Ordering::Relaxed),
            image_tokens: IMAGE_TOKENS.load(Ordering::Relaxed),
            failures: FAILURES.load(Ordering::Relaxed),
            url_refused: URL_REFUSED.load(Ordering::Relaxed),
            decode_ms_total: DECODE_US.load(Ordering::Relaxed) as f64 / 1e3,
        }
    }
    pub(super) fn decoded(took: Duration) {
        DECODE_US.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }
    pub(super) fn failed(refused: bool) {
        FAILURES.fetch_add(1, Ordering::Relaxed);
        if refused {
            URL_REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }
    /// A request with `images` images and `tokens` image positions was admitted.
    pub fn admitted(images: usize, tokens: usize) {
        IMAGES.fetch_add(images as u64, Ordering::Relaxed);
        IMAGE_TOKENS.fetch_add(tokens as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[path = "intake_tests.rs"]
mod tests;
