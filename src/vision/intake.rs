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

use super::decode::{dimensions, preprocess_with, DEFAULT_MAX_PIXELS};
use super::error::{classify, fail, failure_of, refused, Failure, ImageError, ImageErrorCode};
use super::plan::{plan_with, ImagePlan, PlanConfig, Preprocessed, IMAGE_TOKEN_ID, MAX_TOKENS, MIN_PIXELS};
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::Engine as _;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// vLLM's default limit for an unset modality: images per prompt.
pub const DEFAULT_MAX_PER_REQUEST: usize = 999;
/// `VLLM_IMAGE_FETCH_TIMEOUT`.
pub const DEFAULT_FETCH_TIMEOUT_S: u64 = 5;
/// `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`: the `WW_IMAGE_MAX_MIB` default (security review 2026-12-16, F1).
pub const DEFAULT_MAX_MIB: u64 = 256;
/// Image loads (fetches, base64 decodes, file reads) of one request that run at once. vLLM gathers a
/// prompt's images unbounded on its event loop; the bound keeps one request's sockets in check.
const FETCH_CONCURRENCY: usize = 32;
/// `WW_IMAGE_INTAKE_TIMEOUT_S` default: one request's whole image intake.
pub const DEFAULT_INTAKE_TIMEOUT_S: u64 = 30;

/// The image intake settings (boot-only, read with the server config).
#[derive(Clone, Debug)]
pub struct Policy {
    /// `WW_VISION` (default 1): 0 keeps the text-only placeholder for image blocks.
    pub enabled: bool,
    /// `WW_IMAGE_URL_FETCH` (default 1): fetch `http(s)` image URLs.
    pub url_fetch: bool,
    /// `WW_IMAGE_URL_DOMAINS`: the hosts `http(s)` images may come from, lower case; empty = any.
    pub url_domains: Vec<String>,
    /// `WW_IMAGE_FETCH_TIMEOUT_S` (default 5): one deadline for connect, redirects and body together.
    pub fetch_timeout: Duration,
    /// `WW_IMAGE_INTAKE_TIMEOUT_S` (default 30): every image of one request loaded and read by then;
    /// the rest fail with `invalid_image_url`.
    pub intake_timeout: Duration,
    /// `WW_IMAGE_LOCAL_PATH`: the directory `file://` images must resolve under (canonical); None =
    /// `file://` refused.
    pub local_path: Option<PathBuf>,
    /// `WW_IMAGE_MAX_PER_REQUEST` (default 999).
    pub max_per_request: usize,
    /// `WW_IMAGE_MAX_PIXELS` (default 178,956,970): checked from the header, before decoding.
    pub max_pixels: u64,
    /// `WW_IMAGE_MAX_MIB` in bytes (default 256 MiB, vLLM's download cap); None = no cap (`0`).
    pub max_bytes: Option<u64>,
    /// `WW_IMAGE_URL_INSECURE_TLS` (default 0): `https` image fetches accept invalid certificates
    /// (self-signed, expired, another host's). Plain `http` is unaffected.
    pub insecure_tls: bool,
    /// `WW_IMAGE_ON_ERROR` (default `placeholder`): what a failed image does to its request.
    pub on_error: OnError,
    /// `WW_IMAGE_MAX_TOKENS` (default 1024) and `WW_IMAGE_MIN_PIXELS` (default 544²): the grid plan.
    pub plan: PlanConfig,
}

/// `WW_IMAGE_MIN_PIXELS`: unset or empty = 544² (`MIN_PIXELS`); otherwise an integer from 1 up to
/// the pixel cap (`WW_IMAGE_MAX_PIXELS`, given here), else the boot fails.
pub fn parse_min_pixels(raw: Option<&str>, max_pixels: u64) -> std::result::Result<u64, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(MIN_PIXELS),
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|n| v.bytes().all(|b| b.is_ascii_digit()) && (1..=max_pixels).contains(n))
            .ok_or_else(|| {
                crate::env::invalid("WW_IMAGE_MIN_PIXELS", v, &format!("an integer 1..={max_pixels} (pixels, at most WW_IMAGE_MAX_PIXELS)"))
            }),
    }
}

/// The boot check of `WW_IMAGE_MIN_PIXELS` (`env_registry::PARSED`): its range depends on the pixel cap.
pub fn check_min_pixels(var: crate::env_registry::Lookup) -> std::result::Result<(), String> {
    let max_pixels = match var("WW_IMAGE_MAX_PIXELS").filter(|v| !v.is_empty()) {
        Some(v) => crate::env::int_spec("WW_IMAGE_MAX_PIXELS").expect("registered").parse(&v)?,
        None => DEFAULT_MAX_PIXELS,
    };
    parse_min_pixels(var("WW_IMAGE_MIN_PIXELS").as_deref(), max_pixels).map(drop)
}

/// `WW_IMAGE_ON_ERROR`: a resent history must stay answerable, so a failed image becomes text by
/// default; `reject` answers 400 instead (vLLM's behaviour).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OnError {
    /// The image block becomes `[image could not be processed: <code>: <reason>]` and the request
    /// proceeds with a warning.
    #[default]
    Placeholder,
    /// The request fails with 400 and the image's code.
    Reject,
}

/// `WW_IMAGE_ON_ERROR`: unset or empty = `placeholder`; any other word fails the boot.
pub fn parse_on_error(raw: Option<&str>) -> std::result::Result<OnError, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("placeholder") => Ok(OnError::Placeholder),
        Some("reject") => Ok(OnError::Reject),
        Some(other) => Err(crate::env::invalid("WW_IMAGE_ON_ERROR", other, "placeholder or reject")),
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            enabled: true,
            url_fetch: true,
            url_domains: vec![],
            fetch_timeout: Duration::from_secs(DEFAULT_FETCH_TIMEOUT_S),
            intake_timeout: Duration::from_secs(DEFAULT_INTAKE_TIMEOUT_S),
            local_path: None,
            max_per_request: DEFAULT_MAX_PER_REQUEST,
            max_pixels: DEFAULT_MAX_PIXELS,
            max_bytes: Some(DEFAULT_MAX_MIB << 20),
            insecure_tls: false,
            on_error: OnError::Placeholder,
            plan: PlanConfig::default(),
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
        let max_pixels = crate::env::int_or("WW_IMAGE_MAX_PIXELS", DEFAULT_MAX_PIXELS);
        let plan = PlanConfig {
            max_tokens: crate::env::int_or("WW_IMAGE_MAX_TOKENS", MAX_TOKENS as u64) as usize,
            min_pixels: parse_min_pixels(crate::env::flag("WW_IMAGE_MIN_PIXELS").as_deref(), max_pixels).map_err(|e| anyhow!(e))?,
        };
        let on_error = parse_on_error(crate::env::flag("WW_IMAGE_ON_ERROR").as_deref()).map_err(|e| anyhow!(e))?;
        super::decode_pool::configure(
            crate::env::int_or("WW_IMAGE_DECODE_THREADS", super::decode_pool::DEFAULT_THREADS as u64) as usize,
        );
        Ok(Self {
            plan,
            insecure_tls,
            on_error,
            enabled: crate::env::bool01_or("WW_VISION", true),
            url_fetch: crate::env::bool01_or("WW_IMAGE_URL_FETCH", true),
            url_domains: parse_domains(&crate::env::flag("WW_IMAGE_URL_DOMAINS").unwrap_or_default()),
            fetch_timeout: Duration::from_secs(crate::env::int_or("WW_IMAGE_FETCH_TIMEOUT_S", DEFAULT_FETCH_TIMEOUT_S)),
            intake_timeout: Duration::from_secs(crate::env::int_or("WW_IMAGE_INTAKE_TIMEOUT_S", DEFAULT_INTAKE_TIMEOUT_S)),
            local_path,
            max_per_request: crate::env::int_or("WW_IMAGE_MAX_PER_REQUEST", DEFAULT_MAX_PER_REQUEST as u64) as usize,
            max_pixels,
            max_bytes: Some(crate::env::int_or("WW_IMAGE_MAX_MIB", DEFAULT_MAX_MIB)).filter(|m| *m > 0).map(|m| m << 20),
        })
    }
}

/// `WW_IMAGE_URL_DOMAINS`: comma-separated host names, compared exactly and case-insensitively.
pub fn parse_domains(raw: &str) -> Vec<String> {
    raw.split(',').map(|d| d.trim().to_ascii_lowercase()).filter(|d| !d.is_empty()).collect()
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
            _ => Err(fail(ImageErrorCode::InvalidImageUrl, "the image block has no URL", "the image_url block has no url")),
        },
        Some("input_image") => {
            if block.get("file_id").is_some_and(|f| !f.is_null()) {
                return Err(refused(
                    "file_id is not supported",
                    "input_image file_id is not supported: this server stores no files; send image_url",
                ));
            }
            match url_of(&block["image_url"]) {
                Some(url) if !url.is_empty() => Ok(Source::Url(url)),
                _ => Err(fail(ImageErrorCode::InvalidImageUrl, "the image block has no URL", "the input_image block has no image_url")),
            }
        }
        Some("image") => {
            let source = &block["source"];
            match source["type"].as_str() {
                Some("base64") => match source["data"].as_str() {
                    Some(data) => Ok(Source::Base64(data)),
                    None => Err(fail(ImageErrorCode::InvalidImageFormat, "invalid base64 data", "image source.data must be a base64 string")),
                },
                Some("url") => match source["url"].as_str() {
                    Some(url) if !url.is_empty() => Ok(Source::Url(url)),
                    _ => Err(fail(ImageErrorCode::InvalidImageUrl, "the image block has no URL", "the image source has no url")),
                },
                Some("file") => Err(refused(
                    "source type file is not supported",
                    "image source type file is not supported: this server stores no files",
                )),
                // The reference also takes a bare `source.data` / `source.url`.
                None if source["data"].is_string() => Ok(Source::Base64(source["data"].as_str().unwrap())),
                None if source["url"].is_string() => Ok(Source::Url(source["url"].as_str().unwrap())),
                Some(other) => Err(fail(
                    ImageErrorCode::InvalidImageUrl,
                    "unsupported image source type",
                    format!("unsupported image source type {}", truncate(other)),
                )),
                None => Err(fail(
                    ImageErrorCode::InvalidImageUrl,
                    "the image block has no source",
                    "the image block does not contain a valid source",
                )),
            }
        }
        other => bail!("not an image block: {}", other.unwrap_or("(no type)")),
    }
}

/// Base64 with or without padding; ASCII whitespace (line breaks some clients insert) is ignored.
/// An encoded length whose decoded size is already over `WW_IMAGE_MAX_MIB` is refused before decoding.
fn base64_bytes(payload: &str, policy: &Policy) -> Result<Vec<u8>> {
    const ENGINE: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new()
            .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
    );
    let compact: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    // At least this many bytes decode from it (padding takes at most 2 of the last 3).
    check_size((compact.len() as u64 / 4 * 3).saturating_sub(2), policy)?;
    ENGINE
        .decode(compact.as_bytes())
        .map_err(|e| fail(ImageErrorCode::InvalidImageFormat, "invalid base64 data", format!("invalid base64 image data: {e}")))
}

fn check_size(len: u64, policy: &Policy) -> Result<()> {
    match policy.max_bytes {
        Some(max) if len > max => Err(too_large(&format!("{len} bytes"), max)),
        _ => Ok(()),
    }
}

/// `image_too_large` for an image of `size` (a byte count, or "more than N bytes" while streaming).
fn too_large(size: &str, max: u64) -> anyhow::Error {
    fail(
        ImageErrorCode::ImageTooLarge,
        "over WW_IMAGE_MAX_MIB",
        format!("the image is {size}, over the limit of {} MiB (WW_IMAGE_MAX_MIB)", max >> 20),
    )
}

/// The raw bytes of an image block, through the URL policy (module table).
pub fn load(block: &Value, policy: &Policy) -> Result<Vec<u8>> {
    let bytes = match source(block)? {
        Source::Base64(data) => base64_bytes(data, policy)?,
        Source::Url(url) => {
            let scheme = url.split_once(':').map(|(s, _)| s.to_ascii_lowercase()).unwrap_or_default();
            match scheme.as_str() {
                "data" => {
                    let (header, payload) = url.split_once(',').ok_or_else(|| {
                        fail(ImageErrorCode::InvalidImageUrl, "malformed data URL", "malformed data URL (no comma)")
                    })?;
                    if !header.contains(";base64") {
                        return Err(fail(
                            ImageErrorCode::InvalidImageUrl,
                            "only base64 data URLs are accepted",
                            format!("unsupported data URL encoding: {} (only base64 data URLs are accepted)", truncate(header)),
                        ));
                    }
                    base64_bytes(payload, policy)?
                }
                "http" | "https" => block_on(fetch(url, policy, Instant::now() + policy.fetch_timeout))?,
                "file" => read_local(url, policy)?,
                _ => {
                    return Err(refused(
                        "unsupported image URL scheme",
                        format!(
                            "unsupported image URL {}: send a data: URL, an http(s) URL or a file:// URL under \
                             WW_IMAGE_LOCAL_PATH",
                            truncate(url)
                        ),
                    ))
                }
            }
        }
    };
    check_size(bytes.len() as u64, policy)?;
    Ok(bytes)
}

/// A client-controlled string (URL, data-URL head, host, path) as it may appear in an error: at most
/// 120 characters (security review 2026-12-16, L3). The error reaches the log, the warning and,
/// under `WW_IMAGE_ON_ERROR=reject`, the 400; a resent history repeats it every turn.
fn truncate(text: &str) -> String {
    clip(text, 120)
}

fn clip(text: &str, chars: usize) -> String {
    match text.char_indices().nth(chars) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.into(),
    }
}

/// A reqwest error without its URL (the client's own, possibly long), its cause chain bounded.
fn fetch_error(e: reqwest::Error) -> String {
    clip(&format!("{:#}", anyhow!(e.without_url())), 240)
}

fn host_allowed(domains: &[String], url: &reqwest::Url) -> bool {
    domains.is_empty() || url.host_str().is_some_and(|h| domains.iter().any(|d| d.eq_ignore_ascii_case(h)))
}

/// Run `f` to completion on a private current-thread runtime: the synchronous entry points (`load`,
/// `intake`) for callers outside the server's runtime (tests, the blocking `prepare`).
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a current-thread runtime for an image fetch")
        .block_on(f)
}

/// The fetch client's settings from the policy: the timeout and, with `WW_IMAGE_URL_INSECURE_TLS=1`,
/// no certificate or host-name verification.
fn client_builder(policy: &Policy) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .timeout(policy.fetch_timeout)
        .danger_accept_invalid_certs(policy.insecure_tls)
        .danger_accept_invalid_hostnames(policy.insecure_tls)
}

/// `http(s)`: fetched with redirects followed (each hop checked against the domain list), the whole
/// fetch (connect, redirects, headers, body) done by `deadline` (`WW_IMAGE_FETCH_TIMEOUT_S` after it
/// starts), the body capped by `WW_IMAGE_MAX_MIB`: refused from `Content-Length` when the server sends
/// one, else stopped while streaming (security review 2026-12-16, F1). One attempt, no retry.
async fn fetch(url: &str, policy: &Policy, deadline: Instant) -> Result<Vec<u8>> {
    if !policy.url_fetch {
        return Err(refused(
            "http(s) image URLs are refused (WW_IMAGE_URL_FETCH=0)",
            "http(s) image URLs are refused on this server (WW_IMAGE_URL_FETCH=0); send a data: URL",
        ));
    }
    let parsed = reqwest::Url::parse(url).map_err(|e| {
        fail(ImageErrorCode::InvalidImageUrl, "invalid image URL", format!("invalid image URL {}: {e}", truncate(url)))
    })?;
    if !host_allowed(&policy.url_domains, &parsed) {
        return Err(refused(
            "image host not allowed (WW_IMAGE_URL_DOMAINS)",
            format!("image host {} is not allowed (WW_IMAGE_URL_DOMAINS)", truncate(parsed.host_str().unwrap_or("(none)"))),
        ));
    }
    let failed = |reason: &str, detail: String| fail(ImageErrorCode::InvalidImageUrl, reason, detail);
    let timed_out = || {
        failed(
            "fetch timed out (WW_IMAGE_FETCH_TIMEOUT_S)",
            format!("fetching the image timed out after {} s (WW_IMAGE_FETCH_TIMEOUT_S)", policy.fetch_timeout.as_secs()),
        )
    };
    let domains = policy.url_domains.clone();
    let hop_refused = Arc::new(AtomicBool::new(false));
    let flag = hop_refused.clone();
    let client = client_builder(policy)
        .redirect(reqwest::redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() >= 10 {
                attempt.error("too many redirects")
            } else if !host_allowed(&domains, attempt.url()) {
                flag.store(true, Ordering::Relaxed);
                let host = truncate(attempt.url().host_str().unwrap_or("(none)"));
                attempt.error(format!("redirect to image host {host} is not allowed (WW_IMAGE_URL_DOMAINS)"))
            } else {
                attempt.follow()
            }
        }))
        .build()
        .map_err(|e| failed("fetch failed", format!("cannot build the HTTP client: {e}")))?;
    let read = async {
        let mut response = match client.get(parsed).send().await {
            Ok(r) => r,
            Err(e) if hop_refused.load(Ordering::Relaxed) => {
                return Err(refused("redirect host not allowed (WW_IMAGE_URL_DOMAINS)", fetch_error(e)))
            }
            Err(e) if e.is_timeout() => return Err(timed_out()),
            Err(e) => return Err(failed("fetch failed", format!("cannot fetch the image: {}", fetch_error(e)))),
        };
        let status = response.status();
        if !status.is_success() {
            return Err(failed(
                &format!("fetch answered HTTP {}", status.as_u16()),
                format!("fetching the image answered HTTP {status}"),
            ));
        }
        if let Some(len) = response.content_length() {
            check_size(len, policy)?;
        }
        let mut bytes = vec![];
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) => {
                    let len = (bytes.len() + chunk.len()) as u64;
                    match policy.max_bytes {
                        Some(max) if len > max => return Err(too_large(&format!("more than {max} bytes"), max)),
                        _ => bytes.extend_from_slice(&chunk),
                    }
                }
                Ok(None) => return Ok(bytes),
                Err(e) if e.is_timeout() => return Err(timed_out()),
                Err(e) => return Err(failed("fetch failed", format!("cannot read the image response: {}", fetch_error(e)))),
            }
        }
    };
    // The deadline bounds the whole fetch; reqwest's own timeout is only a second guard.
    match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), read).await {
        Ok(result) => result,
        Err(_) => Err(timed_out()),
    }
}

/// `open(2)` flags for a local image: `O_NONBLOCK` (a FIFO swapped in after the path check opens at once
/// instead of blocking, and is then refused as not a regular file) and `O_NOCTTY`. Linux values (the
/// engine's only target).
const LOCAL_OPEN_FLAGS: i32 = 0o4000 | 0o400;

/// `file://`: only a regular file that resolves (symbolic links followed) under `WW_IMAGE_LOCAL_PATH`.
/// The path is checked, then opened, then the opened file itself is checked (its path through
/// `/proc/self/fd`, its type, its size against `WW_IMAGE_MAX_MIB`) and read through that descriptor:
/// a directory swapped for a symbolic link between the check and the open cannot escape the root
/// (security review 2026-12-16, L4).
fn read_local(url: &str, policy: &Policy) -> Result<Vec<u8>> {
    use std::io::Read as _;
    use std::os::unix::fs::OpenOptionsExt as _;
    let Some(root) = &policy.local_path else {
        return Err(refused(
            "file:// image URLs are refused (WW_IMAGE_LOCAL_PATH unset)",
            "file:// image URLs are refused on this server (WW_IMAGE_LOCAL_PATH is unset)",
        ));
    };
    let path = reqwest::Url::parse(url).ok().and_then(|u| u.to_file_path().ok()).ok_or_else(|| {
        fail(ImageErrorCode::InvalidImageUrl, "invalid file URL", format!("invalid file URL {}", truncate(url)))
    })?;
    let outside = || {
        refused(
            "file not readable under WW_IMAGE_LOCAL_PATH",
            format!("file {} is not a readable file under WW_IMAGE_LOCAL_PATH", truncate(&path.display().to_string())),
        )
    };
    // The path check first: nothing outside the root (a device, a FIFO) is ever opened.
    match std::fs::canonicalize(&path) {
        Ok(p) if p.starts_with(root) && p.is_file() => {}
        _ => return Err(outside()),
    }
    let file = std::fs::OpenOptions::new().read(true).custom_flags(LOCAL_OPEN_FLAGS).open(&path).map_err(|_| outside())?;
    let len = opened_under(&file, root).ok_or_else(outside)?;
    check_size(len, policy)?;
    let unreadable = |e: std::io::Error| {
        fail(
            ImageErrorCode::InvalidImageUrl,
            "file not readable under WW_IMAGE_LOCAL_PATH",
            format!("cannot read {}: {e}", truncate(&path.display().to_string())),
        )
    };
    let mut bytes = Vec::with_capacity(len as usize);
    // A file that grows while it is read stops one byte past the cap (and is refused below).
    let limit = policy.max_bytes.map_or(u64::MAX, |max| max + 1);
    (&file).take(limit).read_to_end(&mut bytes).map_err(unreadable)?;
    check_size(bytes.len() as u64, policy)?;
    Ok(bytes)
}

/// The size of an opened local image when the descriptor is a regular file whose path (as the kernel
/// resolved it at the open) lies under `root`; `None` otherwise.
fn opened_under(file: &std::fs::File, root: &std::path::Path) -> Option<u64> {
    use std::os::fd::AsRawFd as _;
    let opened = std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
    let meta = file.metadata().ok()?;
    (opened.starts_with(root) && meta.is_file()).then(|| meta.len())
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
    pub digest: [u8; 32],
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
    /// `WW_IMAGE_MAX_TOKENS`, `WW_IMAGE_MIN_PIXELS` at intake (the decode plans with them again).
    pub config: PlanConfig,
    cell: std::sync::OnceLock<std::result::Result<Preprocessed, Failure>>,
    prefetching: AtomicBool,
}

impl ImageSource {
    /// From the raw bytes: header-only size, plan and digest (no pixel decode).
    pub fn new(bytes: Vec<u8>, max_pixels: u64, config: &PlanConfig) -> Result<Self> {
        let (w, h) = dimensions(&bytes, max_pixels)?;
        let plan = plan_with(w, h, config)?;
        let digest = <sha2::Sha256 as sha2::Digest>::digest(&bytes).into();
        Ok(Self {
            bytes,
            plan,
            digest,
            max_pixels,
            config: *config,
            cell: Default::default(),
            prefetching: AtomicBool::new(false),
        })
    }

    /// The decoded patches: decoded on the first call (concurrent callers wait for that one
    /// decode), cached afterwards, the error included (with its code and reason).
    pub fn preprocessed(&self) -> Result<&Preprocessed> {
        self.cell
            .get_or_init(|| {
                let started = Instant::now();
                let out = guarded(|| preprocess_with(&self.bytes, self.max_pixels, &self.config));
                stats::decoded(started.elapsed());
                out.map_err(|e| {
                    stats::failed(false);
                    let failure = failure_of(&e);
                    failed_decodes::record(self.digest, &failure);
                    failure
                })
            })
            .as_ref()
            .map_err(|f| f.clone().into())
    }

    /// The decoded patches if the decode has finished (its error included); `None` while it has not
    /// run or is running. Never waits: the inference thread reads decodes only through this.
    pub fn try_preprocessed(&self) -> Option<Result<&Preprocessed>> {
        self.cell.get().map(|r| r.as_ref().map_err(|f| f.clone().into()))
    }

    /// Start the decode on the image decode pool (`decode_pool`, never rayon's global pool, which the
    /// engine's step work shares) unless it has started or finished (idempotent).
    pub fn prefetch(self: &Arc<Self>) {
        if self.cell.get().is_some() || self.prefetching.swap(true, Ordering::AcqRel) {
            return;
        }
        let me = self.clone();
        super::decode_pool::spawn(move || {
            let _ = me.preprocessed();
        });
    }

    /// The decode has finished (successfully or not).
    pub fn decoded(&self) -> bool {
        self.cell.get().is_some()
    }
}

/// A decode whose panic becomes `invalid_image_format` for that image (security review 2026-12-16,
/// L5): no decoder input may end the process or poison a decode thread. The 20,000-input mutation
/// probe found no panic; this guards the ones it did not try.
fn guarded(decode: impl FnOnce() -> Result<Preprocessed>) -> Result<Preprocessed> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode)).unwrap_or_else(|_| {
        Err(fail(ImageErrorCode::InvalidImageFormat, "cannot decode the image", "the image decoder panicked"))
    })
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

/// The per-request limit (`too_many_images`, the only error of a whole intake).
fn check_count(images: usize, policy: &Policy, root: &str) -> Result<()> {
    if images <= policy.max_per_request {
        return Ok(());
    }
    let message = format!(
        "the request has {images} images, over the limit of {} per request (WW_IMAGE_MAX_PER_REQUEST)",
        policy.max_per_request
    );
    Err(ImageError {
        code: ImageErrorCode::TooManyImages,
        param: root.into(),
        reason: "over WW_IMAGE_MAX_PER_REQUEST".into(),
        message,
        policy: false,
    }
    .into())
}

/// The block's URL when it is fetched over the network (`http`, `https`).
fn http_url(block: &Value) -> Option<String> {
    match source(block).ok()? {
        Source::Url(url) => {
            let scheme = url.split_once(':')?.0.to_ascii_lowercase();
            matches!(scheme.as_str(), "http" | "https").then(|| url.to_owned())
        }
        Source::Base64(_) => None,
    }
}

/// One image's intake after its bytes: `fetched` for an `http(s)` block (else `load` reads them),
/// then the header: size, plan and digest, or the plan only (`count`).
fn read_image(block: &Value, fetched: Option<Result<Vec<u8>>>, policy: &Policy, count: bool) -> Result<Intaken> {
    let bytes = match fetched {
        Some(bytes) => bytes?,
        None => load(block, policy)?,
    };
    check_size(bytes.len() as u64, policy)?;
    if count {
        let (w, h) = dimensions(&bytes, policy.max_pixels)?;
        let plan = plan_with(w, h, &policy.plan)?;
        // Counting hashes only while some decode has failed: the count must match the prompt's.
        if !failed_decodes::is_empty() {
            failed_decodes::check(&<sha2::Sha256 as sha2::Digest>::digest(&bytes).into())?;
        }
        Ok(Intaken::Counted(plan))
    } else {
        let source = ImageSource::new(bytes, policy.max_pixels, &policy.plan)?;
        failed_decodes::check(&source.digest)?;
        Ok(Intaken::Loaded(Arc::new(source)))
    }
}

/// Images whose bytes passed the header check but whose pixels did not decode (security review
/// 2026-12-16, L2). The decode runs lazily, after the request was admitted, so the first request
/// with such an image fails mid-prefill (`invalid_image_format`, class `image`). Clients resend the
/// whole history every turn: intake consults these digests, so every later request with the same
/// bytes substitutes or refuses the image at intake (`WW_IMAGE_ON_ERROR`) with the recorded code,
/// and the conversation goes on. Process-wide, the oldest of `CAPACITY` dropped first.
pub(crate) mod failed_decodes {
    use super::Failure;
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Mutex, MutexGuard};

    const CAPACITY: usize = 1024;

    /// The digests and their failures, in record order.
    #[derive(Default)]
    pub(crate) struct Cache {
        failures: HashMap<[u8; 32], Failure>,
        order: VecDeque<[u8; 32]>,
    }
    impl Cache {
        pub(crate) fn insert(&mut self, digest: [u8; 32], failure: &Failure) {
            if self.failures.insert(digest, failure.clone()).is_none() {
                self.order.push_back(digest);
                if self.order.len() > CAPACITY {
                    if let Some(old) = self.order.pop_front() {
                        self.failures.remove(&old);
                    }
                }
            }
        }
        pub(crate) fn get(&self, digest: &[u8; 32]) -> Option<&Failure> {
            self.failures.get(digest)
        }
        pub(crate) fn len(&self) -> usize {
            self.failures.len()
        }
    }
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

    fn cache() -> MutexGuard<'static, Option<Cache>> {
        CACHE.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// A decode of the image with this digest failed with `failure`.
    pub(crate) fn record(digest: [u8; 32], failure: &Failure) {
        cache().get_or_insert_with(Cache::default).insert(digest, failure);
    }

    /// The recorded failure of these bytes, as an error.
    pub(crate) fn check(digest: &[u8; 32]) -> anyhow::Result<()> {
        match cache().as_ref().and_then(|c| c.get(digest)) {
            Some(failure) => Err(failure.clone().into()),
            None => Ok(()),
        }
    }

    pub(crate) fn is_empty() -> bool {
        cache().as_ref().is_none_or(|c| c.len() == 0)
    }

}

/// `intake_async` on a private runtime, for callers off the server's runtime (tests).
#[cfg(test)]
pub fn intake(
    blocks: &[Value],
    paths: &[String],
    policy: &Policy,
    count: bool,
    root: &str,
) -> Result<Vec<std::result::Result<Intaken, ImageError>>> {
    check_count(blocks.len(), policy, root)?;
    if blocks.is_empty() {
        return Ok(vec![]);
    }
    block_on(intake_async(blocks.to_vec(), paths.to_vec(), Arc::new(policy.clone()), count, root))
}

/// Every image block of a request, in prompt order (`paths`: each block's path in the request;
/// `root`: `messages` or `input`, the per-request limit's param). The per-request limit first (the
/// only error of the whole call, `too_many_images`), then every image at once, at most
/// `FETCH_CONCURRENCY` loading together: its bytes (an `http(s)` fetch on the runtime, base64 and
/// `file://` on the blocking pool), then its header: size, plan and digest. The whole intake ends
/// by `WW_IMAGE_INTAKE_TIMEOUT_S`; an image not done by then fails with `invalid_image_url` (security
/// review 2026-12-16, F2). No pixel is decoded here (`ImageSource::preprocessed` does it later);
/// `count` keeps only the plan. Each image is its intake or its typed error (index 1-based in the
/// message, the block's path as `param`).
pub async fn intake_async(
    blocks: Vec<Value>,
    paths: Vec<String>,
    policy: Arc<Policy>,
    count: bool,
    root: &str,
) -> Result<Vec<std::result::Result<Intaken, ImageError>>> {
    check_count(blocks.len(), &policy, root)?;
    let n = blocks.len();
    let end = tokio::time::Instant::from_std(Instant::now() + policy.intake_timeout);
    let permits = Arc::new(tokio::sync::Semaphore::new(FETCH_CONCURRENCY));
    // Dropped with the request (a client that went away): the loads still running are aborted.
    let mut tasks = tokio::task::JoinSet::new();
    for (i, block) in blocks.into_iter().enumerate() {
        let (policy, permits) = (policy.clone(), permits.clone());
        tasks.spawn(async move {
            let one = async {
                let _permit = permits.acquire_owned().await;
                let fetched = match http_url(&block) {
                    Some(url) => Some(fetch(&url, &policy, Instant::now() + policy.fetch_timeout).await),
                    None => None,
                };
                let policy = policy.clone();
                tokio::task::spawn_blocking(move || read_image(&block, fetched, &policy, count))
                    .await
                    .unwrap_or_else(|_| Err(anyhow!("the image loader panicked")))
            };
            let result = match tokio::time::timeout_at(end, one).await {
                Ok(result) => result,
                Err(_) => Err(fail(
                    ImageErrorCode::InvalidImageUrl,
                    "image intake timed out (WW_IMAGE_INTAKE_TIMEOUT_S)",
                    format!(
                        "the request's images were not all loaded within {} s (WW_IMAGE_INTAKE_TIMEOUT_S)",
                        policy.intake_timeout.as_secs()
                    ),
                )),
            };
            (i, result)
        });
    }
    let mut out: Vec<Option<Result<Intaken>>> = (0..n).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        if let Ok((i, result)) = joined {
            out[i] = Some(result);
        }
    }
    Ok(out
        .into_iter()
        .enumerate()
        .map(|(i, result)| {
            let result = result.unwrap_or_else(|| Err(anyhow!("the image loader panicked")));
            result.map_err(|e| classify(e, i, paths.get(i).map_or("", String::as_str)))
        })
        .collect())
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
    static SUBSTITUTED: AtomicU64 = AtomicU64::new(0);
    static DECODE_US: AtomicU64 = AtomicU64::new(0);
    static PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
    static ENCODES: AtomicU64 = AtomicU64::new(0);
    static ENCODE_US: AtomicU64 = AtomicU64::new(0);
    static ENCODE_ROWS: AtomicU64 = AtomicU64::new(0);
    static RESTORED_SPANS: AtomicU64 = AtomicU64::new(0);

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
        /// Of those, replaced by the failure text in the prompt (`WW_IMAGE_ON_ERROR=placeholder`).
        pub substituted: u64,
        /// Wall time of the pixel decodes that ran (`ImageSource::preprocessed`), summed, ms.
        pub decode_ms_total: f64,
        /// The encoder weights pinned in host RAM at boot (0 with `WW_VISION=0`), MiB.
        pub pinned_mib: f64,
        /// Encoder runs (one per image span whose rows a prompt chunk computed), their summed wall time
        /// (the device work included) and the aligner rows they produced.
        pub encodes: u64,
        pub encode_ms_total: f64,
        pub encode_rows: u64,
        /// Image spans of admitted requests whose every row the prefix restore covered: never decoded
        /// nor encoded.
        pub restored_spans: u64,
    }

    pub fn stats(enabled: bool, insecure_tls: bool) -> Vision {
        Vision {
            enabled,
            insecure_tls,
            images: IMAGES.load(Ordering::Relaxed),
            image_tokens: IMAGE_TOKENS.load(Ordering::Relaxed),
            failures: FAILURES.load(Ordering::Relaxed),
            url_refused: URL_REFUSED.load(Ordering::Relaxed),
            substituted: SUBSTITUTED.load(Ordering::Relaxed),
            decode_ms_total: DECODE_US.load(Ordering::Relaxed) as f64 / 1e3,
            pinned_mib: PINNED_BYTES.load(Ordering::Relaxed) as f64 / (1u64 << 20) as f64,
            encodes: ENCODES.load(Ordering::Relaxed),
            encode_ms_total: ENCODE_US.load(Ordering::Relaxed) as f64 / 1e3,
            encode_rows: ENCODE_ROWS.load(Ordering::Relaxed),
            restored_spans: RESTORED_SPANS.load(Ordering::Relaxed),
        }
    }
    pub(super) fn decoded(took: Duration) {
        DECODE_US.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }
    /// One image failed (`substituted`: its text stands in the prompt).
    pub fn image_failed(refused: bool, substituted: bool) {
        failed(refused);
        if substituted {
            SUBSTITUTED.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub(super) fn failed(refused: bool) {
        FAILURES.fetch_add(1, Ordering::Relaxed);
        if refused {
            URL_REFUSED.fetch_add(1, Ordering::Relaxed);
        }
    }
    /// The encoder weights were pinned at boot (`Encoder::pin`).
    pub fn pinned(bytes: usize) {
        PINNED_BYTES.store(bytes as u64, Ordering::Relaxed);
    }
    /// One encode of `rows` aligner rows took `took` (issue and device work).
    pub fn encoded(rows: usize, took: Duration) {
        ENCODES.fetch_add(1, Ordering::Relaxed);
        ENCODE_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
        ENCODE_US.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }
    /// `spans` image spans of an admission were covered by its prefix restore.
    pub fn restored(spans: usize) {
        RESTORED_SPANS.fetch_add(spans as u64, Ordering::Relaxed);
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
