//! Typed image errors: a machine-readable code, the block's path in the request as the client sent
//! it, a short stable reason and the full message.
//!
//! | Code | Cause | Scope |
//! |---|---|---|
//! | `invalid_image_format` | unrecognised format, undecodable header, empty image, invalid base64 | one image |
//! | `image_too_large` | over `WW_IMAGE_MAX_PIXELS` or `WW_IMAGE_MAX_MIB` | one image |
//! | `invalid_image_url` | source refused by the policy or unsupported, fetch failed | one image |
//! | `too_many_images` | over `WW_IMAGE_MAX_PER_REQUEST` | the request (always 400) |
//! | `invalid_image_placeholder` | the placeholder spelling in request text | the request (always 400) |
//!
//! A one-image failure is substituted by text in the prompt (`WW_IMAGE_ON_ERROR=placeholder`,
//! default) or answered with 400 (`reject`). A fetch failure is a 400 under `reject` even though
//! vLLM answers 422: the engine keeps one status for every refused image, as OpenAI does.

use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageErrorCode {
    InvalidImageFormat,
    ImageTooLarge,
    InvalidImageUrl,
    TooManyImages,
    InvalidImagePlaceholder,
}

impl ImageErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidImageFormat => "invalid_image_format",
            Self::ImageTooLarge => "image_too_large",
            Self::InvalidImageUrl => "invalid_image_url",
            Self::TooManyImages => "too_many_images",
            Self::InvalidImagePlaceholder => "invalid_image_placeholder",
        }
    }
}

/// A refused or failed image (or a request-level image refusal), carried inside `anyhow` and
/// downcast where `prepare`'s error becomes a response.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageError {
    pub code: ImageErrorCode,
    /// The block's path as the client sent it (`messages[3].content[1]`, `input[2].content[0]`,
    /// `system[0]`); `messages` / `input` for the per-request limit.
    pub param: String,
    /// Short and deterministic for the same input and settings (it lands in the prompt).
    pub reason: String,
    /// The full message: image index, reason detail, the setting.
    pub message: String,
    /// Refused by the source policy (`/metrics` `vision.url_refused`).
    pub policy: bool,
}

impl ImageError {
    /// The prompt text that stands in for the image (`WW_IMAGE_ON_ERROR=placeholder`).
    pub fn placeholder_text(&self) -> String {
        format!("[image could not be processed: {}: {}]", self.code.as_str(), self.reason)
    }
    /// `{"code","param","message"}`: one entry of a response's `warnings`.
    pub fn warning(&self) -> serde_json::Value {
        serde_json::json!({"code": self.code.as_str(), "param": self.param, "message": self.message})
    }
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for ImageError {}

/// A failure where it arises (loading or the header), before the block's index and path are known.
#[derive(Clone, Debug)]
pub(crate) struct Failure {
    pub code: ImageErrorCode,
    pub reason: String,
    pub detail: String,
    pub policy: bool,
}
impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}
impl std::error::Error for Failure {}

pub(crate) fn fail(code: ImageErrorCode, reason: impl Into<String>, detail: impl Into<String>) -> anyhow::Error {
    Failure { code, reason: reason.into(), detail: detail.into(), policy: false }.into()
}
/// `fail` for a source the policy refuses.
pub(crate) fn refused(reason: impl Into<String>, detail: impl Into<String>) -> anyhow::Error {
    Failure { code: ImageErrorCode::InvalidImageUrl, reason: reason.into(), detail: detail.into(), policy: true }.into()
}

/// The failure inside `e`; an untyped error is an undecodable image (as `classify` reads it). Kept by
/// a lazy decode so every later reader sees the same code and reason.
pub(crate) fn failure_of(e: &anyhow::Error) -> Failure {
    match e.downcast_ref::<Failure>() {
        Some(f) => f.clone(),
        None => Failure {
            code: ImageErrorCode::InvalidImageFormat,
            reason: "cannot decode the image".into(),
            detail: format!("{e:#}"),
            policy: false,
        },
    }
}

/// The typed error of image `index` (0-based) at `param`. An untyped error (a plan of an absurd
/// size) is an undecodable image.
pub(crate) fn classify(e: anyhow::Error, index: usize, param: &str) -> ImageError {
    let (code, reason, policy) = match e.downcast_ref::<Failure>() {
        Some(f) => (f.code, f.reason.clone(), f.policy),
        None => (ImageErrorCode::InvalidImageFormat, "cannot decode the image".into(), false),
    };
    ImageError { code, param: param.into(), reason, message: format!("image {}: {e:#}", index + 1), policy }
}
