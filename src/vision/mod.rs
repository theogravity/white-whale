//! Image input (vision) for DeepSeek V4.1 Flash: docs/notes/vision-design-2026-12-16.md.
//!
//! The shared types live in `plan`; the intake (decode, URL policy, request plumbing) and the
//! CUDA encoder (ViT + aligner) are built on top of them.

pub mod decode;
pub mod decode_pool;
pub mod encoder;
pub mod error;
pub mod intake;
pub mod plan;
pub(crate) mod route;
pub(crate) mod session;

// Security review 2026-12-16: reproducers and probes (docs/notes/vision-security-review-2026-12-16.md).
#[cfg(test)]
mod security_review_tests;
