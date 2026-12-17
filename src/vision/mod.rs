//! Image input (vision) for DeepSeek V4.1 Flash: docs/notes/vision-design-2026-12-16.md.
//!
//! The shared types live in `plan`; the intake (decode, URL policy, request plumbing) and the
//! CUDA encoder (ViT + aligner) are built on top of them.

pub mod encoder;
pub mod plan;
