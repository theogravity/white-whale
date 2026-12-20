//! `WW_DEFER_CHECKPOINT_DECODER=1`: run the decoder pass of a prefix-checkpoint
//! step after the request's first token instead of inside the step
//! (docs/notes/request-fixed-cost-2026-12-20.md). Default off;
//! runtime-switchable through `/admin/flags` (read once per prompt step).
//!
//! With `WW_PREFILL_BOUNDED_REPLAY=1` a prompt step skips the decoder layers
//! (20–39) unless it ends at a prefix store point or near the prompt's end;
//! a store-point step runs them on its last 128 rows. At a store point that
//! the next step (more than 128 rows, so its own layer-20 write drops the
//! decoder windows) does not read, those 128 rows feed only the stored
//! snapshot: the decoder windows of layers 20–39 and the DSpark sidecar. The
//! lever moves exactly that work:
//!
//! - the step runs as a skip step (same layers 0–19, the same layer-20 source
//!   write) and keeps the 128 rows' layer-20 inputs (h, mix, x) and the packed
//!   layer-20 window rows it wrote (`DecoderStash`);
//! - the store at the point is issued as before; its image (decoder windows
//!   still the placeholders a skip step leaves) is held, not published;
//! - after the prompt (`Model::step_batch` of the next step, or the request's
//!   finish), a scratch attention state with the session's compressed sources
//!   and the stashed layer-20 window runs layers 20–39 on the 128 rows,
//!   exactly as the step would have; its windows replace the image's, a fresh
//!   DSpark state observes the rows for the sidecar, and the image is
//!   published.
//!
//! When the store cannot be held (the asynchronous store declined, the key is
//! already stored or in flight) the pass runs at the store point instead
//! (`inline`), on the live state, which is then the state the step would have
//! left. Only a single resident request defers (no share, lanes, images,
//! idle replays); `docs/notes` lists what is not covered.
use anyhow::{ensure, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

use crate::runtime::Dev;

/// The boot reader's parse: exactly `1` enables; unset, empty or `0` is off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `WW_DEFER_CHECKPOINT_DECODER` now: the runtime value when `/admin/flags`
/// set one, else the boot environment.
pub(crate) fn enabled() -> bool {
    if let Some(on) = crate::runtime_flags::DEFER_CHECKPOINT_DECODER.flag() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(crate::env::var("WW_DEFER_CHECKPOINT_DECODER").ok().as_deref()))
}

/// The rows a store-point step keeps through the decoder layers (batch.rs).
pub(crate) const RETAIN: usize = 128;

/// Held snapshot images (bytes) above which a store point runs its decoder
/// pass in the step as before: a held image lives from its store point to
/// the first token (196k prompts hold ~1.4 GB).
pub(crate) const HOLD_BYTES: usize = 2048 << 20;

/// What a deferred store-point step keeps for its decoder pass. All buffers
/// are on the layer-20 device; `end` is the store point.
pub(crate) struct DecoderStash {
    pub end: usize,
    /// The step's first position (its view of the expert cache, `prefill_apply`).
    pub chunk_pos: usize,
    /// h, mix and the attention input x of layer 20, the step's last
    /// `RETAIN` rows (after the layer-20 hand-off and the attention prepare).
    pub h: Dev,
    pub mix: Dev,
    pub x: Dev,
    /// The packed layer-20 window rows the step's source write put into the
    /// ring (`attention::write_last_source`), ending at `end`.
    pub packed: Dev,
    /// The store at `end` was issued and its image is held by the model.
    pub issued: bool,
}

/// A store image held until its decoder pass (`Model::defer_flush`). The
/// held bytes count against `HOLD_BYTES` until it drops.
pub(crate) struct Held {
    /// The session (`Session::arrival`) and the store point.
    pub arrival: u64,
    pub pos: usize,
    pub key: crate::prefix::Key,
    pub ram_only: bool,
    pub bytes: usize,
    pub image: std::sync::mpsc::Receiver<Result<Vec<u8>>>,
}

impl Held {
    pub(crate) fn new(
        arrival: u64,
        pos: usize,
        key: crate::prefix::Key,
        ram_only: bool,
        bytes: usize,
        image: std::sync::mpsc::Receiver<Result<Vec<u8>>>,
    ) -> Self {
        hold(bytes);
        count(HELD, 1);
        Self { arrival, pos, key, ram_only, bytes, image }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        release(self.bytes);
    }
}

/// Whether a store-point step may defer its decoder pass: the step itself
/// (bounded replay, more than `RETAIN` rows, decoder on, not the last step,
/// ending at a store point) and the next one (more than `RETAIN` rows under
/// bounded replay: its layer-20 write drops the decoder windows, so nothing
/// but the snapshot reads them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn deferrable(
    replay: bool,
    rows: usize,
    skip_decoder: bool,
    last: bool,
    ends_at_store_point: bool,
    next_rows: usize,
    next_replay: bool,
) -> bool {
    replay && rows > RETAIN && !skip_decoder && !last && ends_at_store_point && next_replay && next_rows > RETAIN
}

/// Byte range of the decoder layers' windows (layers 20–39) in an
/// `encode_snapshot(pos)` image: the 16-byte header, then 40 windows of
/// `min(pos, 127)` rows of `row_bytes` each (`attention::WINDOW_ROW_BYTES`).
pub(crate) fn decoder_window_range(pos: usize, row_bytes: usize) -> (usize, usize) {
    let window = pos.min(crate::attention::WINDOW - 1) * row_bytes;
    let first = crate::attention::FIRST_LOCAL_DECODER - 1;
    (16 + first * window, (40 - first) * window)
}

/// Replace the decoder windows of a held image with the pass's rows.
pub(crate) fn patch_windows(image: &mut [u8], pos: usize, row_bytes: usize, rows: &[u8]) -> Result<()> {
    let (offset, len) = decoder_window_range(pos, row_bytes);
    ensure!(rows.len() == len, "deferred decoder windows: {} bytes for {len}", rows.len());
    ensure!(image.len() >= offset + len, "deferred decoder image too short");
    ensure!(&image[..8] == b"DS4ATT01" && image[8..16] == (pos as u64).to_le_bytes(), "deferred decoder image header");
    image[offset..offset + len].copy_from_slice(rows);
    Ok(())
}

pub(crate) const STEPS: usize = 0;
pub(crate) const HELD: usize = 1;
pub(crate) const PASSES: usize = 2;
pub(crate) const INLINE: usize = 3;
pub(crate) const PUBLISHED: usize = 4;
pub(crate) const DROPPED: usize = 5;
pub(crate) const SKIPPED_STORED: usize = 6;
static COUNTERS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static HELD_NOW: AtomicU64 = AtomicU64::new(0);
static HELD_PEAK: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);
static USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn count(index: usize, n: u64) {
    USED.store(true, Relaxed);
    COUNTERS[index].fetch_add(n, Relaxed);
}
pub(crate) fn pass_time(ns: u64) {
    PASS_NS.fetch_add(ns, Relaxed);
}
pub(crate) fn held_bytes() -> usize {
    HELD_NOW.load(Relaxed) as usize
}
pub(crate) fn hold(bytes: usize) {
    let now = HELD_NOW.fetch_add(bytes as u64, Relaxed) + bytes as u64;
    HELD_PEAK.fetch_max(now, Relaxed);
}
pub(crate) fn release(bytes: usize) {
    HELD_NOW.fetch_sub(bytes as u64, Relaxed);
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Stats {
    /// Store-point steps that ran without their decoder pass.
    pub defer_decoder_steps: u64,
    /// Their store images held until the pass.
    pub defer_decoder_held: u64,
    /// Decoder passes run after the prompt (images patched and published).
    pub defer_decoder_passes: u64,
    /// Decoder passes run at the store point instead (the store could not be held).
    pub defer_decoder_inline: u64,
    /// Held images published.
    pub defer_decoder_published: u64,
    /// Stashes or held images dropped (the request ended before the pass, or a rotation).
    pub defer_decoder_dropped: u64,
    /// Store points whose key was already stored: no pass needed.
    pub defer_decoder_skipped_stored: u64,
    /// Bytes of held images now and at most.
    pub defer_decoder_held_bytes: u64,
    pub defer_decoder_held_peak_bytes: u64,
    /// Wall time of the deferred passes (ms), off the first-token path.
    pub defer_decoder_pass_ms: f64,
}

/// `/metrics` (top level); `None` until the flag was first used.
pub(crate) fn stats() -> Option<Stats> {
    if !USED.load(Relaxed) {
        return None;
    }
    let c = |i: usize| COUNTERS[i].load(Relaxed);
    Some(Stats {
        defer_decoder_steps: c(STEPS),
        defer_decoder_held: c(HELD),
        defer_decoder_passes: c(PASSES),
        defer_decoder_inline: c(INLINE),
        defer_decoder_published: c(PUBLISHED),
        defer_decoder_dropped: c(DROPPED),
        defer_decoder_skipped_stored: c(SKIPPED_STORED),
        defer_decoder_held_bytes: HELD_NOW.load(Relaxed),
        defer_decoder_held_peak_bytes: HELD_PEAK.load(Relaxed),
        defer_decoder_pass_ms: PASS_NS.load(Relaxed) as f64 / 1e6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_only_one() {
        assert!(parse(Some("1")));
        for v in [None, Some(""), Some("0"), Some("2"), Some("on")] {
            assert!(!parse(v));
        }
    }

    #[test]
    fn deferrable_needs_a_bounded_store_point_step_followed_by_a_bounded_step() {
        assert!(deferrable(true, 12288, false, false, true, 12288, true));
        assert!(deferrable(true, 12288, false, false, true, 129, true));
        // the next step reads the decoder windows (a tail of at most 128 rows)
        assert!(!deferrable(true, 12288, false, false, true, 128, true));
        assert!(!deferrable(true, 12288, false, false, true, 18, true));
        // not a store point, a skip step, the last step, no bounded replay, a short step
        assert!(!deferrable(true, 12288, false, false, false, 12288, true));
        assert!(!deferrable(true, 12288, true, false, true, 12288, true));
        assert!(!deferrable(true, 12288, false, true, true, 12288, true));
        assert!(!deferrable(false, 12288, false, false, true, 12288, false));
        assert!(!deferrable(true, 128, false, false, true, 12288, true));
    }

    #[test]
    fn patch_replaces_exactly_the_decoder_windows() {
        let row = 8;
        let pos = 12288;
        let window = 127 * row;
        let mut image = vec![7u8; 16 + 40 * window + 100];
        image[..8].copy_from_slice(b"DS4ATT01");
        image[8..16].copy_from_slice(&(pos as u64).to_le_bytes());
        let (offset, len) = decoder_window_range(pos, row);
        assert_eq!((offset, len), (16 + 20 * window, 20 * window));
        let rows = vec![1u8; len];
        patch_windows(&mut image, pos, row, &rows).unwrap();
        assert!(image[16..offset].iter().all(|&b| b == 7));
        assert!(image[offset..offset + len].iter().all(|&b| b == 1));
        assert!(image[offset + len..].iter().all(|&b| b == 7));
        // wrong length, wrong position
        assert!(patch_windows(&mut image, pos, row, &rows[1..]).is_err());
        assert!(patch_windows(&mut image, pos + 64, row, &rows).is_err());
    }

    #[test]
    fn a_short_position_has_short_windows() {
        let (offset, len) = decoder_window_range(64, 8);
        assert_eq!((offset, len), (16 + 20 * 64 * 8, 20 * 64 * 8));
    }
}
