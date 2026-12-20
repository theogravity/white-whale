//! `WW_PREFILL_INTERLEAVE` (runtime-switchable, default off): decode-priority
//! prefill interleave (docs/notes/prefill-interleave-decode-priority-2026-12-10.md,
//! revival: docs/notes/interleave-revival-2026-12-19.md).
//!
//! Without the flag a scheduler step runs each prefilling session's prompt
//! chunk whole (up to `--chunk-size` rows through all 40 layers, ~0.9-1.2 s
//! at ~50k) and then the decode group, so every decoding session gets one
//! round per chunk. With the flag on, a chunk that runs while at least one
//! other session decodes is cut into slices **along the layers**: the step
//! runs layers `[a, b)` of the chunk, pauses (h, mix and the per-chunk state
//! stay on the session), runs the decode group, and the next step resumes at
//! layer `b`.
//!
//! The rows of a step are never split. Splitting a chunk's rows (12,288 into
//! 3 x 4,096) would change the matrix shapes every row-count-dependent choice
//! is made from (round 55: BF16 compressor projections give different values
//! for different row counts; also the MXFP8 tile / cuBLASLt choice, the MoE
//! split-K plan and the prompt indexer tiles), and it would do so only when
//! another session happens to decode, so greedy outputs and the prefix tier's
//! chunk-multiple snapshots would depend on concurrency. A layer slice runs
//! the same kernels on the same rows in the same order; only the wall-clock
//! gap between two layers changes. **The split rule:** a chunk may be cut
//! only at the top of a layer (never inside one, never across rows), only
//! before layer 21 under bounded replay or a decoder skip (`work_layers`),
//! and only for a chunk without image rows (its routing mask is per chunk).
//!
//! `WW_PREFILL_INTERLEAVE_ROWS` is a *row-equivalent work budget*: a chunk
//! of `n` rows gets `ceil(n / ROWS)` layer slices (a full chunk exactly
//! `chunk / ROWS`, which is why the value must divide the chunk).
//! `WW_PREFILL_INTERLEAVE_MAX_DELAY_MS` caps the time **one chunk** spends
//! paused (2026-12-19: per chunk; it was per prompt, and the prompt's budget
//! ran out inside its first chunk at ROWS 1024, so 45-58 % of chunks ran
//! whole in session F).
//!
//! Everything here is host policy decided per step; the GPU side lives in
//! `Model::prefill_slice` (`src/model.rs`) and the resumable layer loop
//! (`LayerCursor`, `src/batch.rs`).
use serde::Serialize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Duration;

/// Backbone layers of one forward.
pub(crate) const LAYERS: usize = 40;
/// Default row-equivalent size of one slice.
pub(crate) const DEFAULT_ROWS: usize = 4096;
/// Slices are whole multiples of this many rows.
pub(crate) const ROWS_ALIGN: usize = 64;
/// Largest accepted slice (the largest chunk the engine accepts).
pub(crate) const MAX_ROWS: usize = 16384;
/// Default cap on the time one chunk spends paused.
pub(crate) const DEFAULT_MAX_DELAY_MS: u64 = 250;
pub(crate) const MAX_DELAY_LIMIT_MS: u64 = 60_000;

fn digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 6 && s.bytes().all(|b| b.is_ascii_digit())
}

/// `WW_PREFILL_INTERLEAVE`: unset or `0` = off, `1` = on.
pub(crate) fn parse_on(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("WW_PREFILL_INTERLEAVE must be 0 or 1, got {other:?}")),
    }
}

/// `WW_PREFILL_INTERLEAVE_ROWS`: a multiple of 64 in 64..=16384 that divides
/// the chunk (`chunk` = `None` before the boot recorded it: the divisibility
/// check is skipped). Unset = 4096.
pub(crate) fn parse_rows(v: Option<&str>, chunk: Option<usize>) -> Result<usize, String> {
    let Some(s) = v else { return Ok(DEFAULT_ROWS) };
    let rows = Some(s)
        .filter(|s| digits(s))
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&r| (ROWS_ALIGN..=MAX_ROWS).contains(&r) && r % ROWS_ALIGN == 0)
        .ok_or_else(|| format!("WW_PREFILL_INTERLEAVE_ROWS must be a multiple of 64 in 64..=16384, got {s:?}"))?;
    if let Some(chunk) = chunk {
        if chunk % rows != 0 {
            return Err(format!(
                "WW_PREFILL_INTERLEAVE_ROWS={rows} must divide the prompt chunk ({chunk} rows)"
            ));
        }
    }
    Ok(rows)
}

/// `WW_PREFILL_INTERLEAVE_MAX_DELAY_MS`: decimal milliseconds in
/// 0..=60000 (0 = never pause). Unset = 250.
pub(crate) fn parse_max_delay(v: Option<&str>) -> Result<u64, String> {
    let Some(s) = v else { return Ok(DEFAULT_MAX_DELAY_MS) };
    Some(s)
        .filter(|s| digits(s))
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&ms| ms <= MAX_DELAY_LIMIT_MS)
        .ok_or_else(|| format!("WW_PREFILL_INTERLEAVE_MAX_DELAY_MS must be 0..=60000 milliseconds, got {s:?}"))
}

/// The prompt chunk of this boot (`Model::open`), for the runtime check of
/// `WW_PREFILL_INTERLEAVE_ROWS`.
static BOOT_CHUNK: OnceLock<usize> = OnceLock::new();

/// Runtime validator of `WW_PREFILL_INTERLEAVE_ROWS` (`/admin/flags`).
pub(crate) fn valid_rows(v: &str) -> bool {
    parse_rows(Some(v), BOOT_CHUNK.get().copied()).is_ok()
}
pub(crate) fn encode_rows(v: Option<&str>) -> u64 {
    parse_rows(v, BOOT_CHUNK.get().copied()).unwrap_or(DEFAULT_ROWS) as u64
}
pub(crate) fn valid_max_delay(v: &str) -> bool {
    parse_max_delay(Some(v)).is_ok()
}
pub(crate) fn encode_max_delay(v: Option<&str>) -> u64 {
    parse_max_delay(v).unwrap_or(DEFAULT_MAX_DELAY_MS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub on: bool,
    /// Row-equivalent size of one slice.
    pub rows: usize,
    /// Cap on the time one chunk spends paused.
    pub max_delay: Duration,
}

struct Boot {
    config: Config,
    /// Unset ROWS whose default does not divide the chunk: whole chunks only.
    rows_unusable: bool,
}
fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name: &str| crate::env::var(name).ok();
        let chunk = BOOT_CHUNK.get().copied();
        let raw_rows = var("WW_PREFILL_INTERLEAVE_ROWS");
        // `validate_env` failed the boot on a bad value; tests read here.
        let rows = parse_rows(raw_rows.as_deref(), chunk).unwrap_or(DEFAULT_ROWS);
        Boot {
            config: Config {
                on: parse_on(var("WW_PREFILL_INTERLEAVE").as_deref()).unwrap_or(false),
                rows,
                max_delay: Duration::from_millis(
                    parse_max_delay(var("WW_PREFILL_INTERLEAVE_MAX_DELAY_MS").as_deref())
                        .unwrap_or(DEFAULT_MAX_DELAY_MS),
                ),
            },
            rows_unusable: raw_rows.is_none() && chunk.is_some_and(|c| c % rows != 0),
        }
    })
}

/// Fail the boot on a malformed value and record the chunk (`Model::open`).
/// An explicit `WW_PREFILL_INTERLEAVE_ROWS` must divide `chunk`; the unset
/// default that does not divide it only disables slicing (boot line).
pub(crate) fn validate_env(chunk: usize) -> anyhow::Result<()> {
    let _ = BOOT_CHUNK.set(chunk);
    let var = |name: &str| crate::env::var(name).ok();
    parse_on(var("WW_PREFILL_INTERLEAVE").as_deref()).map_err(anyhow::Error::msg)?;
    if let Some(rows) = var("WW_PREFILL_INTERLEAVE_ROWS") {
        parse_rows(Some(&rows), Some(chunk)).map_err(anyhow::Error::msg)?;
    }
    parse_max_delay(var("WW_PREFILL_INTERLEAVE_MAX_DELAY_MS").as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with the flag on at boot.
pub(crate) fn boot_line() -> Option<String> {
    let b = boot();
    b.config.on.then(|| {
        if b.rows_unusable {
            format!(
                "prefill interleave: on, but the default {DEFAULT_ROWS}-row slice does not divide the chunk: \
                 whole chunks until WW_PREFILL_INTERLEAVE_ROWS is set"
            )
        } else {
            format!(
                "prefill interleave: on (layer slices of ~{} rows of work, pauses capped at {} ms per chunk)",
                b.config.rows,
                b.config.max_delay.as_millis()
            )
        }
    })
}

/// The values in effect: a runtime override wins over the boot environment.
pub(crate) fn current() -> Config {
    use crate::runtime_flags::{PREFILL_INTERLEAVE, PREFILL_INTERLEAVE_MAX_DELAY_MS, PREFILL_INTERLEAVE_ROWS};
    let b = boot();
    let rows = PREFILL_INTERLEAVE_ROWS.get().map(|v| v as usize);
    Config {
        on: PREFILL_INTERLEAVE.flag().unwrap_or(b.config.on) && (rows.is_some() || !b.rows_unusable),
        rows: rows.unwrap_or(b.config.rows),
        max_delay: PREFILL_INTERLEAVE_MAX_DELAY_MS
            .get()
            .map_or(b.config.max_delay, Duration::from_millis),
    }
}

/// What the scheduler knows about one step (read once per step).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepContext {
    pub config: Config,
    /// Sessions that verify (decode) in this step.
    pub decoders: usize,
    /// The boot's prompt chunk (`--chunk-size`): the budget of rows that
    /// paused chunks may hold together (one full chunk's activations).
    pub chunk: usize,
    /// The engine path can pause a chunk: not the boot warm-up, not two
    /// prompt lanes (`WW_PROMPT_LANES=2`), not the two-chunk pipeline
    /// (`WW_PIPELINE_PREFILL`).
    pub path_ok: bool,
}

/// Why a chunk runs (or finishes) whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Whole {
    /// Flag off.
    Off,
    /// No session decodes in this step: nothing to yield to.
    NoDecoder,
    /// The engine path cannot pause (`StepContext::path_ok`), or the chunk
    /// cannot (image rows: its routing mask is per chunk).
    Path,
    /// Other prompts' paused chunks plus this one would hold more rows than
    /// one full chunk (the activation budget, `StepContext::chunk`).
    OtherPrompt,
    /// The chunk already waited `max_delay` in pauses.
    DelayCap,
    /// The chunk is one slice's worth of rows or less.
    Small,
}
impl Whole {
    /// Counted as a fallback: the chunk could have yielded to a decoder but
    /// did not.
    pub(crate) fn is_fallback(self) -> bool {
        matches!(self, Self::Path | Self::OtherPrompt | Self::DelayCap)
    }
}

fn refusal(ctx: &StepContext, delay: Duration) -> Option<Whole> {
    if !ctx.config.on {
        Some(Whole::Off)
    } else if ctx.decoders == 0 {
        Some(Whole::NoDecoder)
    } else if !ctx.path_ok {
        Some(Whole::Path)
    } else if delay >= ctx.config.max_delay {
        Some(Whole::DelayCap)
    } else {
        None
    }
}

/// The layers before which a chunk of `rows` rows pauses: `ceil(rows /
/// per_slice)` slices (at most `work_layers`) over the layers that run on all
/// of the chunk's rows (`0..work_layers`), cut at `i * work_layers / slices`.
/// Strictly ascending, each in `1..work_layers`; empty = one slice (whole).
pub(crate) fn pause_points(rows: usize, per_slice: usize, work_layers: usize) -> Vec<usize> {
    let work_layers = work_layers.min(LAYERS);
    if work_layers < 2 {
        return Vec::new();
    }
    let slices = rows.div_ceil(per_slice.max(1)).clamp(1, work_layers);
    (1..slices).map(|i| i * work_layers / slices).collect()
}

/// A chunk at its start: its pause points, or why it runs whole.
/// `chunk_ok` = the chunk itself can pause (no image rows); `paused_rows` =
/// the rows of other sessions' chunks paused now. Several prompts' chunks may
/// be sliced in one step (2026-12-19; it was one prompt per step, which sent
/// every step with two prefilling clients to whole chunks) as long as the
/// paused chunks together hold at most one full chunk's rows. A chunk too
/// small to slice is `Small`, never a counted fallback.
pub(crate) fn start(
    ctx: &StepContext,
    rows: usize,
    work_layers: usize,
    chunk_ok: bool,
    paused_rows: usize,
) -> Result<Vec<usize>, Whole> {
    let points = pause_points(rows, ctx.config.rows, work_layers);
    let why = refusal(ctx, Duration::ZERO)
        .or((!chunk_ok).then_some(Whole::Path))
        .or((paused_rows + rows > ctx.chunk).then_some(Whole::OtherPrompt));
    match why {
        Some(why) if !why.is_fallback() => Err(why),
        _ if points.is_empty() => Err(Whole::Small),
        Some(why) => Err(why),
        None => Ok(points),
    }
}

/// A paused chunk at the start of its next slice (`next` indexes `points`,
/// `delay` = the time this chunk has spent paused): the layer this slice
/// stops before (`LAYERS` = the rest of the chunk), and why the rest runs
/// whole when it does so early. The plan never changes mid-chunk: a runtime
/// change of `ROWS` applies from the next chunk. A paused chunk keeps its
/// slices when other prompts start (it holds its activations already).
pub(crate) fn next_stop(ctx: &StepContext, points: &[usize], next: usize, delay: Duration) -> (usize, Option<Whole>) {
    let Some(&stop) = points.get(next) else {
        return (LAYERS, None);
    };
    match refusal(ctx, delay) {
        Some(why) => (LAYERS, Some(why)),
        None => (stop, None),
    }
}

/// This prompt's interleave record (the request's `prefill tokens=` line).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PromptStats {
    /// Slices issued for chunks that paused at least once.
    pub slices: u32,
    /// Pauses (one decode round each).
    pub yields: u32,
    /// Chunks that ran or finished whole although a decoder was waiting.
    pub fallbacks: u32,
    /// Wall time spent paused (all chunks).
    pub delay: Duration,
}
impl PromptStats {
    /// Empty unless the prompt took part (the line is unchanged otherwise).
    pub(crate) fn log_suffix(&self) -> String {
        if self.slices == 0 && self.fallbacks == 0 {
            return String::new();
        }
        format!(
            " interleave_slices={} yields={} delay_ms={:.0} fallback_chunks={}",
            self.slices,
            self.yields,
            self.delay.as_secs_f64() * 1e3,
            self.fallbacks
        )
    }
}

/// Paused chunks alive (any session, resident or not): while one exists a
/// prompt is in progress for the step-start housekeeping (rank-shard drop,
/// pool trim, prompt buffer release).
static LIVE: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn live() -> usize {
    LIVE.load(Relaxed)
}
/// Held by a paused chunk.
pub(crate) struct Live(());
impl Live {
    pub(crate) fn new() -> Self {
        LIVE.fetch_add(1, Relaxed);
        Self(())
    }
}
impl Drop for Live {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Relaxed);
    }
}

/// `/metrics` `prefill_interleave` (present while the flag is on, or once
/// anything was counted). The fallback rate is
/// `fallback_whole_chunks / eligible_chunks`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Counts {
    /// Steps that issued a slice of a paused-or-pausing chunk while at least
    /// one session decoded.
    pub rounds: u64,
    /// Chunks that started while a session decoded and had more than one
    /// slice's worth of rows: the chunks the lever could cut.
    pub eligible_chunks: u64,
    /// Chunks that paused at least once.
    pub chunks: u64,
    /// Slices issued for those chunks.
    pub subchunks: u64,
    /// Decode rounds run while a chunk was paused (= pauses).
    pub yielded_decode_steps: u64,
    /// Eligible chunks that ran whole from their start (the paused-rows
    /// budget, a path or chunk that cannot pause, a zero delay cap).
    pub fallback_whole_chunks: u64,
    /// Paused chunks whose remaining layers ran in one step although a
    /// decoder was waiting (delay cap, the path).
    pub fallback_finished_early: u64,
    /// By reason, over both kinds of fallback.
    pub fallback_delay_cap: u64,
    pub fallback_other_prompt: u64,
    pub fallback_path: u64,
    /// Total wall time chunks spent paused.
    pub delay_ms: f64,
}

static ROUNDS: AtomicU64 = AtomicU64::new(0);
static ELIGIBLE: AtomicU64 = AtomicU64::new(0);
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static SUBCHUNKS: AtomicU64 = AtomicU64::new(0);
static YIELDS: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static FALLBACK_EARLY: AtomicU64 = AtomicU64::new(0);
static FALLBACK_CAP: AtomicU64 = AtomicU64::new(0);
static FALLBACK_OTHER: AtomicU64 = AtomicU64::new(0);
static FALLBACK_PATH: AtomicU64 = AtomicU64::new(0);
static DELAY_US: AtomicU64 = AtomicU64::new(0);

/// Adds a fallback to `counts` (the fake engine in the tests and the
/// process-wide counters share this rule). `early`: a paused chunk finished
/// whole; otherwise an eligible chunk ran whole from its start.
pub(crate) fn tally_fallback(counts: &mut Counts, why: Whole, early: bool) {
    if !why.is_fallback() {
        return;
    }
    if early {
        counts.fallback_finished_early += 1;
    } else {
        counts.fallback_whole_chunks += 1;
    }
    match why {
        Whole::DelayCap => counts.fallback_delay_cap += 1,
        Whole::OtherPrompt => counts.fallback_other_prompt += 1,
        Whole::Path => counts.fallback_path += 1,
        _ => {}
    }
}

/// Whether a chunk start counts as eligible: a decoder was waiting and the
/// chunk had more than one slice's worth of rows (with the flag on).
pub(crate) fn eligible(result: &Result<Vec<usize>, Whole>) -> bool {
    match result {
        Ok(_) => true,
        Err(why) => why.is_fallback(),
    }
}

pub(crate) mod count {
    use super::*;
    /// One slice issued (`decoders`: sessions decoding in its step;
    /// `first`: the chunk's first slice).
    pub(crate) fn slice(decoders: usize, first: bool) {
        SUBCHUNKS.fetch_add(1, Relaxed);
        if first {
            CHUNKS.fetch_add(1, Relaxed);
        }
        if decoders > 0 {
            ROUNDS.fetch_add(1, Relaxed);
        }
    }
    pub(crate) fn eligible() {
        ELIGIBLE.fetch_add(1, Relaxed);
    }
    pub(crate) fn pause() {
        YIELDS.fetch_add(1, Relaxed);
    }
    pub(crate) fn resumed(paused: Duration) {
        DELAY_US.fetch_add(paused.as_micros() as u64, Relaxed);
    }
    pub(crate) fn whole(why: Whole, early: bool) {
        let mut c = Counts::default();
        tally_fallback(&mut c, why, early);
        for (cell, n) in [
            (&FALLBACK, c.fallback_whole_chunks),
            (&FALLBACK_EARLY, c.fallback_finished_early),
            (&FALLBACK_CAP, c.fallback_delay_cap),
            (&FALLBACK_OTHER, c.fallback_other_prompt),
            (&FALLBACK_PATH, c.fallback_path),
        ] {
            if n > 0 {
                cell.fetch_add(n, Relaxed);
            }
        }
    }
}

pub(crate) fn stats() -> Option<Counts> {
    let c = Counts {
        rounds: ROUNDS.load(Relaxed),
        eligible_chunks: ELIGIBLE.load(Relaxed),
        chunks: CHUNKS.load(Relaxed),
        subchunks: SUBCHUNKS.load(Relaxed),
        yielded_decode_steps: YIELDS.load(Relaxed),
        fallback_whole_chunks: FALLBACK.load(Relaxed),
        fallback_finished_early: FALLBACK_EARLY.load(Relaxed),
        fallback_delay_cap: FALLBACK_CAP.load(Relaxed),
        fallback_other_prompt: FALLBACK_OTHER.load(Relaxed),
        fallback_path: FALLBACK_PATH.load(Relaxed),
        delay_ms: DELAY_US.load(Relaxed) as f64 / 1e3,
    };
    (current().on || c != Counts::default()).then_some(c)
}

#[cfg(test)]
#[path = "prefill_interleave_tests.rs"]
mod tests;
