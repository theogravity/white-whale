//! `WW_PREFIX_TURN_STEPS=1` (default off): turn-boundary tail steps
//! (docs/notes/turn-ttft-sub-grid-2026-12-11.md, option 1, and its review).
//!
//! Cold prefill of a prompt ends a step at every chunk multiple up to its
//! last full chunk (`last_compute`), then runs `[last_compute, last_prefix)`
//! as one step. An agent's next, longer prompt P_k+1 therefore can not restore
//! the snapshot its previous request P_k stored at P_k's `last_prefix` (=
//! P_k's generation prompt, `<｜Assistant｜><think>`): that position lies
//! inside P_k+1's single tail step, and a restore is identical to cold only
//! at a cold step end (round 55).
//!
//! With this flag cold prefill also ends a step ("clip") at assistant starts
//! inside the last chunk: B = floor64(index of the token after
//! `<｜Assistant｜>`), chosen greedily from `last_compute` with a minimum gap
//! (`WW_PREFIX_TURN_MIN_GAP`, default 1,024 rows), strictly between
//! `last_compute` and `last_prefix`. P_k's `last_prefix` is exactly its last
//! assistant start, so in P_k+1 it is a clip (when the gap allows), the
//! steps below it are the same greedy clips over the same tokens, and P_k+1
//! restores it and recomputes only P_k's output plus the new message.
//!
//! - Clips are **horizons** (step ends, decoder tail kept, DSpark observed)
//!   but **not store points**: they live in `Session::clips`, apart from
//!   `Session::points`, which every store, share extent and pin decision
//!   reads. The snapshot restored at a clip is the one P_k stored at its own
//!   `last_prefix` (already stored today).
//! - Prefix-stable: whether B is a clip depends only on the tokens before B
//!   and the chunk multiple below it, so every prompt sharing a prefix runs the
//!   same steps up to its last clip.
//! - Namespace: a turn-step state differs from a one-step tail wherever clips
//!   exist, so the snapshot keys gain a component (`namespace`, with the
//!   gap); a value flip never restores across schedules.
//! - Needs an active `WW_PREFIX_GRID` (the grid's identity conditions).
//! - Runtime-switchable through `/admin/flags`, idle engine only (no resident
//!   or waiting session): the model adopts the new value at its next
//!   admission (`Model::sync_turn_steps`), so every session runs, stores and
//!   restores under one schedule and namespace.
use anyhow::{bail, ensure, Context, Result};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};

use crate::prefix::PREFIX_BLOCK_TOKENS;

/// `WW_PREFIX_TURN_MIN_GAP` default (rows between consecutive clips, and from
/// `last_compute` to the first one).
pub(crate) const MIN_GAP_DEFAULT: usize = 1024;
/// At least 128: every clip step then has >= 128 rows (the DSpark window is
/// fully observed in the step ending at a clip).
pub(crate) const MIN_GAP_MIN: usize = 128;
/// The largest prefill chunk (`Model::open`).
pub(crate) const MIN_GAP_MAX: usize = 16384;
/// The chat template's assistant-turn control token (src/chat.rs `ASSISTANT`).
pub(crate) const ASSISTANT: &str = "<｜Assistant｜>";

pub(crate) fn parse_on(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_TURN_STEPS must be 0 or 1, got {other:?}"),
    }
}

/// `WW_PREFIX_TURN_END_GAP`: `None` (unset or empty) = the end clips use the
/// start gap (`WW_PREFIX_TURN_MIN_GAP`), as before the flag existed; else
/// the least rows from the previous step end to an assistant-end clip.
pub(crate) fn parse_end_gap(v: Option<&str>) -> Result<Option<usize>> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(None),
        Some(v) => {
            ensure!(!v.starts_with('+'), "WW_PREFIX_TURN_END_GAP must be an integer, got {v:?}");
            let n: usize = v.parse().with_context(|| format!("WW_PREFIX_TURN_END_GAP must be an integer, got {v:?}"))?;
            ensure!(
                (MIN_GAP_MIN..=MIN_GAP_MAX).contains(&n),
                "WW_PREFIX_TURN_END_GAP must be between {MIN_GAP_MIN} and {MIN_GAP_MAX}, got {n}"
            );
            Ok(Some(n))
        }
    }
}

pub(crate) fn parse_gap(v: Option<&str>) -> Result<usize> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(MIN_GAP_DEFAULT),
        Some(v) => {
            ensure!(!v.starts_with('+'), "WW_PREFIX_TURN_MIN_GAP must be an integer, got {v:?}");
            let n: usize = v.parse().with_context(|| format!("WW_PREFIX_TURN_MIN_GAP must be an integer, got {v:?}"))?;
            ensure!(
                (MIN_GAP_MIN..=MIN_GAP_MAX).contains(&n),
                "WW_PREFIX_TURN_MIN_GAP must be between {MIN_GAP_MIN} and {MIN_GAP_MAX}, got {n}"
            );
            Ok(n)
        }
    }
}

/// `/admin/flags` validators and cell codes (src/runtime_flags.rs).
pub(crate) fn valid_on(v: &str) -> bool {
    matches!(v, "0" | "1")
}
pub(crate) fn valid_gap(v: &str) -> bool {
    parse_gap(Some(v)).is_ok()
}
pub(crate) fn encode_gap(v: Option<&str>) -> u64 {
    parse_gap(v).unwrap_or(MIN_GAP_DEFAULT) as u64
}
/// `WW_PREFIX_TURN_END_GAP`: empty (follow the start gap) or a gap.
pub(crate) fn valid_end_gap(v: &str) -> bool {
    parse_end_gap(Some(v)).is_ok()
}
/// Cell code: 0 = follow the start gap, else the gap.
pub(crate) fn encode_end_gap(v: Option<&str>) -> u64 {
    parse_end_gap(v).ok().flatten().unwrap_or(0) as u64
}

/// The boot values (environment), parsed once.
fn boot() -> (bool, usize, Option<usize>) {
    static BOOT: OnceLock<(bool, usize, Option<usize>)> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        (
            parse_on(var("WW_PREFIX_TURN_STEPS").as_deref()).unwrap_or(false),
            parse_gap(var("WW_PREFIX_TURN_MIN_GAP").as_deref()).unwrap_or(MIN_GAP_DEFAULT),
            parse_end_gap(var("WW_PREFIX_TURN_END_GAP").as_deref()).unwrap_or(None),
        )
    })
}

/// Fail the boot on a bad value (`Model::open`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_on(var("WW_PREFIX_TURN_STEPS").as_deref())?;
    parse_gap(var("WW_PREFIX_TURN_MIN_GAP").as_deref())?;
    parse_end_gap(var("WW_PREFIX_TURN_END_GAP").as_deref())?;
    Ok(())
}

/// The requested setting now: `None` = off, else the minimum gap. A runtime
/// change (`/admin/flags`) wins over the environment.
pub(crate) fn requested() -> Option<usize> {
    let (on, gap, _) = boot();
    let on = crate::runtime_flags::PREFIX_TURN_STEPS.flag().unwrap_or(on);
    let gap = crate::runtime_flags::PREFIX_TURN_MIN_GAP.get().map_or(gap, |v| v as usize);
    on.then_some(gap)
}

/// `WW_PREFIX_TURN_END_GAP` now: `None` = the end clips use the start gap.
/// A runtime change (`/admin/flags`; cell 0 = follow) wins over the
/// environment.
pub(crate) fn requested_end_gap() -> Option<usize> {
    let (_, _, end) = boot();
    match crate::runtime_flags::PREFIX_TURN_END_GAP.get() {
        Some(0) => None,
        Some(v) => Some(v as usize),
        None => end,
    }
}

/// The end gap a schedule runs with: `requested` (the end-gap setting) when
/// it differs from the start gap `min_gap`, else `None` (one gap, the keys
/// and clips of the pre-flag schedule).
pub(crate) fn distinct_end_gap(min_gap: usize, requested: Option<usize>) -> Option<usize> {
    requested.filter(|&end| end != min_gap)
}

/// The snapshot-key component of an end gap that differs from the start gap
/// (`distinct_end_gap`), appended after `ENDS_NAMESPACE`. Absent otherwise,
/// so the keys of a one-gap schedule are unchanged.
pub(crate) fn end_gap_namespace(end_gap: usize) -> Vec<u8> {
    let mut out = b", end gap ".to_vec();
    out.extend_from_slice(&(end_gap as u64).to_le_bytes());
    out
}

/// The snapshot-key component of a turn-step schedule with gap `min_gap`
/// (`PrefixCache::keys_at`). Absent when the flag is off: keys unchanged.
pub(crate) fn namespace(min_gap: usize) -> Vec<u8> {
    let mut out = b"turn-boundary tail steps v1, min gap ".to_vec();
    out.extend_from_slice(&(min_gap as u64).to_le_bytes());
    out
}

/// `WW_IDLE_OWN_OUTPUT` (src/own_output.rs): the extra key component of a
/// turn-step schedule that also clips at assistant ends (`clips_with` with
/// an end token). Appended after `namespace(gap)`; absent without end clips,
/// so turn-step keys are unchanged while the flag is off.
pub(crate) const ENDS_NAMESPACE: &[u8] = b", assistant-end clips v1";

/// The clips of a prompt (`ids` = the whole prompt): ascending positions
/// strictly between `last_compute` and `last_prefix`, each the 64-token block
/// of an assistant start (`floor64(j + 1)` for `ids[j] == assistant`), the
/// first at least `min_gap` above `last_compute` and each next at least
/// `min_gap` above the previous clip. Empty for prompts without an assistant
/// start in their last chunk (single-turn prompts: their only one is their
/// own generation prompt at `last_prefix`).
#[cfg_attr(not(test), allow(dead_code))] // the engine calls `clips_with`
pub(crate) fn clips(ids: &[u32], chunk: usize, min_gap: usize, assistant: u32) -> Vec<usize> {
    clips_with(ids, chunk, min_gap, assistant, None)
}

/// `clips` with assistant **ends** as candidates too (`WW_IDLE_OWN_OUTPUT`,
/// src/own_output.rs): with `end = Some(eos)` a token `ids[j] == eos`
/// (`<｜end▁of▁sentence｜>`, which the chat template writes after every
/// assistant message of the history) proposes the same position
/// `floor64(j + 1)` an assistant start does. Starts and ends form one
/// ascending candidate list and the greedy gap rule runs over their union,
/// so the selection stays prefix-stable (each candidate depends only on the
/// tokens before it). `end = None`: exactly `clips`.
pub(crate) fn clips_with(ids: &[u32], chunk: usize, min_gap: usize, assistant: u32, end: Option<u32>) -> Vec<usize> {
    clips_gaps(ids, chunk, min_gap, min_gap, assistant, end)
}

/// `clips_with` with its own gap for assistant-end candidates
/// (`WW_PREFIX_TURN_END_GAP`): an assistant start is a clip at least
/// `start_gap` above the previous clip (or `last_compute`), an assistant end
/// at least `end_gap` above it. The greedy rule still runs over the one
/// ascending candidate list, and each decision depends only on the tokens
/// before the candidate and the clips selected before it, so the selection
/// stays prefix-stable. `end_gap == start_gap`: exactly `clips_with`.
pub(crate) fn clips_gaps(
    ids: &[u32],
    chunk: usize,
    start_gap: usize,
    end_gap: usize,
    assistant: u32,
    end: Option<u32>,
) -> Vec<usize> {
    let len = ids.len();
    if len == 0 || chunk == 0 {
        return Vec::new();
    }
    let last_compute = (len - 1) / chunk * chunk;
    let last_prefix = (len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    let mut previous = last_compute;
    let mut out = Vec::new();
    // B > last_compute needs j + 1 >= last_compute + 64 > last_compute.
    for (j, &id) in ids.iter().enumerate().skip(last_compute) {
        if id != assistant && Some(id) != end {
            continue;
        }
        let at = (j + 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        if at >= last_prefix {
            break;
        }
        let gap = if id == assistant { start_gap } else { end_gap };
        if at > last_compute && at >= previous + gap {
            out.push(at);
            previous = at;
        }
    }
    out
}

/// `/metrics` `prefix_grid.turn_*` (src/prefix.rs `grid::stats`): the gap in
/// effect (0 = off) and the clip steps cold prefill ran.
static ACTIVE_GAP: AtomicU64 = AtomicU64::new(0);
static CLIPS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_END_GAP: AtomicU64 = AtomicU64::new(0);

pub(crate) fn publish(gap: Option<usize>) {
    ACTIVE_GAP.store(gap.unwrap_or(0) as u64, Relaxed);
}
pub(crate) fn active_gap() -> u64 {
    ACTIVE_GAP.load(Relaxed)
}
/// `/metrics` `prefix_grid.turn_end_gap`: the distinct end gap in effect
/// (0 = none).
pub(crate) fn publish_end_gap(end_gap: Option<usize>) {
    ACTIVE_END_GAP.store(end_gap.unwrap_or(0) as u64, Relaxed);
}
pub(crate) fn active_end_gap() -> u64 {
    ACTIVE_END_GAP.load(Relaxed)
}
/// A prompt admitted with `n` clips above its restore point (the clip steps
/// it will run).
pub(crate) fn record_clips(n: usize) {
    CLIPS.fetch_add(n as u64, Relaxed);
}
pub(crate) fn clips_run() -> u64 {
    CLIPS.load(Relaxed)
}

#[cfg(test)]
#[path = "prefix_turn_tests.rs"]
mod planner_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = 7;

    /// A prompt of `len` filler tokens with an assistant start (the token
    /// after `<｜Assistant｜>`) at each of `starts`.
    pub(crate) fn prompt(len: usize, starts: &[usize]) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..len as u32).map(|i| 1000 + i % 5000).collect();
        for &s in starts {
            ids[s - 1] = A;
        }
        ids
    }

    #[test]
    fn parse_values() {
        assert!(!parse_on(None).unwrap());
        assert!(!parse_on(Some("0")).unwrap());
        assert!(!parse_on(Some("")).unwrap());
        assert!(parse_on(Some("1")).unwrap());
        assert!(parse_on(Some("yes")).is_err());
        assert!(parse_on(Some("2")).is_err());
        assert_eq!(parse_gap(None).unwrap(), 1024);
        assert_eq!(parse_gap(Some("")).unwrap(), 1024);
        assert_eq!(parse_gap(Some("512")).unwrap(), 512);
        assert_eq!(parse_gap(Some("128")).unwrap(), 128);
        assert_eq!(parse_gap(Some("16384")).unwrap(), 16384);
        for bad in ["127", "16385", "0", "-1", "+512", "1k", "1.5"] {
            assert!(parse_gap(Some(bad)).is_err(), "{bad}");
            assert!(!valid_gap(bad), "{bad}");
        }
        assert!(valid_on("0") && valid_on("1") && !valid_on("") && !valid_on("true"));
        assert_eq!(encode_gap(None), 1024);
        assert_eq!(encode_gap(Some("2048")), 2048);
    }

    #[test]
    fn namespace_includes_the_gap() {
        assert_ne!(namespace(1024), namespace(512));
        assert_eq!(namespace(1024), namespace(1024));
    }

    #[test]
    fn clips_are_assistant_starts_between_last_compute_and_last_prefix() {
        let chunk = 12288;
        // 40k prompt: last_compute 36,864, last_prefix 39,936.
        let ids = prompt(40_000, &[1000, 30_000, 37_000, 37_500, 38_100, 39_990]);
        // 37,000 -> 36,992 (only 128 above last_compute: below the gap),
        // 38,100 -> 38,080 (1,216 above: a clip), 39,990 -> 39,936 = last_prefix (excluded).
        assert_eq!(clips(&ids, chunk, 1024, A), [38_080]);
        assert_eq!(clips(&ids, chunk, 128, A), [36_992, 37_440, 38_080]);
        // Below last_compute: never (the chunk grid covers those).
        assert!(clips(&prompt(40_000, &[30_000]), chunk, 128, A).is_empty());
        // A single-turn prompt: its only assistant start is its own generation prompt.
        let single = prompt(40_000, &[39_999]);
        assert!(clips(&single, chunk, 128, A).is_empty());
        // Under one chunk: last_compute = 0.
        assert_eq!(clips(&prompt(9000, &[2000, 2100, 5000, 8999]), chunk, 1024, A), [1984, 4992]);
        // Empty / degenerate.
        assert!(clips(&[], chunk, 1024, A).is_empty());
        assert!(clips(&ids, 0, 1024, A).is_empty());
    }

    /// Prefix stability: the clips of a longer prompt below any position X
    /// are the clips of every prompt sharing its first X tokens that also
    /// has X below its own `last_prefix` and the same `last_compute`.
    #[test]
    fn clips_are_prefix_stable() {
        let chunk = 12288;
        let long = prompt(48_000, &[37_100, 37_300, 38_500, 40_000, 41_234, 43_000, 47_000]);
        for gap in [128, 512, 1024, 2048] {
            let full = clips(&long, chunk, gap, A);
            for cut in (36_865..48_000).step_by(97) {
                let short = clips(&long[..cut], chunk, gap, A);
                let last_prefix = (cut - 1) / 64 * 64;
                let expect: Vec<usize> = full.iter().copied().filter(|&c| c < last_prefix).collect();
                assert_eq!(short, expect, "gap {gap} cut {cut}");
            }
        }
    }

    #[test]
    fn parse_end_gap_values() {
        assert_eq!(parse_end_gap(None).unwrap(), None);
        assert_eq!(parse_end_gap(Some("")).unwrap(), None);
        assert_eq!(parse_end_gap(Some(" ")).unwrap(), None);
        assert_eq!(parse_end_gap(Some("1024")).unwrap(), Some(1024));
        assert_eq!(parse_end_gap(Some("128")).unwrap(), Some(128));
        for bad in ["127", "16385", "0", "-1", "+512", "1k"] {
            assert!(parse_end_gap(Some(bad)).is_err(), "{bad}");
            assert!(!valid_end_gap(bad), "{bad}");
        }
        assert!(valid_end_gap("") && valid_end_gap("4096"));
        assert_eq!(encode_end_gap(None), 0);
        assert_eq!(encode_end_gap(Some("")), 0);
        assert_eq!(encode_end_gap(Some("2048")), 2048);
        assert_eq!(distinct_end_gap(256, Some(1024)), Some(1024));
        assert_eq!(distinct_end_gap(1024, Some(1024)), None, "equal gaps: the one-gap schedule");
        assert_eq!(distinct_end_gap(1024, None), None);
        assert_ne!(end_gap_namespace(1024), end_gap_namespace(2048));
    }

    const E: u32 = 9;

    /// A prompt with assistant starts at `starts` and assistant ends (the
    /// token after the end-of-sentence token) at `ends`.
    fn prompt_ends(len: usize, starts: &[usize], ends: &[usize]) -> Vec<u32> {
        let mut ids = prompt(len, starts);
        for &e in ends {
            ids[e - 1] = E;
        }
        ids
    }

    /// `clips_gaps` with equal gaps is `clips_with`; with a larger end gap a
    /// short assistant message's end is no clip while every start is.
    #[test]
    fn end_gap_selects_starts_and_long_ends() {
        let chunk = 12288;
        // Tool loop in the last chunk: starts every 600 rows, ends 300 rows after each start.
        let starts: Vec<usize> = (0..10).map(|i| 37_000 + 600 * i).collect();
        let ends: Vec<usize> = starts.iter().map(|s| s + 300).collect();
        let ids = prompt_ends(44_000, &starts, &ends);
        for gap in [128, 256, 512, 1024] {
            assert_eq!(clips_gaps(&ids, chunk, gap, gap, A, Some(E)), clips_with(&ids, chunk, gap, A, Some(E)));
        }
        let mixed = clips_gaps(&ids, chunk, 256, 1024, A, Some(E));
        let start_blocks: Vec<usize> = starts.iter().map(|s| s / 64 * 64).collect();
        assert!(mixed.iter().all(|c| start_blocks.contains(c)), "no short end is a clip: {mixed:?}");
        // The one-gap rule at 256 clips ends as well (one more step per tool call).
        let one = clips_with(&ids, chunk, 256, A, Some(E));
        assert!(one.len() > mixed.len(), "{one:?} vs {mixed:?}");
        // A long output (>= the end gap above the previous clip) still gets its end clip.
        let long = prompt_ends(44_000, &[37_200, 39_500], &[38_600]);
        assert_eq!(clips_gaps(&long, chunk, 256, 1024, A, Some(E)), [37_184, 38_592, 39_488]);
    }

    /// Prefix stability with two gaps: the clips of a longer prompt below any
    /// position X are those of every prompt that shares its first X tokens
    /// (X below its own `last_prefix`, same `last_compute`).
    #[test]
    fn clips_gaps_are_prefix_stable() {
        let chunk = 12288;
        let starts = [37_100, 37_300, 37_420, 38_500, 39_000, 40_000, 41_234, 41_500, 43_000, 47_000];
        let ends = [37_250, 37_400, 38_300, 38_900, 39_900, 41_100, 41_480, 42_900, 46_000];
        let long = prompt_ends(48_000, &starts, &ends);
        for (gs, ge) in [(128, 1024), (256, 1024), (512, 2048), (1024, 128)] {
            let full = clips_gaps(&long, chunk, gs, ge, A, Some(E));
            for cut in (36_865..48_000).step_by(97) {
                let short = clips_gaps(&long[..cut], chunk, gs, ge, A, Some(E));
                let last_prefix = (cut - 1) / 64 * 64;
                let expect: Vec<usize> = full.iter().copied().filter(|&c| c < last_prefix).collect();
                assert_eq!(short, expect, "gaps {gs}/{ge} cut {cut}");
            }
        }
    }

    /// The chain with a small start gap: in a run of short tool calls, each
    /// request's `last_prefix` is a clip of the next prompt (the next
    /// request restores it), where the default gap restores an older one.
    #[test]
    fn small_start_gap_keeps_every_previous_last_prefix() {
        let chunk = 12288;
        let mut ids: Vec<u32> = (0..40_000u32).map(|i| 1000 + i % 5000).collect();
        ids[39_998] = A; // the generation prompt: `<｜Assistant｜><think>`
        let mut lps = Vec::new();
        for _ in 0..6 {
            lps.push((ids.len() - 1) / 64 * 64);
            // Output (~180 tokens), its end, a ~120-token tool result, then the next generation prompt.
            ids.extend((0..180).map(|i| 2000 + i));
            ids.push(E);
            ids.extend((0..120).map(|i| 3000 + i));
            ids.push(A);
            ids.push(11);
            let small = clips_gaps(&ids, chunk, 256, 1024, A, Some(E));
            assert!(small.contains(lps.last().unwrap()), "{small:?} misses {lps:?}");
        }
        let default = clips_with(&ids, chunk, 1024, A, Some(E));
        assert!(lps.iter().filter(|lp| default.contains(lp)).count() < lps.len(), "{default:?}");
    }

    /// The chain the design relies on: P_k's `last_prefix` (its own last
    /// assistant start) is a clip of the next, longer prompt whenever it is
    /// at least the gap above the previous clip (or `last_compute`).
    #[test]
    fn previous_last_prefix_is_a_clip_of_the_next_prompt() {
        let chunk = 12288;
        // Turn k ends with `<｜Assistant｜><think>` at 38,500..38,502.
        let p_k = prompt(38_502, &[38_501]);
        let last_prefix_k = (p_k.len() - 1) / 64 * 64;
        assert_eq!(last_prefix_k, 38_464);
        // The next prompt: P_k + output + tool result + a new generation prompt.
        let mut next = p_k.clone();
        next.extend((0..700).map(|i| 2000 + i));
        next.extend([A, 9]);
        assert_eq!(clips(&next, chunk, 1024, A), [last_prefix_k]);
        assert!(clips(&p_k, chunk, 1024, A).is_empty());
    }
}
