//! `WW_PROMPT_SYNC_DIET=1`: remove host-side synchronisations from the
//! single-lane prompt path (docs/notes/prompt-sync-diet-2026-12-17.md).
//! Default off; runtime-switchable through `/admin/flags`. With the flag off
//! every call site takes its previous path unchanged.
//!
//! The flag is read once per prompt chunk (`Model::forward_layers`, single
//! item, `target_prefill`) into `Runtime::sync_diet`; decode, batched steps
//! and the prompt lanes never see it. Four call-site changes, none of which
//! changes a byte or a kernel:
//! - pool fences per layer (`Runtime::prompt_layer_fence`): the transient
//!   pool fences its returns at every prompt layer instead of after 16
//!   returns or 8 misses, so a layer reuses the buffers of the layer before
//!   last instead of allocating (each `cudaMalloc` can bring a reservation,
//!   a large-scratch preflight with a device sync, and later a
//!   device-synchronising `cudaFree` of the reclaimed buffers);
//! - staged uploads (`ds_staged_h2d`): the compressed-row rotary table, the
//!   chunk's rotary table, the initial mix and the Engram rows go through a
//!   pinned staging slot and a stream-ordered copy instead of a synchronous
//!   pageable `cudaMemcpy`, which drains the legacy stream first;
//! - the peer-index join (`ds4_index_peer_finish_async`): the owner's legacy
//!   stream waits for an event on the peer instead of the host waiting for
//!   the peer's stream;
//! - the layer-20 hand-off (`ds_copy_peer_f32_async`): stream-ordered on the
//!   destination's legacy stream instead of `cudaMemcpyPeer` plus a host
//!   `cudaStreamSynchronize`;
//! - peer-index mirror headroom (round 2, `mirror_target` in
//!   native/attention_peer_index.cuh): a growing key mirror on the peer is
//!   allocated with room for the next chunks instead of being freed and
//!   allocated again (two device syncs of the peer) at almost every chunk.
//!
//! The last two need the allocator's all-stream lifetime fences
//! (`WW_FREE_ALL_DEVICES=1` or `WW_ASYNC_TRANSIENTS=1`, production has the
//! first): a buffer the peer still reads is then neither reissued nor freed
//! before the peer's work. Without them those two sites keep the host wait.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

unsafe extern "C" {
    fn ds_staged_h2d_counters(out: *mut u64);
    fn ds4_index_peer_mirror_allocs() -> u64;
}

/// The boot reader's parse: exactly `1` enables; unset, empty or `0` is off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `WW_PROMPT_SYNC_DIET` now: the runtime value when `/admin/flags` set one,
/// else the boot environment.
pub(crate) fn enabled() -> bool {
    if let Some(on) = crate::runtime_flags::PROMPT_SYNC_DIET.flag() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(crate::env::var("WW_PROMPT_SYNC_DIET").ok().as_deref()))
}

/// Whether a prompt chunk with these properties runs with the diet: the
/// flag, a prompt chunk (`target_prefill`), one item (the single-lane path).
pub(crate) fn for_chunk(flag: bool, target_prefill: bool, items: usize) -> bool {
    flag && target_prefill && items == 1
}

/// Counter indices (Rust side).
pub(crate) const CHUNKS: usize = 0;
pub(crate) const LAYER_FENCES: usize = 1;
pub(crate) const PEER_INDEX_JOINS: usize = 2;
pub(crate) const PEER_MOVES: usize = 3;
pub(crate) const POOL_ALLOCATIONS: usize = 4;
pub(crate) const HOST_WAITS_KEPT: usize = 5;
pub(crate) const OOM_REUSES: usize = 6;
pub(crate) const POOL_KEPT: usize = 7;
static COUNTERS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// A diet chunk is in flight (`Runtime::sync_diet` mirrored for the expert
/// cache, which has no `Runtime`): its full-slot capacity checks keep the
/// pooled transients (`keeps_pool`).
static CHUNK_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set at the start of every prompt chunk (the chunk's `sync_diet` value) and
/// cleared after it, with `Runtime::sync_diet`.
pub(crate) fn set_chunk_active(on: bool) {
    CHUNK_ACTIVE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a full-slot capacity check must not reclaim pooled transient
/// buffers: inside a diet chunk they are the next layers' working set. Without
/// this, the first six-client cold prime after boot (cache at its budget, free
/// VRAM under the headroom) freed the pool at every expert upload and
/// re-allocated it the next layer: 68,790 pool allocations and 16,211 meminfo
/// invalidations, 227 s against 169 s
/// (docs/notes/prime-regression-2026-12-20.md). A shortfall evicts a slot
/// instead, as prompt rank shards always do; decode keeps the reclaim.
pub(crate) fn keeps_pool() -> bool {
    CHUNK_ACTIVE.load(std::sync::atomic::Ordering::SeqCst)
}
static USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn count(index: usize, n: u64) {
    COUNTERS[index].fetch_add(n, Relaxed);
}

pub(crate) fn mark_used() {
    USED.store(true, Relaxed);
}

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Stats {
    /// Prompt chunks that ran with the diet.
    pub prompt_sync_diet_chunks: u64,
    /// Pool fences taken at prompt layer boundaries.
    pub prompt_sync_diet_layer_fences: u64,
    /// New transient allocations (pool misses) inside diet chunks.
    pub prompt_sync_diet_pool_allocations: u64,
    /// Refused allocations served by a fenced idle buffer of the same size
    /// (`Pool::reuse_fitting_after_oom`) instead of the scratch recovery.
    pub prompt_sync_diet_oom_reuses: u64,
    /// Full-slot capacity checks inside diet chunks that kept the pooled
    /// transients instead of reclaiming them (`keeps_pool`).
    pub prompt_sync_diet_pool_kept: u64,
    /// Uploads that went through a staging slot instead of a synchronous copy.
    pub prompt_sync_diet_staged_uploads: u64,
    /// Of those, uploads whose slot was still in flight (a host wait on an
    /// earlier copy; 0 when the ring is deep enough).
    pub prompt_sync_diet_staged_waits: u64,
    /// Staging slots allocated (pinned, grow-only).
    pub prompt_sync_diet_staged_slots: u64,
    /// Peer-index joins made stream-ordered (no host stream sync).
    pub prompt_sync_diet_peer_index_joins: u64,
    /// Layer-20 hand-offs made stream-ordered (no host stream sync).
    pub prompt_sync_diet_peer_moves: u64,
    /// Join or hand-off sites that kept the host wait (lifetime fences off).
    pub prompt_sync_diet_host_waits_kept: u64,
    /// Peer-index key mirrors allocated with headroom (each replaces a
    /// free-and-allocate that would otherwise recur at the next chunks).
    pub prompt_sync_diet_mirror_allocs: u64,
    /// Host synchronisations avoided per diet chunk: staged uploads, joins and
    /// hand-offs (each was a drain of a stream). Allocator syncs avoided by the
    /// pool fences are not counted here (compare `pool_allocations` per chunk
    /// with a control, or the nsys census).
    pub prompt_sync_diet_avoided_per_chunk: f64,
}

pub(crate) fn stats_from(rust: [u64; 8], native: [u64; 4]) -> Stats {
    let avoided = native[0] + rust[PEER_INDEX_JOINS] + rust[PEER_MOVES];
    let chunks = rust[CHUNKS];
    Stats {
        prompt_sync_diet_chunks: chunks,
        prompt_sync_diet_layer_fences: rust[LAYER_FENCES],
        prompt_sync_diet_pool_allocations: rust[POOL_ALLOCATIONS],
        prompt_sync_diet_oom_reuses: rust[OOM_REUSES],
        prompt_sync_diet_pool_kept: rust[POOL_KEPT],
        prompt_sync_diet_staged_uploads: native[0],
        prompt_sync_diet_staged_waits: native[1],
        prompt_sync_diet_staged_slots: native[2],
        prompt_sync_diet_peer_index_joins: rust[PEER_INDEX_JOINS],
        prompt_sync_diet_peer_moves: rust[PEER_MOVES],
        prompt_sync_diet_host_waits_kept: rust[HOST_WAITS_KEPT],
        prompt_sync_diet_mirror_allocs: native[3],
        prompt_sync_diet_avoided_per_chunk: if chunks == 0 {
            0.0
        } else {
            (avoided as f64 / chunks as f64 * 100.0).round() / 100.0
        },
    }
}

fn native() -> [u64; 4] {
    let mut out = [0u64; 4];
    unsafe {
        ds_staged_h2d_counters(out.as_mut_ptr());
        out[3] = ds4_index_peer_mirror_allocs();
    }
    out
}

/// `/metrics` block: present while the flag is on or once a chunk ran with it.
pub(crate) fn stats() -> Option<Stats> {
    if !enabled() && !USED.load(Relaxed) {
        return None;
    }
    let rust = std::array::from_fn(|i| COUNTERS[i].load(Relaxed));
    Some(stats_from(rust, native()))
}

/// Tests only: the counters whatever the flag reads now (the GPU identity
/// test compares them across arms).
#[cfg(test)]
pub(crate) fn raw_stats() -> Stats {
    let rust = std::array::from_fn(|i| COUNTERS[i].load(Relaxed));
    stats_from(rust, native())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_is_exactly_one() {
        assert!(parse(Some("1")));
        for v in [None, Some(""), Some("0"), Some("true"), Some(" 1"), Some("2")] {
            assert!(!parse(v), "{v:?}");
        }
    }

    #[test]
    fn keeps_pool_follows_the_chunk() {
        set_chunk_active(true);
        assert!(keeps_pool());
        set_chunk_active(false);
        assert!(!keeps_pool());
    }

    #[test]
    fn only_single_item_prompt_chunks_diet() {
        assert!(for_chunk(true, true, 1));
        assert!(!for_chunk(false, true, 1));
        assert!(!for_chunk(true, false, 1), "decode steps keep today's path");
        assert!(!for_chunk(true, true, 2), "batched and lane steps keep today's path");
    }

    #[test]
    fn avoided_per_chunk_counts_uploads_joins_and_moves() {
        let mut rust = [0u64; 8];
        rust[CHUNKS] = 4;
        rust[PEER_INDEX_JOINS] = 12;
        rust[PEER_MOVES] = 8;
        rust[LAYER_FENCES] = 160;
        rust[OOM_REUSES] = 3;
        rust[POOL_KEPT] = 5;
        let s = stats_from(rust, [20, 1, 6, 2]);
        assert_eq!(s.prompt_sync_diet_oom_reuses, 3);
        assert_eq!(s.prompt_sync_diet_pool_kept, 5);
        assert_eq!(s.prompt_sync_diet_avoided_per_chunk, 10.0);
        assert_eq!(s.prompt_sync_diet_staged_waits, 1);
        assert_eq!(s.prompt_sync_diet_layer_fences, 160);
        assert_eq!(s.prompt_sync_diet_mirror_allocs, 2);
        assert_eq!(stats_from([0; 8], [0; 4]).prompt_sync_diet_avoided_per_chunk, 0.0);
    }
}
