//! `WW_COLD_PREFETCH_LAYERS` (docs/notes/cold-prefetch-copy-hide-2026-12-17.md): upload a later layer's cold
//! experts during the current layer's attention, so the PCIe link is free at expert time.
//!
//! Wide prompt groups run cold-plan experts from pinned host memory through a VRAM ring (`run_group`,
//! `native/recipe_prefill.cu`). Today each expert is copied into the ring when its group is launched, i.e. at
//! expert time, on the same inbound link the peer's activation push uses. The routes of a layer are known only at
//! its router, so the set to upload early is a prediction: the cold experts the same device ran from the ring at
//! the same layer in the previous wide prompt chunk (`History`). A predicted expert that gets rows is a *hit* (its
//! group waits for the prefetch event instead of a copy); one that does not is *unused* (its slot is released); an
//! expert that was not predicted is uploaded *late*, exactly as today. Every expert runs the same kernels on the
//! same bytes in the same batches whichever way it arrived, so outputs are bit-identical by construction.
//!
//! This module is the host bookkeeping, pure and CPU-tested: which ring slots are reserved by a pending prefetch,
//! the allocation cursor, the per-layer history, and the counters. The ring itself (256 slots by default,
//! `WW_COLD_RING`) is allocated as before, so the flag needs no new VRAM; it is runtime-switchable.
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// Largest lead accepted (layers).
pub(crate) const MAX_LEAD: u64 = 2;
/// Native prefetch events per cold stream (`ColdStream::PF_TAGS`); a layer uses tag `layer % TAGS`. At most
/// `MAX_LEAD + 1` layers are pending at once, so no two pending layers share a tag.
pub(crate) const TAGS: usize = 4;
/// Chunks narrower than this neither prefetch nor start a new history generation: a tail chunk's cold set is a
/// poor prediction for the next full chunk and is not worth a reservation.
pub(crate) const MIN_ROWS: usize = 4096;

/// `0`, `1` or `2` exactly.
pub(crate) fn valid(v: &str) -> bool {
    matches!(v.as_bytes(), [d] if d.is_ascii_digit() && u64::from(d - b'0') <= MAX_LEAD)
}

/// The cell code: the lead in layers; unset (or invalid, refused before it gets here) = 0.
pub(crate) fn encode(v: Option<&str>) -> u64 {
    v.filter(|s| valid(s)).and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// The lead in effect (0 = off). Cells change only between engine calls, so a prompt chunk sees one value.
pub(crate) fn lead() -> usize {
    static BOOT: OnceLock<u64> = OnceLock::new();
    crate::runtime_flags::COLD_PREFETCH_LAYERS
        .get()
        .unwrap_or_else(|| *BOOT.get_or_init(|| encode(crate::env::var("WW_COLD_PREFETCH_LAYERS").ok().as_deref())))
        as usize
}

/// Layers whose cold sets the hook at `layer`'s attention start prefetches: `layer + lead`, and at the first layer
/// of a chunk also `0..lead` (lead 0 for layer 0 itself), bounded by the last wide layer of the chunk.
pub(crate) fn targets(layer: usize, lead: usize, last_wide: usize) -> Vec<usize> {
    if lead == 0 {
        return Vec::new();
    }
    let first = if layer == 0 { 0 } else { layer + lead };
    (first..=layer + lead).filter(|&t| t <= last_wide).collect()
}

/// A prefetched expert: its ring slot and the slot's device address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    pub(crate) slot: usize,
    pub(crate) ptr: usize,
    pub(crate) tag: usize,
}

#[derive(Debug)]
struct Pending {
    layer: usize,
    generation: u64,
    tag: usize,
    /// pinned source -> (slot, device address).
    entries: HashMap<usize, (usize, usize)>,
}

#[derive(Debug, Default, Clone)]
struct History {
    generation: u64,
    pinned: Vec<usize>,
}

/// One device's host-side ring bookkeeping.
#[derive(Debug, Default)]
pub(crate) struct State {
    reserved: Vec<bool>,
    cursor: usize,
    pending: Vec<Pending>,
    history: Vec<History>,
    generation: u64,
}

impl State {
    fn ensure(&mut self, ring: usize) {
        if self.reserved.len() != ring {
            // The ring is allocated once per device; a size change can only be the first use.
            debug_assert!(self.reserved.iter().all(|r| !r));
            self.reserved = vec![false; ring];
            self.cursor = 0;
        }
    }

    /// A new wide prompt chunk starts: pending prefetches of earlier chunks will never be consumed.
    pub(crate) fn begin_chunk(&mut self) {
        self.generation += 1;
        let stale: Vec<usize> = (0..self.pending.len()).collect();
        self.drop_pending(&stale);
    }

    /// Remember that `layer`'s group ran `pinned` from the ring in the current chunk.
    pub(crate) fn record(&mut self, layer: usize, pinned: usize) {
        if self.history.len() <= layer {
            self.history.resize(layer + 1, History::default());
        }
        let h = &mut self.history[layer];
        if h.generation != self.generation {
            h.generation = self.generation;
            h.pinned.clear();
        }
        if !h.pinned.contains(&pinned) {
            h.pinned.push(pinned);
        }
    }

    /// Reserve slots for `layer`'s predicted set (the last recorded chunk's), when the layer has not run yet in
    /// this chunk and nothing is pending for it. Returns the tag and the (pinned, slot) pairs to copy; fewer than
    /// predicted when the ring has no more unreserved slots (counted as `short`).
    pub(crate) fn plan(&mut self, layer: usize, ring: usize) -> Option<(usize, Vec<(usize, usize)>)> {
        self.ensure(ring);
        let h = self.history.get(layer)?;
        if h.generation == self.generation || h.pinned.is_empty() {
            return None;
        }
        if self.pending.iter().any(|p| p.layer == layer && p.generation == self.generation) {
            return None;
        }
        let want = h.pinned.clone();
        let slots = self.alloc_up_to(want.len());
        if slots.len() < want.len() {
            STATS[SHORT].fetch_add((want.len() - slots.len()) as u64, Relaxed);
        }
        if slots.is_empty() {
            return None;
        }
        let pairs: Vec<(usize, usize)> = want.into_iter().zip(slots).collect();
        Some((layer % TAGS, pairs))
    }

    /// The copies of a planned batch were issued: `ptrs[i]` is the device address of `pairs[i]`'s slot.
    pub(crate) fn commit(&mut self, layer: usize, tag: usize, pairs: &[(usize, usize)], ptrs: &[usize]) {
        let entries = pairs.iter().zip(ptrs).map(|(&(p, s), &ptr)| (p, (s, ptr))).collect();
        self.pending.push(Pending { layer, generation: self.generation, tag, entries });
        STATS[PREFETCHED].fetch_add(pairs.len() as u64, Relaxed);
        STATS[BATCHES].fetch_add(1, Relaxed);
    }

    /// A planned batch failed before its copies were issued: release its slots.
    pub(crate) fn abandon(&mut self, pairs: &[(usize, usize)]) {
        for &(_, s) in pairs {
            self.reserved[s] = false;
        }
    }

    /// The prefetched copy of `pinned` for `layer` in this chunk, if any. Its slot stays reserved until
    /// [`State::release`] (after the group that reads it is launched).
    pub(crate) fn take_hit(&mut self, layer: usize, pinned: usize) -> Option<Hit> {
        let generation = self.generation;
        let p = self.pending.iter_mut().find(|p| p.layer == layer && p.generation == generation)?;
        let (slot, ptr) = p.entries.remove(&pinned)?;
        STATS[HITS].fetch_add(1, Relaxed);
        Some(Hit { slot, ptr, tag: p.tag })
    }

    /// Slots for `n` late uploads of `layer`. Pending prefetches of other layers give up their slots when the
    /// ring is short (their experts then go late too). Never fails for `n + reserved slots of layer <= ring`.
    pub(crate) fn alloc_late(&mut self, n: usize, layer: Option<usize>, ring: usize) -> Vec<usize> {
        self.ensure(ring);
        STATS[LATE].fetch_add(n as u64, Relaxed);
        let mut got = self.alloc_up_to(n);
        if got.len() < n {
            let generation = self.generation;
            let others: Vec<usize> = (0..self.pending.len())
                .filter(|&i| !(Some(self.pending[i].layer) == layer && self.pending[i].generation == generation))
                .collect();
            self.drop_pending(&others);
            got.extend(self.alloc_up_to(n - got.len()));
        }
        got
    }

    /// The group reading `slots` was launched (or failed): their next writer waits for its kernels natively.
    pub(crate) fn release(&mut self, slots: &[usize]) {
        for &s in slots {
            if let Some(r) = self.reserved.get_mut(s) {
                *r = false;
            }
        }
    }

    /// Prefetches for layers before `layer` (in this chunk) or of earlier chunks will not be read: release them.
    pub(crate) fn release_before(&mut self, layer: usize) {
        let generation = self.generation;
        let done: Vec<usize> = (0..self.pending.len())
            .filter(|&i| self.pending[i].layer < layer || self.pending[i].generation != generation)
            .collect();
        self.drop_pending(&done);
    }

    fn drop_pending(&mut self, index: &[usize]) {
        for &i in index.iter().rev() {
            let p = self.pending.remove(i);
            STATS[UNUSED].fetch_add(p.entries.len() as u64, Relaxed);
            for (_, (s, _)) in p.entries {
                self.reserved[s] = false;
            }
        }
    }

    /// Up to `n` unreserved slots in ring order from the cursor, now reserved.
    fn alloc_up_to(&mut self, n: usize) -> Vec<usize> {
        let ring = self.reserved.len();
        let mut out = Vec::with_capacity(n);
        let mut i = 0;
        while out.len() < n && i < ring {
            let s = (self.cursor + i) % ring;
            if !self.reserved[s] {
                self.reserved[s] = true;
                out.push(s);
            }
            i += 1;
        }
        if let Some(&last) = out.last() {
            self.cursor = (last + 1) % ring.max(1);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn reserved_count(&self) -> usize {
        self.reserved.iter().filter(|&&r| r).count()
    }
}

const PREFETCHED: usize = 0;
const HITS: usize = 1;
const LATE: usize = 2;
const UNUSED: usize = 3;
const SHORT: usize = 4;
const BATCHES: usize = 5;
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static EVER_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mark that a prefetch ran in this process (the `/metrics` block appears from then on).
pub(crate) fn note_on() {
    EVER_ON.store(true, Relaxed);
}

/// `/metrics` `cold_prefetch` (absent until the flag was on once): experts prefetched, hits (prefetched and read),
/// late (uploaded at expert time while the flag was on), unused (prefetched, never read), short (predicted but no
/// unreserved ring slot), batches (prefetch calls).
#[derive(serde::Serialize, Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Stats {
    pub(crate) prefetched: u64,
    pub(crate) hits: u64,
    pub(crate) late: u64,
    pub(crate) unused: u64,
    pub(crate) short: u64,
    pub(crate) batches: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    EVER_ON.load(Relaxed).then(raw_stats)
}

pub(crate) fn raw_stats() -> Stats {
    let v = |i: usize| STATS[i].load(Relaxed);
    Stats { prefetched: v(PREFETCHED), hits: v(HITS), late: v(LATE), unused: v(UNUSED), short: v(SHORT), batches: v(BATCHES) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_parse_strictly() {
        for ok in ["0", "1", "2"] {
            assert!(valid(ok), "{ok}");
        }
        for bad in ["", "3", "-1", "01", " 1", "1 ", "on", "true"] {
            assert!(!valid(bad), "{bad:?}");
        }
        assert_eq!(encode(None), 0);
        assert_eq!(encode(Some("1")), 1);
        assert_eq!(encode(Some("2")), 2);
        assert_eq!(encode(Some("x")), 0);
    }

    #[test]
    fn targets_cover_every_wide_layer_once() {
        assert!(targets(0, 0, 20).is_empty());
        assert_eq!(targets(0, 1, 20), vec![0, 1]);
        assert_eq!(targets(5, 1, 20), vec![6]);
        assert_eq!(targets(0, 2, 20), vec![0, 1, 2]);
        assert_eq!(targets(5, 2, 20), vec![7]);
        assert!(targets(20, 1, 20).is_empty());
        assert!(targets(19, 2, 20).is_empty());
        for lead in 1..=MAX_LEAD as usize {
            let mut seen: Vec<usize> = (0..=20).flat_map(|l| targets(l, lead, 20)).collect();
            seen.sort();
            assert_eq!(seen, (0..=20).collect::<Vec<_>>(), "lead {lead}");
        }
        // Pending layers at any hook never exceed lead + 1, so tags (layer % TAGS) never collide.
        assert!(MAX_LEAD as usize + 1 <= TAGS);
    }

    /// One chunk of history, then the next chunk prefetches it: hits for the experts that come back, late for the
    /// new ones, unused for the ones that do not.
    #[test]
    fn predicted_sets_hit_go_late_or_stay_unused() {
        let mut s = State::default();
        let ring = 8;
        s.begin_chunk();
        for p in [100, 101, 102] {
            s.record(3, p);
        }
        // Same chunk: layer 3 already ran, nothing to prefetch.
        assert!(s.plan(3, ring).is_none());
        s.begin_chunk();
        let (tag, pairs) = s.plan(3, ring).unwrap();
        assert_eq!(tag, 3);
        assert_eq!(pairs.iter().map(|p| p.0).collect::<Vec<_>>(), vec![100, 101, 102]);
        let ptrs: Vec<usize> = pairs.iter().map(|&(_, slot)| 0x1000 + slot).collect();
        s.commit(3, tag, &pairs, &ptrs);
        // Planned twice in one chunk: no.
        assert!(s.plan(3, ring).is_none());
        assert_eq!(s.reserved_count(), 3);
        let h = s.take_hit(3, 101).unwrap();
        assert_eq!((h.slot, h.ptr, h.tag), (pairs[1].1, 0x1000 + pairs[1].1, 3));
        assert!(s.take_hit(3, 101).is_none(), "a hit is consumed once");
        assert!(s.take_hit(4, 100).is_none(), "other layer");
        // A late expert of the same batch never gets a slot still reserved (the hit's or the pending ones).
        let late = s.alloc_late(2, Some(3), ring);
        assert_eq!(late.len(), 2);
        for l in &late {
            assert!(!pairs.iter().any(|p| p.1 == *l), "late slot {l} reuses a reserved slot");
        }
        s.release(&late);
        s.release(&[h.slot]);
        // Layer 4's hook releases layer 3's unread prefetches (100, 102).
        s.release_before(4);
        assert_eq!(s.reserved_count(), 0);
    }

    #[test]
    fn stale_chunks_and_short_rings_release_everything() {
        let mut s = State::default();
        let ring = 4;
        s.begin_chunk();
        for p in 0..6 {
            s.record(1, 200 + p);
        }
        s.begin_chunk();
        let (tag, pairs) = s.plan(1, ring).unwrap();
        assert_eq!(pairs.len(), 4, "only the ring's worth is reserved");
        s.commit(1, tag, &pairs, &[1, 2, 3, 4]);
        assert_eq!(s.reserved_count(), 4);
        // Late uploads of another layer take the pending layer's slots when the ring is full.
        let late = s.alloc_late(2, Some(0), ring);
        assert_eq!(late.len(), 2);
        assert_eq!(s.reserved_count(), 2);
        assert!(s.take_hit(1, 200).is_none(), "the dropped prefetch is gone");
        s.release(&late);
        // A pending prefetch of a chunk that ended is never read: a new chunk releases it.
        s.begin_chunk();
        for p in 0..2 {
            s.record(2, 300 + p);
        }
        s.begin_chunk();
        let (tag, pairs) = s.plan(2, ring).unwrap();
        s.commit(2, tag, &pairs, &[9, 9]);
        s.begin_chunk();
        assert_eq!(s.reserved_count(), 0);
        assert!(s.take_hit(2, 300).is_none());
    }

    /// The ring slots of a batch are distinct, and the cursor walks the ring (slots are reused in order, as the
    /// native round robin does, so a slot's last reader is as old as possible).
    #[test]
    fn allocation_walks_the_ring_and_never_hands_out_a_slot_twice() {
        let mut s = State::default();
        let ring = 5;
        s.ensure(ring);
        let a = s.alloc_late(3, None, ring);
        assert_eq!(a, vec![0, 1, 2]);
        let b = s.alloc_late(3, None, ring);
        assert_eq!(b, vec![3, 4], "only two unreserved slots left");
        s.release(&a);
        s.release(&b);
        let c = s.alloc_late(2, None, ring);
        assert_eq!(c, vec![0, 1], "cursor wraps after the last slot handed out");
    }

    #[test]
    fn history_deduplicates_and_resets_per_chunk() {
        let mut s = State::default();
        s.begin_chunk();
        s.record(0, 7);
        s.record(0, 7);
        s.record(0, 8);
        s.begin_chunk();
        let (_, pairs) = s.plan(0, 8).unwrap();
        assert_eq!(pairs.len(), 2);
        s.abandon(&pairs);
        assert_eq!(s.reserved_count(), 0);
        // Recording in the new chunk replaces the old set.
        s.record(0, 9);
        s.begin_chunk();
        let (_, pairs) = s.plan(0, 8).unwrap();
        assert_eq!(pairs.iter().map(|p| p.0).collect::<Vec<_>>(), vec![9]);
    }
}
