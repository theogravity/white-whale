//! Owner-window levers of prompt layers (docs/notes/owner-window-critical-path-2026-12-17.md).
//! Both are runtime flags (`/admin/flags`), default off; unset, every call site takes its previous path.
//!
//! - `WW_ROUTE_READ_SM=1`: the GPU router's packed routes (0.59 MB per 12,288-row layer) reach the host through SM
//!   stores into the mapped pinned read-back buffer instead of a copy-engine D2H. The D2H queued behind the 125.8 MB
//!   x push on the copy engine (1.6 ms per layer, P1 capture); the store kernel does not. Same bytes.
//!   `WW_ROUTE_READ_SM=verify`: the same, then a synchronous copy-engine read of the same device buffer is compared
//!   byte for byte with what the stores delivered (counters `route_read_sm_verified` / `_mismatches`).
//! - `WW_HOT_BEFORE_COLD=1`: a wide prompt group issues its hot (VRAM) experts before its cold (pinned-host) experts.
//!   The cold group's start event is recorded before the hot kernels, so the two overlap; the legacy stream joins the
//!   cold group after the hot kernels. Today the hot kernels wait for the cold uploads (the join comes first). Every
//!   route writes its own output slot (`recipe_scatter`), so the order does not change a byte.
//! - `WW_X_PUSH_EARLY=1|2` (docs/notes/router-early-fp8-push-2026-12-19.md): with `WW_PROMPT_FUSE_CHAIN`, the FP16 x
//!   push to the peer copies each token slice as soon as the sliced fused expand wrote it (an event per slice), so
//!   three quarters of the 125.8 MB cross the link while the owner still waits for the last `wo_b` result slice.
//!   `2` also starts the push after the previous layer's last reader of the peer's landing buffer instead of the
//!   peer stream's position at issue time. Same bytes, same destination, the peer waits for the last slice.
//! - `WW_ROUTE_SPLIT=1|2` (docs/notes/prompt-route-host-path-2026-12-20.md): the host route path after the read-back.
//!   The packed routes are counted per expert, then each device's expert-major list is decoded straight from the
//!   read-back instead of the engine thread building, sorting and splitting all 73,728 routes before either device
//!   starts. `1`: the peer's list on its worker thread; `2`: on the engine thread before the worker starts. Same
//!   lists, same order, same ranks; `verify` (`2` plus a comparison) also builds them today's way (counters
//!   `route_split_verified` / `_mismatches`).
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// `WW_ROUTE_READ_SM` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteRead {
    /// Copy-engine D2H (today).
    Copy,
    /// SM stores into the mapped pinned buffer.
    Sm,
    /// SM stores, then compare with a copy-engine read.
    Verify,
}

pub(crate) fn valid_route_read_sm(v: &str) -> bool {
    matches!(v, "0" | "1" | "verify")
}

pub(crate) fn encode_route_read_sm(v: Option<&str>) -> u64 {
    match v {
        Some("1") => 1,
        Some("verify") => 2,
        _ => 0,
    }
}

fn decode_route_read(code: u64) -> RouteRead {
    match code {
        1 => RouteRead::Sm,
        2 => RouteRead::Verify,
        _ => RouteRead::Copy,
    }
}

/// Read once per prompt MoE layer.
pub(crate) fn route_read() -> RouteRead {
    if let Some(code) = crate::runtime_flags::ROUTE_READ_SM.get() {
        return decode_route_read(code);
    }
    static BOOT: OnceLock<RouteRead> = OnceLock::new();
    *BOOT.get_or_init(|| decode_route_read(encode_route_read_sm(crate::env::var("WW_ROUTE_READ_SM").ok().as_deref())))
}

/// `WW_HOT_BEFORE_COLD` (0/1), read once per wide prompt group.
pub(crate) fn hot_before_cold() -> bool {
    if let Some(on) = crate::runtime_flags::HOT_BEFORE_COLD.flag() {
        return on;
    }
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| crate::env::var("WW_HOT_BEFORE_COLD").as_deref() == Ok("1"))
}

/// `WW_ROUTE_SPLIT` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteSplit {
    /// The engine thread builds and splits every route (today).
    Off,
    /// Per-device decode from the packed read-back, the peer's on its worker thread.
    On,
    /// The same lists, both decoded on the engine thread: the peer's before the worker starts (a fresh worker thread
    /// ran the decode 3-4x slower, capture NX of 2026-12-20), GPU 0's after.
    Engine,
    /// `Engine`, then compared with today's lists.
    Verify,
}

pub(crate) fn valid_route_split(v: &str) -> bool {
    matches!(v, "0" | "1" | "2" | "verify")
}

pub(crate) fn encode_route_split(v: Option<&str>) -> u64 {
    match v {
        Some("1") => 1,
        Some("verify") => 2,
        Some("2") => 3,
        _ => 0,
    }
}

fn decode_route_split(code: u64) -> RouteSplit {
    match code {
        1 => RouteSplit::On,
        2 => RouteSplit::Verify,
        3 => RouteSplit::Engine,
        _ => RouteSplit::Off,
    }
}

/// Read once per prompt MoE layer.
pub(crate) fn route_split() -> RouteSplit {
    if let Some(code) = crate::runtime_flags::ROUTE_SPLIT.get() {
        return decode_route_split(code);
    }
    static BOOT: OnceLock<RouteSplit> = OnceLock::new();
    *BOOT.get_or_init(|| decode_route_split(encode_route_split(crate::env::var("WW_ROUTE_SPLIT").ok().as_deref())))
}

/// `WW_X_PUSH_EARLY`: `0` (today), `1` per-slice source events, `2` also the early free.
pub(crate) fn valid_x_push_early(v: &str) -> bool {
    matches!(v, "0" | "1" | "2")
}

pub(crate) fn encode_x_push_early(v: Option<&str>) -> u64 {
    match v {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// The mode (0, 1, 2); read once per prompt layer by the fused FFN expand (`residual::expand_prepare_chain`).
pub(crate) fn x_push_early() -> u8 {
    if let Some(code) = crate::runtime_flags::X_PUSH_EARLY.get() {
        return code.min(2) as u8;
    }
    static BOOT: OnceLock<u8> = OnceLock::new();
    *BOOT.get_or_init(|| encode_x_push_early(crate::env::var("WW_X_PUSH_EARLY").ok().as_deref()) as u8)
}

/// The slice events the fused FFN expand recorded for its FP16 copy of the layer's input (`WW_X_PUSH_EARLY`):
/// slice `k` covers rows [`slice_rows`] of `rows`, and the native event `k` of the owner device follows its writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct XSlices {
    /// Address of the FP16 copy the events belong to.
    pub half: usize,
    pub rows: usize,
    pub count: usize,
    pub per: usize,
    /// 1 or 2 (`WW_X_PUSH_EARLY`).
    pub mode: u8,
}

impl XSlices {
    /// `None` unless the expand recorded a usable set: mode on, 1..=8 slices of `per` rows covering every row (the
    /// native call refuses the same shapes).
    pub(crate) fn recorded(half: usize, rows: usize, count: usize, per: usize, mode: u8) -> Option<Self> {
        let usable = matches!(mode, 1 | 2)
            && half != 0
            && rows > 0
            && (1..=8).contains(&count)
            && per > 0
            && count.checked_mul(per).is_some_and(|n| n >= rows);
        usable.then_some(Self { half, rows, count, per, mode })
    }

    /// The MoE staging of `rows` rows from the FP16 copy at `half` may use these events.
    pub(crate) fn matches(&self, half: usize, rows: usize) -> bool {
        self.half == half && self.rows == rows
    }
}

/// Rows `[begin, end)` of slice `k` (mirror of native/moe.cu `ds_x_push_early_slice` and of the expand's split in
/// native/residual.cu `ds_hc_expand_prepare_chain`). Tests only: the engine passes `per` to the native call.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn slice_rows(rows: usize, per: usize, k: usize) -> (usize, usize) {
    let begin = (k * per).min(rows);
    (begin, (begin + per).min(rows))
}

unsafe extern "C" {
    fn ds_x_push_early_counters(out: *mut u64);
}

fn x_push_counters() -> [u64; 3] {
    let mut out = [0u64; 3];
    unsafe { ds_x_push_early_counters(out.as_mut_ptr()) };
    out
}

// ---- counters (`/metrics`, present once a lever ran or while a flag is on) ----

pub(crate) static ROUTE_READS_SM: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROUTE_VERIFIED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROUTE_MISMATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HOT_FIRST_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROUTE_SPLIT_LAYERS: AtomicU64 = AtomicU64::new(0);
static ROUTE_SPLIT_VERIFIED: AtomicU64 = AtomicU64::new(0);
static ROUTE_SPLIT_MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// `WW_ROUTE_SPLIT=verify`: one layer's comparison.
pub(crate) fn route_split_verified(equal: bool) {
    ROUTE_SPLIT_VERIFIED.fetch_add(1, Relaxed);
    if !equal {
        ROUTE_SPLIT_MISMATCHES.fetch_add(1, Relaxed);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    /// Prompt route read-backs done by SM stores.
    pub route_read_sm: u64,
    /// Of those, compared with a copy-engine read (`verify`).
    pub route_read_sm_verified: u64,
    /// Comparisons that differed (any byte).
    pub route_read_sm_mismatches: u64,
    /// Wide prompt groups whose hot experts were issued before the cold ones.
    pub hot_before_cold_groups: u64,
    /// Prompt x stagings copied per fused-expand slice (`WW_X_PUSH_EARLY`).
    pub x_push_early: u64,
    /// Their slice copies.
    pub x_push_early_slices: u64,
    /// Of the stagings, those that waited for the previous layer's last landing reader (`WW_X_PUSH_EARLY=2`).
    pub x_push_early_free: u64,
    /// Layers with recorded slice events whose staging took the unsliced copy instead.
    pub x_push_early_declined: u64,
    /// Prompt MoE layers whose devices decoded their own routes (`WW_ROUTE_SPLIT`).
    pub route_split: u64,
    /// Of those, compared with today's lists (`verify`).
    pub route_split_verified: u64,
    /// Comparisons that differed.
    pub route_split_mismatches: u64,
}

/// `WW_X_PUSH_EARLY`: recorded slice events that the layer's staging could not use (another staging path, a shape
/// the native call refused).
pub(crate) static X_PUSH_DECLINED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn raw_stats() -> Stats {
    let [x_push_early, x_push_early_slices, x_push_early_free] = x_push_counters();
    Stats {
        route_read_sm: ROUTE_READS_SM.load(Relaxed),
        route_read_sm_verified: ROUTE_VERIFIED.load(Relaxed),
        route_read_sm_mismatches: ROUTE_MISMATCHES.load(Relaxed),
        hot_before_cold_groups: HOT_FIRST_GROUPS.load(Relaxed),
        x_push_early,
        x_push_early_slices,
        x_push_early_free,
        x_push_early_declined: X_PUSH_DECLINED.load(Relaxed),
        route_split: ROUTE_SPLIT_LAYERS.load(Relaxed),
        route_split_verified: ROUTE_SPLIT_VERIFIED.load(Relaxed),
        route_split_mismatches: ROUTE_SPLIT_MISMATCHES.load(Relaxed),
    }
}

pub(crate) fn stats() -> Option<Stats> {
    let s = raw_stats();
    let used = s != Stats::default();
    (used || route_read() != RouteRead::Copy || hot_before_cold() || x_push_early() != 0 || route_split() != RouteSplit::Off)
        .then_some(s)
}

/// `verify`: compare the bytes the stores delivered with a copy-engine read of the same device buffer.
pub(crate) fn verify_routes(stored: &[f32], reference: &[f32]) -> bool {
    ROUTE_VERIFIED.fetch_add(1, Relaxed);
    let same = stored.len() == reference.len()
        && stored.iter().zip(reference).all(|(a, b)| a.to_bits() == b.to_bits());
    if !same {
        ROUTE_MISMATCHES.fetch_add(1, Relaxed);
        let first = stored.iter().zip(reference).position(|(a, b)| a.to_bits() != b.to_bits());
        eprintln!("WW_ROUTE_READ_SM verify: route read-back mismatch (len {} vs {}, first index {first:?})",
            stored.len(), reference.len());
    }
    same
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_read_parse_is_strict() {
        assert!(valid_route_read_sm("0") && valid_route_read_sm("1") && valid_route_read_sm("verify"));
        for bad in ["", "2", "true", " 1", "Verify"] {
            assert!(!valid_route_read_sm(bad), "{bad:?}");
        }
        assert_eq!(decode_route_read(encode_route_read_sm(None)), RouteRead::Copy);
        assert_eq!(decode_route_read(encode_route_read_sm(Some("0"))), RouteRead::Copy);
        assert_eq!(decode_route_read(encode_route_read_sm(Some("1"))), RouteRead::Sm);
        assert_eq!(decode_route_read(encode_route_read_sm(Some("verify"))), RouteRead::Verify);
    }

    #[test]
    fn route_split_parse_is_strict() {
        assert!(valid_route_split("0") && valid_route_split("1") && valid_route_split("2") && valid_route_split("verify"));
        for bad in ["", "3", "on", " 1", "Verify"] {
            assert!(!valid_route_split(bad), "{bad:?}");
        }
        assert_eq!(decode_route_split(encode_route_split(None)), RouteSplit::Off);
        assert_eq!(decode_route_split(encode_route_split(Some("0"))), RouteSplit::Off);
        assert_eq!(decode_route_split(encode_route_split(Some("1"))), RouteSplit::On);
        assert_eq!(decode_route_split(encode_route_split(Some("2"))), RouteSplit::Engine);
        assert_eq!(decode_route_split(encode_route_split(Some("verify"))), RouteSplit::Verify);
    }

    #[test]
    fn x_push_early_parse_is_strict() {
        for good in ["0", "1", "2"] {
            assert!(valid_x_push_early(good), "{good:?}");
        }
        for bad in ["", "3", "on", " 1", "1,2"] {
            assert!(!valid_x_push_early(bad), "{bad:?}");
        }
        assert_eq!(encode_x_push_early(None), 0);
        assert_eq!(encode_x_push_early(Some("0")), 0);
        assert_eq!(encode_x_push_early(Some("1")), 1);
        assert_eq!(encode_x_push_early(Some("2")), 2);
    }

    /// The slices partition the rows in row order, exactly as the expand launches them (empty trailing slices
    /// included), for every slice count the `wo_b` split can report.
    #[test]
    fn x_push_early_slices_partition_rows() {
        unsafe extern "C" {
            fn ds_x_push_early_slice(rows: usize, per: usize, k: i32, begin: *mut usize, end: *mut usize);
        }
        for rows in [1usize, 7, 128, 2047, 2048, 12_288, 12_289] {
            for count in 1..=8usize {
                let per = rows.div_ceil(count);
                let mut next = 0;
                for k in 0..count {
                    let (a, b) = slice_rows(rows, per, k);
                    let (mut na, mut nb) = (0usize, 0usize);
                    unsafe { ds_x_push_early_slice(rows, per, k as i32, &mut na, &mut nb) };
                    assert_eq!((a, b), (na, nb), "native mirror rows {rows} count {count} k {k}");
                    assert!(a <= b && b <= rows);
                    if b > a {
                        assert_eq!(a, next, "contiguous");
                        next = b;
                    }
                }
                assert_eq!(next, rows, "rows {rows} count {count}: every row once");
            }
        }
    }

    #[test]
    fn x_slices_record_and_match() {
        assert_eq!(XSlices::recorded(0x1000, 12_288, 4, 3072, 0), None, "mode off");
        assert_eq!(XSlices::recorded(0, 12_288, 4, 3072, 1), None, "no buffer");
        assert_eq!(XSlices::recorded(0x1000, 12_288, 9, 3072, 1), None, "more slices than events");
        assert_eq!(XSlices::recorded(0x1000, 12_288, 4, 3071, 1), None, "rows not covered");
        assert_eq!(XSlices::recorded(0x1000, 12_288, 4, 0, 2), None, "no slice rows");
        let s = XSlices::recorded(0x1000, 12_288, 4, 3072, 2).unwrap();
        assert!(s.matches(0x1000, 12_288));
        assert!(!s.matches(0x2000, 12_288), "another buffer");
        assert!(!s.matches(0x1000, 12_000), "another row count");
    }

    #[test]
    fn verify_compares_bits() {
        let before = raw_stats();
        assert!(verify_routes(&[1.0, -0.0, 3.5], &[1.0, -0.0, 3.5]));
        assert!(!verify_routes(&[1.0, 0.0], &[1.0, -0.0]), "sign of zero is a byte difference");
        assert!(!verify_routes(&[1.0], &[1.0, 2.0]));
        let after = raw_stats();
        assert!(after.route_read_sm_verified >= before.route_read_sm_verified + 3);
        assert!(after.route_read_sm_mismatches >= before.route_read_sm_mismatches + 2);
    }
}
