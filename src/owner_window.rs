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
//! - `WW_COLD_AFTER_X=1|peer` (docs/notes/collect-wait-2026-12-19.md): a wide prompt group's cold uploads wait for
//!   the layer's x push to land on the peer (`ds_moe_peer_x_landed`), on both GPUs (`1`) or on the peer only
//!   (`peer`). With `WW_HOT_BEFORE_COLD=1` the peer's cold uploads otherwise start while the 125.8 MB push is still
//!   crossing and slow it (capture NAB2: push end 1.62 -> 2.84 ms), and the peer's hot group waits for the push.
//!   Only when uploads start moves; the kernels, their inputs and the ring slots are the same.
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

/// `WW_COLD_AFTER_X` value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColdAfterX {
    /// Cold uploads start when issued (today).
    Off,
    /// The peer's cold uploads wait for the x push to land.
    Peer,
    /// Both GPUs' cold uploads wait for it.
    Both,
}

impl ColdAfterX {
    /// Does this side's cold copy stream wait? `peer`: the group runs on the peer (staged input).
    pub(crate) fn applies(self, peer: bool) -> bool {
        match self {
            ColdAfterX::Off => false,
            ColdAfterX::Peer => peer,
            ColdAfterX::Both => true,
        }
    }
}

pub(crate) fn valid_cold_after_x(v: &str) -> bool {
    matches!(v, "0" | "1" | "peer")
}

pub(crate) fn encode_cold_after_x(v: Option<&str>) -> u64 {
    match v {
        Some("1") => 2,
        Some("peer") => 1,
        _ => 0,
    }
}

fn decode_cold_after_x(code: u64) -> ColdAfterX {
    match code {
        1 => ColdAfterX::Peer,
        2 => ColdAfterX::Both,
        _ => ColdAfterX::Off,
    }
}

/// Read once per prompt MoE layer (both devices' groups of the layer use the same value).
pub(crate) fn cold_after_x() -> ColdAfterX {
    if let Some(code) = crate::runtime_flags::COLD_AFTER_X.get() {
        return decode_cold_after_x(code);
    }
    static BOOT: OnceLock<ColdAfterX> = OnceLock::new();
    *BOOT.get_or_init(|| decode_cold_after_x(encode_cold_after_x(crate::env::var("WW_COLD_AFTER_X").ok().as_deref())))
}

// ---- counters (`/metrics`, present once a lever ran or while a flag is on) ----

pub(crate) static ROUTE_READS_SM: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROUTE_VERIFIED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ROUTE_MISMATCHES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HOT_FIRST_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static COLD_AFTER_X_GROUPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static COLD_AFTER_X_INERT: AtomicU64 = AtomicU64::new(0);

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
    /// Wide prompt groups whose cold uploads waited for the x push (`WW_COLD_AFTER_X`).
    pub cold_after_x_groups: u64,
    /// Groups the flag applied to that had no landing event (the push ran on the peer's legacy stream).
    pub cold_after_x_inert: u64,
    /// `WW_PROMPT_OWNER_SHARE` (src/moe/owner_share.rs): prompt layers placed, their routed rows, the primary's
    /// rows by the parity rule and after the placement, and the rows and experts moved.
    pub owner_share_layers: u64,
    pub owner_share_rows: u64,
    pub owner_share_primary_rows_parity: u64,
    pub owner_share_primary_rows: u64,
    pub owner_share_moved_rows: u64,
    pub owner_share_moved_experts: u64,
}

pub(crate) fn raw_stats() -> Stats {
    let [owner_share_layers, owner_share_rows, owner_share_primary_rows_parity, owner_share_primary_rows,
        owner_share_moved_rows, owner_share_moved_experts] = crate::moe::prompt_owner_share_counters();
    Stats {
        owner_share_layers,
        owner_share_rows,
        owner_share_primary_rows_parity,
        owner_share_primary_rows,
        owner_share_moved_rows,
        owner_share_moved_experts,
        route_read_sm: ROUTE_READS_SM.load(Relaxed),
        route_read_sm_verified: ROUTE_VERIFIED.load(Relaxed),
        route_read_sm_mismatches: ROUTE_MISMATCHES.load(Relaxed),
        hot_before_cold_groups: HOT_FIRST_GROUPS.load(Relaxed),
        cold_after_x_groups: COLD_AFTER_X_GROUPS.load(Relaxed),
        cold_after_x_inert: COLD_AFTER_X_INERT.load(Relaxed),
    }
}

pub(crate) fn stats() -> Option<Stats> {
    let s = raw_stats();
    let used = s != Stats::default();
    (used || route_read() != RouteRead::Copy || hot_before_cold() || cold_after_x() != ColdAfterX::Off).then_some(s)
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
    fn cold_after_x_parse_is_strict() {
        assert!(valid_cold_after_x("0") && valid_cold_after_x("1") && valid_cold_after_x("peer"));
        for bad in ["", "2", "both", " 1", "Peer", "true"] {
            assert!(!valid_cold_after_x(bad), "{bad:?}");
        }
        assert_eq!(decode_cold_after_x(encode_cold_after_x(None)), ColdAfterX::Off);
        assert_eq!(decode_cold_after_x(encode_cold_after_x(Some("0"))), ColdAfterX::Off);
        assert_eq!(decode_cold_after_x(encode_cold_after_x(Some("peer"))), ColdAfterX::Peer);
        assert_eq!(decode_cold_after_x(encode_cold_after_x(Some("1"))), ColdAfterX::Both);
        assert!(!ColdAfterX::Off.applies(true) && !ColdAfterX::Off.applies(false));
        assert!(ColdAfterX::Peer.applies(true) && !ColdAfterX::Peer.applies(false));
        assert!(ColdAfterX::Both.applies(true) && ColdAfterX::Both.applies(false));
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
