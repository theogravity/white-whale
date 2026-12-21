//! Two exact prompt-path levers (docs/notes/prompt-small-levers-2026-12-20.md), both runtime flags, default off:
//!
//! - `WW_Q_EPILOGUE_BF16=1` (§2): the head-parallel `wq_b` prompt GEMM writes its BF16 output from the cuBLASLt
//!   epilogue with the FP32 plan's own algorithm (`native/prefill_dense.cuh` `Executor::y_direct_next`) instead of
//!   FP32 + `scatter_result_b16`. Read once per `wq_b` call (`Runtime::linear_dev_split`).
//! - `WW_ENGRAM_EARLY=1` (§3): the Engram `wkv` TP projection of layer 1 / 14 issued during layer 0 / 13
//!   (`src/engram_early.rs`): the records upload and the wire copy to the peer beside layer L-1's attention, the
//!   peer's half and its return beside layer L-1's FFN entry and experts; layer L keeps the owner's half, the landing
//!   and the update. Read once per Engram layer, at layer L-1.
//!
//! Neither changes an operation or its order on any value (same plans, algorithms and element operations), so
//! neither is a prompt-numerics flag; GPU test `batch::tests::cuda_prompt_small_levers_match`.
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    OnceLock,
};

unsafe extern "C" {
    fn ds_q_epilogue_counters(out: *mut u64);
}

/// The boot reader's parse (exactly `"1"`), shared with `/admin/flags` (`runtime_flags::one`).
pub(crate) fn parse(value: Option<&str>) -> bool {
    crate::runtime_flags::one(value)
}

/// `WW_Q_EPILOGUE_BF16`: a runtime change (`/admin/flags`), else the environment (read once).
pub(crate) fn q_epilogue_b16() -> bool {
    if let Some(on) = crate::runtime_flags::Q_EPILOGUE_BF16.flag() {
        return on;
    }
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| parse(crate::env::var("WW_Q_EPILOGUE_BF16").ok().as_deref()))
}

/// `WW_ENGRAM_EARLY`: a runtime change (`/admin/flags`), else the environment (read once).
pub(crate) fn engram_early() -> bool {
    if let Some(on) = crate::runtime_flags::ENGRAM_EARLY.flag() {
        return on;
    }
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| parse(crate::env::var("WW_ENGRAM_EARLY").ok().as_deref()))
}

/// The prompt state an early Engram issue needs (pure; `Runtime::engram_early_stage` fills it).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EarlyCheck {
    pub on: bool,
    /// A prompt chunk (not a verification or decode step).
    pub target_prefill: bool,
    /// No prompt lane entered, no decode-graph recording.
    pub plain: bool,
    /// The `wkv` weight is uploaded on this device and tensor-parallel.
    pub tp: bool,
    /// The link sends the BF16 wire and the weight rounds its output (the packed return).
    pub packed: bool,
    /// The prompt dense context takes the wide cuBLASLt GEMM at this row count.
    pub wide: bool,
    pub batch: usize,
}

pub(crate) fn early_eligible(c: EarlyCheck) -> bool {
    c.on && c.target_prefill && c.plain && c.tp && c.packed && c.wide
        && c.batch >= crate::prompt_rebalance::ENGRAM_SLICED_MIN_ROWS
}

/// Engram layers whose projection was issued a layer early.
pub(crate) static EARLY_STAGED: AtomicU64 = AtomicU64::new(0);
/// Of them, the ones whose peer half was issued at layer L-1's FFN entry.
pub(crate) static EARLY_PEER: AtomicU64 = AtomicU64::new(0);
/// Of them, the ones finished (landed and applied) at layer L.
pub(crate) static EARLY_FINISHED: AtomicU64 = AtomicU64::new(0);
/// Layer-1 rows not gathered yet at layer 0 (the host does not wait): today's path at layer 1.
pub(crate) static EARLY_NOT_READY: AtomicU64 = AtomicU64::new(0);
/// Engram layers with the flag on that took today's path (not eligible).
pub(crate) static EARLY_DECLINED: AtomicU64 = AtomicU64::new(0);
static USED: AtomicBool = AtomicBool::new(false);

pub(crate) fn note_used() {
    USED.store(true, Relaxed);
}

/// `/metrics` `prompt_small_levers` (object); present once either flag was in effect.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    /// `wq_b` GEMMs that wrote BF16 from the epilogue.
    pub q_epilogue_direct: u64,
    /// `wq_b` GEMMs with the flag on that kept FP32 + scatter (padded tokens, algorithm refused).
    pub q_epilogue_declined: u64,
    pub engram_early_staged: u64,
    pub engram_early_peer: u64,
    pub engram_early_finished: u64,
    pub engram_early_not_ready: u64,
    pub engram_early_declined: u64,
}

pub(crate) fn raw_stats() -> Stats {
    let mut q = [0u64; 2];
    unsafe { ds_q_epilogue_counters(q.as_mut_ptr()) };
    Stats {
        q_epilogue_direct: q[0],
        q_epilogue_declined: q[1],
        engram_early_staged: EARLY_STAGED.load(Relaxed),
        engram_early_peer: EARLY_PEER.load(Relaxed),
        engram_early_finished: EARLY_FINISHED.load(Relaxed),
        engram_early_not_ready: EARLY_NOT_READY.load(Relaxed),
        engram_early_declined: EARLY_DECLINED.load(Relaxed),
    }
}

pub(crate) fn stats() -> Option<Stats> {
    USED.load(Relaxed).then(raw_stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok() -> EarlyCheck {
        EarlyCheck { on: true, target_prefill: true, plain: true, tp: true, packed: true, wide: true, batch: 12288 }
    }

    #[test]
    fn early_rules() {
        assert!(early_eligible(ok()));
        assert!(early_eligible(EarlyCheck { batch: crate::prompt_rebalance::ENGRAM_SLICED_MIN_ROWS, ..ok() }));
        for c in [
            EarlyCheck { on: false, ..ok() },
            EarlyCheck { target_prefill: false, ..ok() },
            EarlyCheck { plain: false, ..ok() },
            EarlyCheck { tp: false, ..ok() },
            EarlyCheck { packed: false, ..ok() },
            EarlyCheck { wide: false, ..ok() },
            EarlyCheck { batch: crate::prompt_rebalance::ENGRAM_SLICED_MIN_ROWS - 1, ..ok() },
        ] {
            assert!(!early_eligible(c), "{c:?}");
        }
    }

    #[test]
    fn parse_is_exact() {
        assert!(parse(Some("1")));
        for v in [None, Some("0"), Some(""), Some("true"), Some(" 1"), Some("2")] {
            assert!(!parse(v), "{v:?}");
        }
    }
}
