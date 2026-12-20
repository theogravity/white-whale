//! `WW_PROMPT_FUSE_CHAIN` (docs/notes/owner-chain-fusion-2026-12-17.md): fewer passes over memory on the owner
//! GPU's serial elementwise chain of a prompt layer, with the same arithmetic. Runtime-switchable; read once per
//! prompt layer ([`enabled`]). Off (unset or `0`) = today's calls.
//!
//! - FFN boundary (§3.1): the layer's sliced `wo_b` halves call (`WW_WOB_SLICES` > 1) leaves its `interleave`
//!   pending ([`InterleaveGuard`], native/parallel_dense.cu); the fused residual expand reads the two halves
//!   directly, one launch per token slice right after that slice's peer result landed, and also writes the FP16
//!   copy of the FFN input that the peer staging pushes (`Runtime::fuse_x_half`, taken by `moe::forward`).
//!   Removes the `interleave` and `f32_to_half` passes and overlaps three quarters of the expand with the
//!   `wo_b` result pulls.
//! - Attention boundary (§3.2): the BF16 MoE output's finish slices are deferred (`moe::DeferredFinishGuard::
//!   arm_y16`) and the fused expand runs finish k + expand k per landed peer-sum slice, as `WW_DEFER_FINISH`
//!   does for the fp32 output. Overlaps three quarters of the expand with the collect copies.
//!
//! Every value is computed by the same operations in the same order as today; only the number of passes, the
//! row slicing of row-local kernels and the launch order change (bit-identical by construction; the GPU test
//! `batch::tests::cuda_prompt_fuse_chain_matches` compares h and x at every layer end).
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

unsafe extern "C" {
    fn ds_tp_defer_interleave_once(dev: i32);
    fn ds_tp_defer_disarm(dev: i32);
    fn ds_tp_deferred_cancel(dev: i32);
    fn ds_debug_digest64(device: i32, ptr: *const std::ffi::c_void, bytes: usize, out: *mut u64) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
}

/// The boot reader's parse (exactly `"1"`), shared with `/admin/flags` (`runtime_flags::one`).
pub(crate) fn parse(value: Option<&str>) -> bool {
    crate::runtime_flags::one(value)
}

/// The effective value: a runtime change (`/admin/flags`), else the environment (read once).
pub(crate) fn enabled() -> bool {
    if let Some(on) = crate::runtime_flags::PROMPT_FUSE_CHAIN.flag() {
        return on;
    }
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| parse(crate::env::var("WW_PROMPT_FUSE_CHAIN").ok().as_deref()))
}

/// What one prompt layer does under the flag (pure; `src/batch.rs` passes the layer's state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Defer the `wo_b` interleave and run the sliced fused FFN-boundary expand.
    pub ffn: bool,
    /// Defer the BF16 MoE finish and run the sliced attention-boundary expand.
    pub attn: bool,
}

/// The layer's state the plan depends on.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Layer {
    pub on: bool,
    pub target_prefill: bool,
    /// BF16 residual streams (`WW_H_BF16`, prompt chunks).
    pub h_bf16: bool,
    /// The fused residual (`WW_FUSE_RESIDUAL`) at this layer's FFN boundary, eager (no decode graph).
    pub fuse: bool,
    /// The fused residual at the next layer's attention boundary (`fuse_next` in `src/batch.rs`).
    pub fuse_next: bool,
    /// The MoE returns its output as BF16 for that boundary (`WW_Y_BF16`).
    pub y_bf16: bool,
    /// A prompt lane is entered (`WW_PROMPT_LANES=2`), or a decode graph records or replays this layer.
    pub lane_or_graph: bool,
    /// `WW_ACT_TRACE` / `WW_DEBUG_SYNC`: they read the deferred outputs between the producer and the expand.
    pub traced: bool,
    /// `WW_DEFER_FINISH=1` already defers the (fp32) finish at this boundary.
    pub defer_finish: bool,
}

pub(crate) fn plan(l: Layer) -> Plan {
    let base = l.on && l.target_prefill && l.h_bf16 && !l.lane_or_graph && !l.traced;
    Plan { ffn: base && l.fuse, attn: base && l.fuse_next && l.y_bf16 && !l.defer_finish }
}

/// FFN boundaries that ran the sliced halves expand.
pub(crate) static FFN_LAYERS: AtomicU64 = AtomicU64::new(0);
/// Of them, the slices launched.
pub(crate) static FFN_SLICES: AtomicU64 = AtomicU64::new(0);
/// FFN boundaries armed but taken by today's expand (no sliced halves call: gathered attention, short chunks).
pub(crate) static FFN_DECLINED: AtomicU64 = AtomicU64::new(0);
/// MoE stagings that took the fused FP16 copy instead of `f32_to_half`.
pub(crate) static HALF_REUSED: AtomicU64 = AtomicU64::new(0);
/// Attention boundaries that ran the deferred BF16 finish slices with the expand.
pub(crate) static ATTN_LAYERS: AtomicU64 = AtomicU64::new(0);
/// Attention boundaries armed but finished in the collect (no sliced FP16 collect).
pub(crate) static ATTN_DECLINED: AtomicU64 = AtomicU64::new(0);
static USED: AtomicBool = AtomicBool::new(false);

/// `/metrics` `prompt_fuse_chain` (object); present once the flag was in effect for a prompt layer.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    pub ffn_layers: u64,
    pub ffn_slices: u64,
    pub ffn_declined: u64,
    pub half_reused: u64,
    pub attn_layers: u64,
    pub attn_declined: u64,
}

pub(crate) fn raw_stats() -> Stats {
    Stats {
        ffn_layers: FFN_LAYERS.load(Relaxed),
        ffn_slices: FFN_SLICES.load(Relaxed),
        ffn_declined: FFN_DECLINED.load(Relaxed),
        half_reused: HALF_REUSED.load(Relaxed),
        attn_layers: ATTN_LAYERS.load(Relaxed),
        attn_declined: ATTN_DECLINED.load(Relaxed),
    }
}

pub(crate) fn note_used() {
    USED.store(true, Relaxed);
}

pub(crate) fn stats() -> Option<Stats> {
    USED.load(Relaxed).then(raw_stats)
}

/// Arms the deferral of the next sliced `wo_b` halves call on `device` (the layer's attention); `disarm` after
/// the attention returned, so no later call takes it. Dropped at the end of the layer: a deferral nobody
/// consumed (an error between the attention and the expand) is retired without writing the output.
pub(crate) struct InterleaveGuard(i32);

impl InterleaveGuard {
    pub(crate) fn arm(device: i32) -> Self {
        unsafe { ds_tp_defer_interleave_once(device) };
        Self(device)
    }
    pub(crate) fn disarm(&self) {
        unsafe { ds_tp_defer_disarm(self.0) };
    }
}

impl Drop for InterleaveGuard {
    fn drop(&mut self) {
        unsafe {
            ds_tp_defer_disarm(self.0);
            ds_tp_deferred_cancel(self.0);
        }
    }
}

// ---- GPU test probe (`batch::tests::cuda_prompt_fuse_chain_matches`) ----

static PROBE_ON: AtomicBool = AtomicBool::new(false);
static PROBE: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// Tests only: start (`true`: the record is cleared first) or stop (`false`: kept for `probe_take`) recording
/// layer-end digests.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn probe_record(on: bool) {
    if on {
        PROBE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
    PROBE_ON.store(on, Relaxed);
}

/// Tests only: the digests recorded since `probe_record(true)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn probe_take() -> Vec<(String, u64)> {
    std::mem::take(&mut *PROBE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Records a digest of `t` (host-synchronous) when a test enabled the probe; one relaxed load otherwise.
pub(crate) fn probe(rt: &crate::runtime::Runtime, label: impl FnOnce() -> String, t: &crate::runtime::Dev) -> anyhow::Result<()> {
    if !PROBE_ON.load(Relaxed) {
        return Ok(());
    }
    let mut digest = 0u64;
    let bytes = t.len() * 4;
    let code = unsafe { ds_debug_digest64(t.device(), t.as_ptr().cast(), bytes, &mut digest) };
    anyhow::ensure!(code == 0, "probe digest failed: CUDA error {code}");
    PROBE.lock().unwrap_or_else(|e| e.into_inner()).push((label(), digest));
    let _ = rt;
    Ok(())
}

/// `probe` of a raw device range on `device` (after everything queued on its legacy stream), then back to
/// `current`; for buffers that are not a `Dev` (the peer's x landing, `WW_X_PUSH_EARLY`). `bytes` is a multiple of 8.
pub(crate) fn probe_raw(
    device: i32,
    current: i32,
    ptr: *const std::ffi::c_void,
    bytes: usize,
    label: impl FnOnce() -> String,
) -> anyhow::Result<()> {
    if !PROBE_ON.load(Relaxed) {
        return Ok(());
    }
    let mut digest = 0u64;
    let code = unsafe { ds_debug_digest64(device, ptr, bytes, &mut digest) };
    let back = unsafe { cudaSetDevice(current) };
    anyhow::ensure!(code == 0 && back == 0, "probe digest failed: CUDA error {code} / {back}");
    PROBE.lock().unwrap_or_else(|e| e.into_inner()).push((label(), digest));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> Layer {
        Layer {
            on: true,
            target_prefill: true,
            h_bf16: true,
            fuse: true,
            fuse_next: true,
            y_bf16: true,
            lane_or_graph: false,
            traced: false,
            defer_finish: false,
        }
    }

    #[test]
    fn parse_is_exact() {
        assert!(parse(Some("1")));
        for off in [None, Some(""), Some("0"), Some("true"), Some(" 1"), Some("01")] {
            assert!(!parse(off), "{off:?}");
        }
    }

    /// Off, decode, FP32 streams, lanes / graphs and traces always take today's path; the attention boundary
    /// needs the fused next boundary and the BF16 MoE output, and yields to `WW_DEFER_FINISH`.
    #[test]
    fn plan_rules() {
        assert_eq!(plan(layer()), Plan { ffn: true, attn: true });
        for off in [
            Layer { on: false, ..layer() },
            Layer { target_prefill: false, ..layer() },
            Layer { h_bf16: false, ..layer() },
            Layer { lane_or_graph: true, ..layer() },
            Layer { traced: true, ..layer() },
        ] {
            assert_eq!(plan(off), Plan::default(), "{off:?}");
        }
        assert_eq!(plan(Layer { fuse: false, ..layer() }), Plan { ffn: false, attn: true });
        assert_eq!(plan(Layer { fuse_next: false, ..layer() }), Plan { ffn: true, attn: false });
        assert_eq!(plan(Layer { y_bf16: false, ..layer() }), Plan { ffn: true, attn: false });
        assert_eq!(plan(Layer { defer_finish: true, ..layer() }), Plan { ffn: true, attn: false });
    }

    /// Stopping keeps the record for `probe_take`; starting clears it (session owner-chain-fusion's first GPU run
    /// failed with "too few probe points: 0" because stopping cleared it).
    #[test]
    fn probe_record_keeps_the_digests_until_taken() {
        probe_record(true);
        PROBE.lock().unwrap().push(("x".into(), 1));
        probe_record(false);
        assert_eq!(probe_take(), vec![("x".to_string(), 1)]);
        assert!(probe_take().is_empty());
        PROBE.lock().unwrap().push(("y".into(), 2));
        probe_record(true);
        assert!(probe_take().is_empty());
        probe_record(false);
    }

    #[test]
    fn stats_appear_once_used() {
        // Other tests may have set USED already; the object is present after a use either way.
        note_used();
        assert!(stats().is_some());
    }
}
