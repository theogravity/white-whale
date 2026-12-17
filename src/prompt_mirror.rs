//! `WW_PROMPT_MIRROR_H=1`: a replica of the residual streams on the peer for
//! layers 0–19 of a prompt chunk (docs/notes/prompt-mirror-h-2026-12-17.md).
//!
//! Both GPUs run the same residual / hyper-connection chain on identical
//! inputs, so the peer computes its own FFN input (the owner's 125.8 MB x push
//! goes away) and owns `h` and `mix` when layer 20 starts on it (the 503 MB
//! hand-off goes away). The peer's inputs: its own embedding gather, the
//! owner's `wo_b` output half (`Runtime::mirror_wob`), the finished MoE output
//! `y` (pulled after `finish_peer`) and, at the Engram layers, `h` and `mix`
//! themselves. Same kernels, same inputs: bit-identical (`WW_PROMPT_MIRROR_VERIFY=1`
//! checks it at every FFN boundary).
//!
//! Boot-only, default off. With the flag unset `forward_layers` never builds a
//! [`Mirror`] and every call site takes today's path.
use crate::model::{residual, DIM};
use crate::runtime::{Dev, Runtime};
use anyhow::{bail, ensure, Context, Result};
use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::OnceLock;

unsafe extern "C" {
    fn ds_mirror_prepare(peer: c_int) -> c_int;
    fn ds_mirror_begin(peer: c_int) -> c_int;
    fn ds_mirror_wait_owner(peer: c_int, owner: c_int) -> c_int;
    fn ds_mirror_pull(peer: c_int, dst: *mut c_void, owner: c_int, src: *const c_void, bytes: usize, slices: c_int)
        -> c_int;
    fn ds_mirror_end(peer: c_int) -> c_int;
    fn ds_mirror_join(peer: c_int) -> c_int;
    fn ds_mirror_settle(peer: c_int) -> c_int;
    fn ds_mirror_drain(peer: c_int) -> c_int;
    fn ds_mirror_state(peer: c_int) -> c_int;
    fn ds_mirror_compare(dev: c_int, other: c_int, a: *const c_void, b: *const c_void, words: usize, first: *mut i64)
        -> c_int;
    fn cudaGetErrorString(code: c_int) -> *const std::os::raw::c_char;
    fn ds_tp_halves_rows(batch: c_int, packed: c_int) -> c_int;
}

/// Whether a `rows`-row head-parallel `wo_b` takes the sliced concurrent halves path, the only one that mirrors
/// (`WW_HALVES_CONCURRENT=1`, `WW_WOB_SLICES` > 1, ≥ 2048 rows).
pub(crate) fn wob_sliced(rows: usize) -> bool {
    let Ok(batch) = c_int::try_from(rows) else {
        return false;
    };
    (unsafe { ds_tp_halves_rows(batch, 1) }) < batch
}

fn checked(code: c_int, op: &str) -> Result<()> {
    if code != 0 {
        let error = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(code)) }.to_string_lossy();
        bail!("prompt mirror: {op}: {error}");
    }
    Ok(())
}

/// Slices of the `y` and `h` pulls (each waits behind at most one slice of another copy on the engine).
const PULL_SLICES: c_int = 8;
/// Fewest rows a mirrored chunk has: the `wo_b` mirror rides the sliced halves path (`WW_WOB_SLICES`, ≥ 2048 rows).
pub(crate) const MIN_ROWS: usize = 2048;
/// The layer whose owner (the peer of layers 0–19) adopts the replica.
pub(crate) const ADOPT_LAYER: usize = 20;

fn parse(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Test overrides: 0 = environment, 1 = forced off, 2 = forced on. [0] the mirror, [1] verify.
static FORCED: [AtomicU8; 2] = [AtomicU8::new(0), AtomicU8::new(0)];

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn force(on: Option<bool>, verify: Option<bool>) {
    FORCED[0].store(on.map_or(0, |v| 1 + u8::from(v)), Relaxed);
    FORCED[1].store(verify.map_or(0, |v| 1 + u8::from(v)), Relaxed);
}

fn flag(index: usize, name: &'static str) -> bool {
    match FORCED[index].load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: [OnceLock<bool>; 2] = [OnceLock::new(), OnceLock::new()];
    *ON[index].get_or_init(|| {
        let on = parse(crate::env::var(name).ok().as_deref());
        if on {
            eprintln!("prompt mirror: {name}=1");
        }
        on
    })
}

/// `WW_PROMPT_MIRROR_H=1`.
pub(crate) fn enabled() -> bool {
    flag(0, "WW_PROMPT_MIRROR_H")
}
/// `WW_PROMPT_MIRROR_VERIFY=1` (only with the mirror on).
pub(crate) fn verify() -> bool {
    flag(1, "WW_PROMPT_MIRROR_VERIFY")
}

static CHUNKS: AtomicU64 = AtomicU64::new(0);
static LAYERS: AtomicU64 = AtomicU64::new(0);
static ADOPTIONS: AtomicU64 = AtomicU64::new(0);
static ABORTS: AtomicU64 = AtomicU64::new(0);
static STAGE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static Y_PULLS: AtomicU64 = AtomicU64::new(0);
static H_SYNCS: AtomicU64 = AtomicU64::new(0);
static VERIFY_CHECKS: AtomicU64 = AtomicU64::new(0);
static VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// `/metrics` (top level), present only with the mirror on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    /// Prompt chunks that started a replica.
    pub prompt_mirror_chunks: u64,
    /// FFN boundaries whose x the peer computed itself (no x push).
    pub prompt_mirror_layers: u64,
    /// Replicas adopted at layer 20 (no hand-off).
    pub prompt_mirror_adoptions: u64,
    /// Replicas dropped mid-chunk (a step could not mirror; the chunk went on as before).
    pub prompt_mirror_aborts: u64,
    /// MoE forwards that got a peer x but pushed anyway (the staging path did not apply).
    pub prompt_mirror_stage_fallbacks: u64,
    /// MoE outputs pulled to the peer.
    pub prompt_mirror_y_pulls: u64,
    /// `h` + `mix` pulls at the Engram layers.
    pub prompt_mirror_h_syncs: u64,
    /// `WW_PROMPT_MIRROR_VERIFY=1`: comparisons, and those that differed.
    pub prompt_mirror_verify_checks: u64,
    pub prompt_mirror_verify_mismatches: u64,
}

pub(crate) fn raw_stats() -> Stats {
    Stats {
        prompt_mirror_chunks: CHUNKS.load(Relaxed),
        prompt_mirror_layers: LAYERS.load(Relaxed),
        prompt_mirror_adoptions: ADOPTIONS.load(Relaxed),
        prompt_mirror_aborts: ABORTS.load(Relaxed),
        prompt_mirror_stage_fallbacks: STAGE_FALLBACKS.load(Relaxed),
        prompt_mirror_y_pulls: Y_PULLS.load(Relaxed),
        prompt_mirror_h_syncs: H_SYNCS.load(Relaxed),
        prompt_mirror_verify_checks: VERIFY_CHECKS.load(Relaxed),
        prompt_mirror_verify_mismatches: VERIFY_MISMATCHES.load(Relaxed),
    }
}

pub(crate) fn stats() -> Option<Stats> {
    enabled().then(raw_stats)
}

/// `moe::forward`: whether a peer x it was handed went into the staging.
pub(crate) fn note_stage(staged: bool) {
    if staged {
        LAYERS.fetch_add(1, Relaxed);
    } else {
        STAGE_FALLBACKS.fetch_add(1, Relaxed);
    }
}

/// What `forward_layers` knows about a chunk when it decides (pure; CPU-tested).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gate {
    pub on: bool,
    pub target_prefill: bool,
    pub h_bf16: bool,
    pub items: usize,
    pub rows: usize,
    pub bounded: bool,
    pub fuse: bool,
    pub gpu_embed: bool,
    pub images: bool,
    pub fed: bool,
    pub lanes: bool,
    pub graph: bool,
    pub defer_finish: bool,
    pub head_parallel: bool,
    /// The head-parallel `wo_b` takes the sliced halves path ([`wob_sliced`]).
    pub wob_sliced: bool,
    /// Layers 0–19 run on one device and layer 20 on the other (no session home).
    pub staged_devices: bool,
}

pub(crate) fn eligible(g: &Gate) -> bool {
    g.on && g.target_prefill
        && g.h_bf16
        && g.items == 1
        && g.rows >= MIN_ROWS
        && g.bounded
        && g.fuse
        && g.gpu_embed
        && !g.images
        && !g.fed
        && !g.lanes
        && !g.graph
        && !g.defer_finish
        && g.head_parallel
        && g.wob_sliced
        && g.staged_devices
}

/// What the peer does at the attention boundary after layer `layer`'s MoE (pure; CPU-tested).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tail {
    /// Pull `y`, fused `expand_prepare` for the next layer's attention.
    Fused,
    /// Pull `y`, plain `expand` (the next layer is 20: the replica is adopted there).
    Expand,
    /// Nothing: the next layer applies Engram and the replica is re-synced after the owner's `prepare`.
    Resync,
}

pub(crate) fn tail(next: usize, fuse_next: bool, next_engram: bool) -> Result<Tail> {
    Ok(if next_engram {
        Tail::Resync
    } else if fuse_next {
        Tail::Fused
    } else if next == ADOPT_LAYER {
        Tail::Expand
    } else {
        bail!("prompt mirror: unfused boundary before layer {next}")
    })
}

/// The replica of one chunk. Dropping it drains the peer's side stream (on success the replica was adopted or
/// every tail joined; on an error path nothing it used may be freed while a copy or kernel can still touch it).
pub(crate) struct Mirror {
    pub(crate) owner: i32,
    pub(crate) peer: i32,
    rows: usize,
    h: Option<Dev>,
    mix: Option<Dev>,
    /// Peer buffers the side stream uses: released after the peer's legacy stream joined it.
    side_keep: Vec<Dev>,
    /// Owner buffers a pull reads: released after the owner's legacy stream waited for the pulls.
    owner_keep: Vec<Dev>,
}

impl Drop for Mirror {
    fn drop(&mut self) {
        // Nothing open, pending or owed (after `adopt`): every buffer is already ordered.
        if unsafe { ds_mirror_state(self.peer) } == 0 {
            return;
        }
        let code = unsafe { ds_mirror_drain(self.peer) };
        if code != 0 {
            eprintln!("prompt mirror: draining the side stream failed ({code}); keeping its buffers");
            std::mem::forget(std::mem::take(&mut self.side_keep));
            std::mem::forget(std::mem::take(&mut self.owner_keep));
            std::mem::forget(self.h.take());
            std::mem::forget(self.mix.take());
        }
    }
}

fn hc_vectors(rt: &mut Runtime, layer: usize) -> Result<()> {
    use residual::CONTROLS;
    for branch in ["attn", "ffn"] {
        let stem = format!("layers.{layer}");
        rt.vector_ptr(&format!("{stem}.hc_{branch}_fn"), CONTROLS * 4 * DIM)?;
        rt.vector_ptr(&format!("{stem}.hc_{branch}_scale"), 3)?;
        rt.vector_ptr(&format!("{stem}.hc_{branch}_base"), CONTROLS)?;
        rt.vector_ptr(&format!("{stem}.{branch}_norm.weight"), DIM)?;
    }
    Ok(())
}

impl Mirror {
    /// The peer's replica of the chunk's start: the same embedding gather and initial mix. Uploads the peer's
    /// residual vectors for layers 0–19 first (cached for the process; first uses upload synchronously, which must
    /// not happen inside a side-stream region).
    pub(crate) fn start(rt: &mut Runtime, ids: &[u32]) -> Result<Self> {
        let (owner, peer) = (rt.device, rt.peer_device());
        ensure!(owner != peer, "prompt mirror: one device");
        checked(unsafe { ds_mirror_prepare(peer) }, "prepare the side stream")?;
        let rows = ids.len();
        let (h, mix) = rt.on_device(peer, |rt| {
            for layer in 0..ADOPT_LAYER {
                hc_vectors(rt, layer)?;
            }
            let h = residual::embed(rt, ids)?;
            let mix = residual::initial_mix(rt, rows)?;
            Ok((h, mix))
        })?;
        CHUNKS.fetch_add(1, Relaxed);
        Ok(Self { owner, peer, rows, h: Some(h), mix: Some(mix), side_keep: Vec::new(), owner_keep: Vec::new() })
    }

    pub(crate) fn note_abort() {
        ABORTS.fetch_add(1, Relaxed);
    }

    /// Runs `f` on the peer's side stream (waits everything already on the peer's legacy stream; the peer's
    /// legacy stream joins before its next use of the replica).
    fn side<T>(&mut self, rt: &mut Runtime, f: impl FnOnce(&mut Self, &mut Runtime) -> Result<T>) -> Result<T> {
        let peer = self.peer;
        checked(unsafe { ds_mirror_begin(peer) }, "begin the side stream")?;
        let result = f(self, rt);
        // Temporaries the residual calls released on the side stream: freed after the join.
        self.side_keep.extend(residual::take_mirror_kept());
        let end = unsafe { ds_mirror_end(peer) };
        let result = result?;
        checked(end, "end the side stream")?;
        Ok(result)
    }

    /// Layer 0's attention boundary on the replica (its branch input is dropped: the owner computes attention).
    pub(crate) fn prepare_first(&mut self, rt: &mut Runtime) -> Result<()> {
        let rows = self.rows;
        self.side(rt, |m, rt| {
            let (h, mix) = (m.h.as_ref().context("no replica")?, m.mix.as_mut().context("no replica")?);
            let peer = m.peer;
            let x = rt.on_device(peer, |rt| {
                let _scope = residual::mirror_scope(true);
                residual::prepare(rt, "layers.0", "attn", h, mix, rows)
            })?;
            m.side_keep.push(x);
            Ok(())
        })
    }

    /// After layer `layer`'s MoE on the owner (`y` is the finished output, still unread by later owner work):
    /// pull it and update the replica for the next layer, on the side stream. Called before the owner's own
    /// residual update so the pull waits only for the MoE.
    pub(crate) fn after_moe(&mut self, rt: &mut Runtime, layer: usize, y: &Dev, how: Tail) -> Result<()> {
        if how == Tail::Resync {
            return Ok(());
        }
        let rows = self.rows;
        let (owner, peer) = (self.owner, self.peer);
        ensure!(y.device() == owner, "prompt mirror: MoE output not on the owner");
        let next = layer + 1;
        let result = self.side(rt, |m, rt| {
            // Kept from the start: on any failure below, Drop drains the side stream before it is freed.
            let mut y_p = rt.buffer_on(peer, y.len())?;
            let dst = y_p.as_mut_ptr();
            m.side_keep.push(y_p);
            checked(unsafe { ds_mirror_wait_owner(peer, owner) }, "wait for the owner's MoE")?;
            checked(
                unsafe { ds_mirror_pull(peer, dst.cast(), owner, y.as_ptr().cast(), y.len() * 4, PULL_SLICES) },
                "pull the MoE output",
            )?;
            let y_p = m.side_keep.last().context("no pulled output")?;
            let (h, mix) = (m.h.as_mut().context("no replica")?, m.mix.as_mut().context("no replica")?);
            let x = rt.on_device(peer, |rt| {
                let _scope = residual::mirror_scope(true);
                match how {
                    Tail::Fused => residual::expand_prepare(rt, &format!("layers.{next}"), "attn", h, y_p, mix, rows)
                        .map(Some),
                    _ => residual::expand(rt, h, y_p, mix, rows).map(|_| None),
                }
            })?;
            m.side_keep.extend(x);
            Ok(())
        });
        result?;
        Y_PULLS.fetch_add(1, Relaxed);
        Ok(())
    }

    /// An owner buffer a pull read (the MoE output, after the owner's own update used it): kept until `settle`.
    pub(crate) fn hold(&mut self, y: Dev) {
        self.owner_keep.push(y);
    }

    /// Engram layers: after the owner's Engram apply and `prepare(attn)`, copy `h` and `mix` into the replica.
    /// The owner must not write them before `settle` (its next FFN boundary).
    pub(crate) fn resync(&mut self, rt: &mut Runtime, h: &Dev, mix: &Dev) -> Result<()> {
        residual::hc_join()?;
        let (owner, peer) = (self.owner, self.peer);
        ensure!(h.device() == owner && mix.device() == owner, "prompt mirror: resync source not on the owner");
        self.side(rt, |m, _rt| {
            let (hp, mixp) = (m.h.as_mut().context("no replica")?, m.mix.as_mut().context("no replica")?);
            ensure!(hp.len() == h.len() && mixp.len() == mix.len(), "prompt mirror: resync shape mismatch");
            checked(unsafe { ds_mirror_wait_owner(peer, owner) }, "wait for the owner's prepare")?;
            checked(
                unsafe {
                    ds_mirror_pull(peer, hp.as_mut_ptr().cast(), owner, h.as_ptr().cast(), h.len() * 4, PULL_SLICES)
                },
                "pull h",
            )?;
            checked(
                unsafe { ds_mirror_pull(peer, mixp.as_mut_ptr().cast(), owner, mix.as_ptr().cast(), mix.len() * 4, 1) },
                "pull mix",
            )
        })?;
        H_SYNCS.fetch_add(1, Relaxed);
        Ok(())
    }

    /// The owner's legacy stream waits for every pull issued so far; their owner buffers are released.
    pub(crate) fn settle(&mut self) -> Result<()> {
        checked(unsafe { ds_mirror_settle(self.peer) }, "settle the owner")?;
        self.owner_keep.clear();
        Ok(())
    }

    /// The peer's legacy stream joins the side stream; the side buffers are released.
    fn join(&mut self) -> Result<()> {
        checked(unsafe { ds_mirror_join(self.peer) }, "join the side stream")?;
        self.side_keep.clear();
        Ok(())
    }

    /// The FFN boundary of `layer` on the replica, on the peer's legacy stream: returns the peer's x
    /// (bit-identical to the owner's) for the MoE staging.
    pub(crate) fn ffn(&mut self, rt: &mut Runtime, layer: usize, y_attn: &Dev) -> Result<Dev> {
        self.join()?;
        let (rows, peer) = (self.rows, self.peer);
        ensure!(y_attn.device() == peer, "prompt mirror: attention output not on the peer");
        let (h, mix) = (self.h.as_mut().context("no replica")?, self.mix.as_mut().context("no replica")?);
        rt.on_device(peer, |rt| {
            let _scope = residual::mirror_scope(false);
            residual::expand_prepare(rt, &format!("layers.{layer}"), "ffn", h, y_attn, mix, rows)
        })
    }

    /// Layer 20: the replica becomes the streams (the peer owns layer 20). Returns `(h, mix)` on the peer.
    pub(crate) fn adopt(mut self) -> Result<(Dev, Dev)> {
        self.join()?;
        self.settle()?;
        let h = self.h.take().context("no replica")?;
        let mix = self.mix.take().context("no replica")?;
        ADOPTIONS.fetch_add(1, Relaxed);
        Ok((h, mix))
    }

    /// `WW_PROMPT_MIRROR_VERIFY=1`: compare the replica (`h`, `mix`) and, when given, the peer's x with the
    /// owner's (host-synchronous). Logs the first differing word of each.
    pub(crate) fn verify(&mut self, rt: &mut Runtime, layer: usize, h: &Dev, mix: &Dev, x: Option<(&Dev, &Dev)>)
        -> Result<()> {
        residual::hc_join()?;
        let (owner, peer) = (self.owner, self.peer);
        let mut pairs: Vec<(&str, &Dev, &Dev)> = vec![
            ("h", h, self.h.as_ref().context("no replica")?),
            ("mix", mix, self.mix.as_ref().context("no replica")?),
        ];
        if let Some((a, b)) = x {
            pairs.push(("x", a, b));
        }
        for (what, a, b) in pairs {
            ensure!(a.len() == b.len(), "prompt mirror verify: {what} length {} vs {}", a.len(), b.len());
            let mut first = -1i64;
            checked(
                unsafe { ds_mirror_compare(peer, owner, a.as_ptr().cast(), b.as_ptr().cast(), a.len(), &mut first) },
                "compare",
            )?;
            VERIFY_CHECKS.fetch_add(1, Relaxed);
            if first >= 0 {
                let n = VERIFY_MISMATCHES.fetch_add(1, Relaxed);
                if n < 64 {
                    eprintln!(
                        "prompt mirror verify: layer {layer} {what} differs: first word {first} of {} (rows {})",
                        a.len(),
                        self.rows
                    );
                }
            }
        }
        let _ = rt;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate() -> Gate {
        Gate {
            on: true,
            target_prefill: true,
            h_bf16: true,
            items: 1,
            rows: 12288,
            bounded: true,
            fuse: true,
            gpu_embed: true,
            images: false,
            fed: false,
            lanes: false,
            graph: false,
            defer_finish: false,
            head_parallel: true,
            wob_sliced: true,
            staged_devices: true,
        }
    }

    #[test]
    fn flag_parses_only_one() {
        assert!(parse(Some("1")));
        for off in [None, Some(""), Some("0"), Some("true"), Some(" 1"), Some("2")] {
            assert!(!parse(off), "{off:?}");
        }
    }

    #[test]
    fn gate_requires_every_condition() {
        assert!(eligible(&gate()));
        let cases: [fn(&mut Gate); 16] = [
            |g| g.on = false,
            |g| g.target_prefill = false,
            |g| g.h_bf16 = false,
            |g| g.items = 2,
            |g| g.rows = MIN_ROWS - 1,
            |g| g.bounded = false,
            |g| g.fuse = false,
            |g| g.gpu_embed = false,
            |g| g.images = true,
            |g| g.fed = true,
            |g| g.lanes = true,
            |g| g.graph = true,
            |g| g.defer_finish = true,
            |g| g.head_parallel = false,
            |g| g.wob_sliced = false,
            |g| g.staged_devices = false,
        ];
        for (i, case) in cases.iter().enumerate() {
            let mut g = gate();
            case(&mut g);
            assert!(!eligible(&g), "case {i}");
        }
        let mut g = gate();
        g.rows = MIN_ROWS;
        assert!(eligible(&g));
    }

    #[test]
    fn tail_follows_the_owner_boundary() {
        // Layers 0 and 13 precede an Engram layer: re-synced after the owner's prepare, no pull.
        assert_eq!(tail(1, false, true).unwrap(), Tail::Resync);
        assert_eq!(tail(14, false, true).unwrap(), Tail::Resync);
        assert_eq!(tail(5, true, false).unwrap(), Tail::Fused);
        // Layer 19: the owner expands (layer 20 is never fused) and the replica is adopted.
        assert_eq!(tail(ADOPT_LAYER, false, false).unwrap(), Tail::Expand);
        assert!(tail(7, false, false).is_err());
    }

    #[test]
    fn stats_absent_unless_on() {
        force(Some(false), None);
        assert!(stats().is_none());
        force(Some(true), None);
        assert!(stats().is_some());
        force(None, None);
    }
}
