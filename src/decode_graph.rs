//! `DS4_DECODE_GRAPH=1` (default off): CUDA graphs for the routing-insensitive
//! part of each resident decode layer, bucketed by the step's row count.
//!
//! Per (device, layer, bucket) one graph records the segment between the
//! attention output and the expert dispatch:
//!
//! `expand(h, y_attn)` → `prepare(ffn)` (hyper-connection projection and
//! norm; one `expand_prepare` with `DS4_FUSE_RESIDUAL=1`) → router GEMM → GPU top-k → router read-back start (pinned D2H and an
//! external event record) → shared expert (w1, w3, SwiGLU, w2).
//!
//! The segment's inputs (`h`, `mix`, the attention output) live in a fixed
//! per-device arena for the whole step, and every transient it allocates is
//! bump-allocated from the same arena, so a replay sees the addresses the
//! capture saw. Steps are padded to a bucket (vLLM's capture sizes by
//! default) unless padding would cross a dense-kernel tile switch, in which
//! case the exact row count is its own bucket. The first sighting of a key
//! runs the segment eagerly (warming weight caches and scratch sizes), the
//! second captures it, later ones replay. Anything that cannot replay runs
//! the eager code and is counted in `/metrics` (`decode_graph`).
//!
//! The expert dispatch, the attention and everything else stay eager: see
//! docs/decode-step-graphs-2026-12-05.md for what blocks a full-step graph.

use crate::model::DIM;
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

extern "C" {
    fn ds_dg_capture_begin(device: i32) -> i32;
    fn ds_dg_capture_end(instantiate: i32, exec: *mut *mut c_void, nodes: *mut usize) -> i32;
    fn ds_dg_launch(exec: *mut c_void) -> i32;
    fn ds_dg_destroy(device: i32, exec: *mut c_void);
    fn ds_dg_copy(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_dg_zero(dst: *mut c_void, bytes: usize) -> i32;
    fn ds_dg_scratch_epoch() -> u64;
}

fn cuda(code: i32, what: &str) -> Result<()> {
    ensure!(code == 0, "decode graph: {what} failed (CUDA error {code})");
    Ok(())
}

/// Hyper-connection controls per row (`residual::CONTROLS`).
const CONTROLS: usize = 24;
/// Hyper-connection streams per row (`h` holds `4 * DIM` floats per row).
const STREAMS: usize = 4;
/// Arena elements per bucket row for the segment's transients: hc
/// projection (24), FFN input (DIM), inverse norm (1, fused residual), router
/// logits (384), packed routes (12), shared w1/w3 outputs (2 x 2304) and w2
/// output (DIM) = 15,269, rounded up.
const SCRATCH_PER_ROW: usize = 16384;
/// Per-allocation alignment (elements): 256 bytes, like `cudaMalloc`.
const ALIGN: usize = 64;
/// Capture attempts per key before the key stays eager for the process.
const CAPTURE_ATTEMPTS: u32 = 3;

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_GRAPH").as_deref() == Ok("1"))
}

/// `DS4_DECODE_GRAPH_BUCKETS` (comma-separated row counts, default vLLM's
/// `1,2,4,6,8,12,16,24,32,36`).
fn buckets() -> &'static [usize] {
    static B: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        parse_buckets(std::env::var("DS4_DECODE_GRAPH_BUCKETS").ok().as_deref())
            .unwrap_or_else(|e| {
                eprintln!("DS4_DECODE_GRAPH_BUCKETS ignored: {e:#}");
                parse_buckets(None).unwrap()
            })
    })
}

fn parse_buckets(spec: Option<&str>) -> Result<Vec<usize>> {
    let spec = spec.unwrap_or("1,2,4,6,8,12,16,24,32,36");
    let mut out = spec
        .split(',')
        .map(|s| s.trim().parse::<usize>().context("bucket is not a row count"))
        .collect::<Result<Vec<_>>>()?;
    out.sort_unstable();
    out.dedup();
    ensure!(
        !out.is_empty() && out[0] > 0 && *out.last().unwrap() <= 256,
        "buckets must be 1..=256"
    );
    Ok(out)
}

/// Row counts at which a dense projection changes kernel shape for the same
/// weights (`native/dense.cu` `ds_project`): MXFP8 projections reuse decoded
/// weights across `DS4_VERIFY_MX_TILES` fragments from 32 rows, and with
/// `DS4_DOT_TILE=1` the stable dot switches tiles at 12 and 32. Padding
/// across a switch would change the kernel the real rows run through.
fn tile_switches() -> &'static [usize] {
    static T: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        if std::env::var("DS4_DOT_TILE").as_deref() == Ok("1") {
            vec![12, 32]
        } else {
            vec![32]
        }
    })
}

/// The graph row count for a step of `rows` rows: the smallest bucket that
/// holds it, or `rows` itself when padding would cross a kernel switch.
/// `None` above the largest bucket.
fn bucket_for(rows: usize, buckets: &[usize], switches: &[usize]) -> Option<usize> {
    let padded = *buckets.iter().find(|&&b| b >= rows)?;
    let crosses = switches.iter().any(|&t| rows < t && padded >= t);
    Some(if crosses { rows } else { padded })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reason {
    /// The step has more rows than the largest bucket.
    RowsOverMax,
    /// The step does not run the resident decode path (prefill, two homes,
    /// fused residual, MoE group graphs, a plain multi-row decode, ...).
    Ineligible,
    /// The key's first sighting: ran eagerly to warm caches and scratch.
    Warmup,
    /// Recording failed (a synchronous or allocating call inside the
    /// segment); the segment ran eagerly.
    CaptureFailed,
    /// Every capture attempt for this key failed; it stays eager.
    CaptureDisabled,
    /// A captured address moved (dense scratch, router read-back buffer):
    /// the graph was dropped and will be recaptured.
    Stale,
    /// The MoE layer did not take the resident path and recomputed the
    /// router and shared expert itself.
    EntryUnused,
    /// The graph limit is reached; the segment ran eagerly.
    GraphLimit,
}

impl Reason {
    const ALL: [Reason; 8] = [
        Reason::RowsOverMax,
        Reason::Ineligible,
        Reason::Warmup,
        Reason::CaptureFailed,
        Reason::CaptureDisabled,
        Reason::Stale,
        Reason::EntryUnused,
        Reason::GraphLimit,
    ];
    fn name(self) -> &'static str {
        match self {
            Reason::RowsOverMax => "rows_over_max",
            Reason::Ineligible => "ineligible",
            Reason::Warmup => "warmup",
            Reason::CaptureFailed => "capture_failed",
            Reason::CaptureDisabled => "capture_disabled",
            Reason::Stale => "stale",
            Reason::EntryUnused => "entry_unused",
            Reason::GraphLimit => "graph_limit",
        }
    }
}

static REPLAYS: AtomicU64 = AtomicU64::new(0);
static CAPTURES: AtomicU64 = AtomicU64::new(0);
static REAL_ROWS: AtomicU64 = AtomicU64::new(0);
static PADDED_ROWS: AtomicU64 = AtomicU64::new(0);
static GRAPHS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counted per layer segment (40 per decode step).
pub(crate) fn fallback(reason: Reason) {
    FALLBACKS[reason as usize].fetch_add(1, Relaxed);
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// Layer segments replayed from a captured graph.
    graph_replays: u64,
    /// Graphs recorded (including recaptures after `stale`).
    graph_captures: u64,
    /// Executable graphs currently held.
    graphs: u64,
    /// Rows of the replayed/warmed segments before and after bucket padding.
    real_rows: u64,
    padded_rows: u64,
    /// Layer segments that ran eagerly, by reason.
    graph_fallbacks: BTreeMap<&'static str, u64>,
}

/// `/metrics` section; `None` (omitted) unless `DS4_DECODE_GRAPH=1`.
pub(crate) fn stats() -> Option<Stats> {
    if !enabled() {
        return None;
    }
    Some(Stats {
        graph_replays: REPLAYS.load(Relaxed),
        graph_captures: CAPTURES.load(Relaxed),
        graphs: GRAPHS.load(Relaxed),
        real_rows: REAL_ROWS.load(Relaxed),
        padded_rows: PADDED_ROWS.load(Relaxed),
        graph_fallbacks: Reason::ALL
            .iter()
            .map(|&r| (r.name(), FALLBACKS[r as usize].load(Relaxed)))
            .collect(),
    })
}

/// Bump allocator over an arena's scratch region (see `Runtime::buffer`).
pub(crate) struct Cursor {
    device: i32,
    base: *mut f32,
    capacity: usize,
    offset: usize,
}
// The cursor only lives on the inference thread, like the Runtime it is in.
unsafe impl Send for Cursor {}

impl Cursor {
    pub(crate) fn take(&mut self, device: i32, len: usize) -> Result<*mut f32> {
        ensure!(
            device == self.device,
            "decode graph segment allocated on device {device}, recording device {}",
            self.device
        );
        let start = self.offset.next_multiple_of(ALIGN);
        let end = start.checked_add(len).context("arena offset overflow")?;
        ensure!(
            end <= self.capacity,
            "decode graph arena exhausted ({end} > {} elements)",
            self.capacity
        );
        self.offset = end;
        Ok(self.base.wrapping_add(start))
    }
}

/// Fixed per-device storage: `[h | mix | y | scratch]`, sized for the
/// largest bucket. Held for the process (about 6 MiB per device at 36 rows).
struct Arena {
    _storage: Dev,
    h: *mut f32,
    mix: *mut f32,
    y: *mut f32,
    scratch: *mut f32,
    scratch_len: usize,
    rows: usize,
}

fn arena_layout(rows: usize) -> [usize; 4] {
    let align = |n: usize| n.next_multiple_of(ALIGN);
    [
        align(rows * STREAMS * DIM),
        align(rows * CONTROLS),
        align(rows * DIM),
        rows * SCRATCH_PER_ROW + 16 * ALIGN,
    ]
}

/// Captured address assumptions; a replay requires an exact match.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fingerprint {
    scratch_epoch: u64,
    router_host: usize,
    arena: usize,
}

/// Arena offsets (elements) of the segment outputs.
#[derive(Clone, Copy)]
struct Outputs {
    x: usize,
    logits: usize,
    packed: usize,
    shared: usize,
}

enum Slot {
    /// Ran eagerly once; the next sighting records.
    Warm { failures: u32 },
    Ready {
        exec: *mut c_void,
        fingerprint: Fingerprint,
        outputs: Outputs,
    },
    /// Every recording attempt failed.
    Eager,
}

type Key = (i32, usize, usize, bool);

/// The router/shared-expert results a replayed (or warmed) segment left for
/// `moe::forward` of the same layer.
pub(crate) struct FfnEntry {
    pub(crate) layer: usize,
    pub(crate) device: i32,
    pub(crate) batch: usize,
    pub(crate) x: *const f32,
    pub(crate) logits: *mut f32,
    pub(crate) packed: *mut f32,
    pub(crate) shared: *mut f32,
}

#[derive(Default)]
pub(crate) struct DecodeGraphs {
    arenas: HashMap<i32, Arena>,
    graphs: HashMap<Key, Slot>,
    entry: Option<FfnEntry>,
}

impl Drop for DecodeGraphs {
    fn drop(&mut self) {
        for (key, slot) in self.graphs.drain() {
            if let Slot::Ready { exec, .. } = slot {
                unsafe { ds_dg_destroy(key.0, exec) };
            }
        }
    }
}

/// Eligibility and bucket of a target step (called once per
/// `forward_layers`). Counts the per-layer fallbacks of an ineligible step.
pub(crate) fn plan_step(rows: usize, eligible: bool) -> Option<usize> {
    if !enabled() {
        return None;
    }
    if !eligible {
        FALLBACKS[Reason::Ineligible as usize].fetch_add(40, Relaxed);
        return None;
    }
    match bucket_for(rows, buckets(), tile_switches()) {
        Some(b) => Some(b),
        None => {
            FALLBACKS[Reason::RowsOverMax as usize].fetch_add(40, Relaxed);
            None
        }
    }
}

fn arena<'a>(rt: &'a mut Runtime, device: i32) -> Result<&'a Arena> {
    if !rt.decode_graphs.arenas.contains_key(&device) {
        ensure!(rt.graph_cursor.is_none(), "arena allocation inside a segment");
        let rows = *buckets().last().unwrap();
        let layout = arena_layout(rows);
        let total: usize = layout.iter().sum();
        let saved = rt.device;
        let mut storage = rt.buffer_on(device, total)?;
        rt.on_device(device, |_| {
            cuda(
                unsafe { ds_dg_zero(storage.as_mut_ptr().cast(), total * 4) },
                "arena zero",
            )
        })?;
        ensure!(rt.device == saved, "device not restored");
        let base = storage.as_mut_ptr();
        let at = |i: usize| unsafe { base.add(layout[..i].iter().sum::<usize>()) };
        let arena = Arena {
            h: at(0),
            mix: at(1),
            y: at(2),
            scratch: at(3),
            scratch_len: layout[3],
            rows,
            _storage: storage,
        };
        rt.decode_graphs.arenas.insert(device, arena);
    }
    Ok(&rt.decode_graphs.arenas[&device])
}

#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// The hyper-connection streams (`rows * 4 * DIM`).
    H,
    /// The hyper-connection controls (`rows * 24`).
    Mix,
}

/// Move a step-lifetime activation into the fixed arena of the current
/// device and return a borrowed view of its `rows` rows. Rows up to the
/// bucket are zeroed (with the attention-output padding when `part` is `H`),
/// so padded rows compute on zeros.
pub(crate) fn adopt(rt: &mut Runtime, src: Dev, part: Part, rows: usize, bucket: usize) -> Result<Dev> {
    let device = rt.device;
    ensure!(src.device() == device, "adopting an activation from another device");
    let (ptr, width, y) = {
        let a = arena(rt, device)?;
        ensure!(bucket <= a.rows, "bucket {bucket} exceeds the arena ({})", a.rows);
        match part {
            Part::H => (a.h, STREAMS * DIM, Some(a.y)),
            Part::Mix => (a.mix, CONTROLS, None),
        }
    };
    ensure!(src.len() == rows * width, "unexpected activation shape");
    unsafe {
        // A same-device layer-20 "move" (one home) hands back the arena view.
        if src.as_ptr() != ptr.cast_const() {
            cuda(ds_dg_copy(ptr.cast(), src.as_ptr().cast(), rows * width * 4), "adopt copy")?;
        }
        cuda(ds_dg_zero(ptr.add(rows * width).cast(), (bucket - rows) * width * 4), "adopt pad")?;
        if let Some(y) = y {
            cuda(ds_dg_zero(y.add(rows * DIM).cast(), (bucket - rows) * DIM * 4), "y pad")?;
        }
    }
    drop(src);
    Ok(rt.borrow_dev(device, ptr, rows * width))
}

fn fingerprint(rt: &mut Runtime, device: i32) -> Result<Fingerprint> {
    Ok(Fingerprint {
        scratch_epoch: unsafe { ds_dg_scratch_epoch() },
        router_host: crate::moe::router_host(rt, device)?,
        arena: rt.decode_graphs.arenas[&device].h as usize,
    })
}

/// Run the segment with the arena cursor set; `capture` records it instead
/// of executing (the caller launches the instantiated graph).
fn run_segment(rt: &mut Runtime, layer: usize, bucket: usize) -> Result<Outputs> {
    let device = rt.device;
    let (h, mix, y, scratch, scratch_len) = {
        let a = &rt.decode_graphs.arenas[&device];
        (a.h, a.mix, a.y, a.scratch, a.scratch_len)
    };
    let mut h = rt.borrow_dev(device, h, bucket * STREAMS * DIM);
    let mut mix = rt.borrow_dev(device, mix, bucket * CONTROLS);
    let y = rt.borrow_dev(device, y, bucket * DIM);
    ensure!(rt.graph_cursor.is_none(), "nested decode graph segment");
    rt.graph_cursor = Some(Cursor {
        device,
        base: scratch,
        capacity: scratch_len,
        offset: 0,
    });
    let result = crate::moe::graph_ffn_segment(rt, layer, &mut h, &y, &mut mix, bucket);
    rt.graph_cursor = None;
    let [x, logits, packed, shared] = result?;
    let offset = |p: *mut f32| (p as usize - scratch as usize) / 4;
    Ok(Outputs {
        x: offset(x),
        logits: offset(logits),
        packed: offset(packed),
        shared: offset(shared),
    })
}

/// `DS4_DECODE_GRAPH_TRACE=1`: log every capture with its node count (a
/// layer's count must not change between buckets: a launch that bypassed
/// `ds_stream()` would run at capture time and be missing from the graph).
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_GRAPH_TRACE").as_deref() == Ok("1"))
}

/// `DS4_DECODE_GRAPH_MAX` (default 2048): executable graphs held at once.
fn graph_limit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_DECODE_GRAPH_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048)
    })
}

/// Expand the attention output into the streams, prepare the FFN input and
/// run the router and shared expert for `layer` on the current device:
/// replayed from a graph when possible, else eagerly (same kernels, same
/// order). Returns a borrowed view of the FFN input; `moe::forward` for the
/// same layer and input picks up the router and shared-expert results.
pub(crate) fn ffn_entry(
    rt: &mut Runtime,
    layer: usize,
    h: &Dev,
    y: Dev,
    rows: usize,
    bucket: usize,
) -> Result<Dev> {
    let device = rt.device;
    let (arena_h, arena_y) = {
        let a = arena(rt, device)?;
        (a.h, a.y)
    };
    ensure!(
        h.as_ptr() == arena_h.cast_const() && y.len() == rows * DIM && y.device() == device,
        "decode graph inputs are not in the arena"
    );
    cuda(
        unsafe { ds_dg_copy(arena_y.cast(), y.as_ptr().cast(), rows * DIM * 4) },
        "attention output copy",
    )?;
    drop(y);
    rt.decode_graphs.entry = None;
    let key = (device, layer, bucket, rt.verification);
    let slot = rt.decode_graphs.graphs.remove(&key);
    let (outputs, slot) = match slot {
        Some(Slot::Ready { exec, fingerprint: f, outputs }) => {
            if f == fingerprint(rt, device)? {
                cuda(unsafe { ds_dg_launch(exec) }, "graph launch")?;
                REPLAYS.fetch_add(1, Relaxed);
                (outputs, Slot::Ready { exec, fingerprint: f, outputs })
            } else {
                unsafe { ds_dg_destroy(device, exec) };
                GRAPHS.fetch_sub(1, Relaxed);
                fallback(Reason::Stale);
                (run_segment(rt, layer, bucket)?, Slot::Warm { failures: 0 })
            }
        }
        Some(Slot::Warm { failures }) if rt.decode_graphs.graphs.len() >= graph_limit() => {
            fallback(Reason::GraphLimit);
            (run_segment(rt, layer, bucket)?, Slot::Warm { failures })
        }
        Some(Slot::Warm { failures }) => {
            let f = fingerprint(rt, device)?;
            let began = unsafe { ds_dg_capture_begin(device) };
            let recorded = if began == 0 {
                run_segment(rt, layer, bucket)
            } else {
                Err(anyhow::anyhow!("capture begin failed (CUDA error {began})"))
            };
            let mut exec = std::ptr::null_mut();
            let mut nodes = 0;
            let ended = if began == 0 {
                unsafe { ds_dg_capture_end(recorded.is_ok().into(), &mut exec, &mut nodes) }
            } else {
                began
            };
            if trace() {
                eprintln!(
                    "decode-graph capture device {device} layer {layer} rows {rows} bucket {bucket} nodes {nodes} status {ended} ok {}",
                    recorded.is_ok()
                );
            }
            match recorded {
                Ok(outputs) if ended == 0 && !exec.is_null() && f == fingerprint(rt, device)? => {
                    cuda(unsafe { ds_dg_launch(exec) }, "first graph launch")?;
                    CAPTURES.fetch_add(1, Relaxed);
                    GRAPHS.fetch_add(1, Relaxed);
                    (outputs, Slot::Ready { exec, fingerprint: f, outputs })
                }
                other => {
                    if !exec.is_null() {
                        unsafe { ds_dg_destroy(device, exec) };
                    }
                    report_capture_failure(layer, bucket, ended, other.err());
                    fallback(Reason::CaptureFailed);
                    let outputs = run_segment(rt, layer, bucket)?;
                    let failures = failures + 1;
                    let next = if failures >= CAPTURE_ATTEMPTS {
                        Slot::Eager
                    } else {
                        Slot::Warm { failures }
                    };
                    (outputs, next)
                }
            }
        }
        Some(Slot::Eager) => {
            fallback(Reason::CaptureDisabled);
            (run_segment(rt, layer, bucket)?, Slot::Eager)
        }
        None => {
            fallback(Reason::Warmup);
            (run_segment(rt, layer, bucket)?, Slot::Warm { failures: 0 })
        }
    };
    rt.decode_graphs.graphs.insert(key, slot);
    REAL_ROWS.fetch_add(rows as u64, Relaxed);
    PADDED_ROWS.fetch_add(bucket as u64, Relaxed);
    let scratch = rt.decode_graphs.arenas[&device].scratch;
    let at = |offset: usize| unsafe { scratch.add(offset) };
    rt.decode_graphs.entry = Some(FfnEntry {
        layer,
        device,
        batch: rows,
        x: at(outputs.x),
        logits: at(outputs.logits),
        packed: at(outputs.packed),
        shared: at(outputs.shared),
    });
    Ok(rt.borrow_dev(device, at(outputs.x), rows * DIM))
}

fn report_capture_failure(layer: usize, bucket: usize, ended: i32, error: Option<anyhow::Error>) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 20 {
        match error {
            Some(e) => eprintln!("decode graph capture failed: layer {layer} rows {bucket}: {e:#} (end {ended})"),
            None => eprintln!("decode graph capture failed: layer {layer} rows {bucket}: end-capture error {ended}"),
        }
    }
}

/// The entry left by `ffn_entry` for exactly this backbone layer, device,
/// input and row count (taken: one use).
pub(crate) fn take_entry(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Option<FfnEntry> {
    let entry = rt.decode_graphs.entry.take()?;
    if entry.layer == layer && entry.device == rt.device && entry.batch == batch && entry.x == x.as_ptr() {
        Some(entry)
    } else {
        fallback(Reason::EntryUnused);
        None
    }
}

/// An entry that `moe::forward` did not consume (non-resident layer).
pub(crate) fn discard_entry(entry: Option<FfnEntry>) {
    if entry.is_some() {
        fallback(Reason::EntryUnused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_pad_without_crossing_a_tile_switch() {
        let b = parse_buckets(None).unwrap();
        assert_eq!(b, [1, 2, 4, 6, 8, 12, 16, 24, 32, 36]);
        let s = [32];
        assert_eq!(bucket_for(1, &b, &s), Some(1));
        assert_eq!(bucket_for(3, &b, &s), Some(4));
        assert_eq!(bucket_for(5, &b, &s), Some(6));
        assert_eq!(bucket_for(13, &b, &s), Some(16));
        assert_eq!(bucket_for(24, &b, &s), Some(24));
        // 25..31 would pad into the 32-row MXFP8 tile switch: exact rows.
        for rows in 25..32 {
            assert_eq!(bucket_for(rows, &b, &s), Some(rows));
        }
        assert_eq!(bucket_for(32, &b, &s), Some(32));
        assert_eq!(bucket_for(33, &b, &s), Some(36));
        assert_eq!(bucket_for(37, &b, &s), None);
        // DS4_DOT_TILE=1 adds the 12-row switch.
        assert_eq!(bucket_for(9, &b, &[12, 32]), Some(9));
        assert_eq!(bucket_for(12, &b, &[12, 32]), Some(12));
    }

    #[test]
    fn bucket_spec_is_validated() {
        assert_eq!(parse_buckets(Some("8, 2,2,4")).unwrap(), [2, 4, 8]);
        assert!(parse_buckets(Some("0,4")).is_err());
        assert!(parse_buckets(Some("4,x")).is_err());
        assert!(parse_buckets(Some("512")).is_err());
    }

    #[test]
    fn arena_holds_the_largest_bucket() {
        let rows = 36;
        let layout = arena_layout(rows);
        assert_eq!(layout[0], rows * STREAMS * DIM);
        // Segment transients for one bucket fit the scratch region with
        // per-allocation alignment.
        // Fused residual: FFN input, inverse norm, hc projection; then the
        // router logits, packed routes and the shared expert's w1/w3/w2.
        let transients = [DIM, 1, CONTROLS, 384, 12, 2304, 2304, DIM];
        let mut cursor = Cursor {
            device: 0,
            base: std::ptr::null_mut::<f32>().wrapping_add(ALIGN),
            capacity: layout[3],
            offset: 0,
        };
        for t in transients {
            cursor.take(0, rows * t).unwrap();
        }
        assert!(cursor.take(1, 1).is_err());
        let total: usize = layout.iter().sum();
        assert!(total * 4 < 7 << 20, "arena {} bytes", total * 4);
    }
}
