//! `WW_PROMPT_LANES=2`: the runtime side of the two prompt lanes
//! (docs/notes/prompt-lanes-2026-12-08.md, `native/lanes.cu`).
//!
//! Lane A is the runtime's own resources (today's contexts, TP links, MoE
//! scratch and peer links, attention workspace). Lane B is a second set of the
//! same objects, kept in [`Lanes::other`] and swapped into the runtime while
//! the engine thread issues lane B. The swap is a handful of `mem::swap`s of
//! maps and pointers (no CUDA call); every code path then finds lane B's
//! objects where it would find lane A's, so lane B runs exactly the code
//! lane A runs, on its own buffers. The native side installs the lane's
//! streams (`ds_prompt_lane_enter`) for the same span.
//!
//! Outside a pair, lane A's resources are installed, no native lane is
//! entered, and nothing of lane B is reachable from the decode path.
use super::{checked, parallel_dense, Runtime};
use anyhow::{ensure, Context, Result};
use std::{
    collections::HashMap,
    ffi::c_void,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

unsafe extern "C" {
    fn ds_prompt_lanes_prepare(devices: *const i32, count: i32) -> i32;
    fn ds_prompt_lane_enter(lane: i32) -> i32;
    fn ds_prompt_lane_exit();
    fn ds_prompt_lane_current() -> i32;
    fn ds_prompt_lanes_join() -> i32;
    fn ds_prompt_lanes_drain() -> i32;
    fn ds_prompt_lanes_publish(device: i32) -> i32;
    fn ds_prompt_lanes_counters(out: *mut u64);
    fn ds_dense_set_lane(ctx: *mut c_void, lane: i32);
    fn ds_dense_buffer_bytes(ctx: *const c_void) -> usize;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
}

/// Lane B exists (set once at boot when `WW_PROMPT_LANES=2` could create it).
static ENABLED: AtomicBool = AtomicBool::new(false);

/// Whether the second prompt lane was created at boot.
pub(crate) fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// The lane this thread is issuing (-1: none).
pub(crate) fn current() -> i32 {
    if !enabled() {
        return -1;
    }
    unsafe { ds_prompt_lane_current() }
}

/// The lane tag for a lane-private native object created now: the issuing
/// lane, lane A (0) for objects created outside a pair (they belong to the
/// runtime's own set), -1 (untagged, never checked) without lanes.
pub(crate) fn tag() -> i32 {
    if !enabled() {
        return -1;
    }
    current().max(0)
}

/// After the issuing lane filled a resource both lanes read (an expert slot
/// and its slot-table entry, a lazily uploaded weight): the other lane's
/// stream on `device` waits for it. No-op outside a pair.
pub(crate) fn publish(device: i32) -> Result<()> {
    if current() < 0 {
        return Ok(());
    }
    let code = unsafe { ds_prompt_lanes_publish(device) };
    ensure!(code == 0, "prompt lanes: publish fence on device {device}: CUDA error {code}");
    Ok(())
}

/// Native counters: enters, exits, publish fences, joins, drains, lane-tag
/// violations, slot frees fenced against every stream, enter refusals.
pub(crate) fn native_counters() -> [u64; 8] {
    let mut out = [0u64; 8];
    if enabled() {
        unsafe { ds_prompt_lanes_counters(out.as_mut_ptr()) };
    }
    out
}

/// A worker thread that issues CUDA work for the lane its parent is issuing
/// (the prompt MoE's peer-expert thread): installs the same lane's streams on
/// this thread for its lifetime. Lane -1 does nothing.
pub(crate) struct ThreadLane(bool);
impl ThreadLane {
    pub(crate) fn enter(lane: i32) -> Result<Self> {
        if lane < 0 {
            return Ok(Self(false));
        }
        let code = unsafe { ds_prompt_lane_enter(lane) };
        ensure!(code == 0, "prompt lanes: entering lane {lane} on a worker thread: CUDA error {code}");
        Ok(Self(true))
    }
}
impl Drop for ThreadLane {
    fn drop(&mut self) {
        if self.0 {
            unsafe { ds_prompt_lane_exit() };
        }
    }
}

// ---- Stage 2: threaded issue (`WW_PROMPT_LANES_THREADED=1`) -----------------
//
// docs/notes/prompt-lanes-threaded-2026-12-17.md §4. Lane A issues from the
// engine thread, lane B from a scoped thread. The engine is one `&mut
// Runtime` (expert slots, pools, lazily uploaded weights, the cold stream are
// shared and host-serialised), so only the holder of the issue baton runs
// engine code. A lane hands the baton over only where it holds no shared
// state in flight: in a host wait (`wait_unlocked`: the router read-back, the
// Engram rows), between two halves when the other lane is waiting
// (`baton_yield`), and while it waits for the other lane's attention half
// (same-session order, `baton_wait_attention`). On every take the lane's
// resources are installed (`swap_lane_resources`) and its per-issue context
// restored; on every hand-over that context is saved.

/// The per-issue fields a lane sets that the other lane's code also writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IssueContext {
    pub(crate) device: i32,
    pub(crate) moe_y_b16: bool,
}

#[derive(Debug, Default)]
struct BatonState {
    holder: Option<usize>,
    wanting: [bool; 2],
    /// Attention halves each lane has issued (same-session order).
    issued: [usize; 2],
    /// The lane failed or finished: never waited for again.
    gone: [bool; 2],
    ctx: [Option<IssueContext>; 2],
}

/// The issue baton of one threaded pair. CPU-only; `baton_*` below tie it to
/// the runtime.
#[derive(Default)]
pub(crate) struct Baton {
    state: std::sync::Mutex<BatonState>,
    cv: std::sync::Condvar,
}

impl Baton {
    fn lock(&self) -> std::sync::MutexGuard<'_, BatonState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Block until `lane` holds the baton; returns the context it saved last.
    pub(crate) fn take(&self, lane: usize) -> Option<IssueContext> {
        let start = std::time::Instant::now();
        let mut st = self.lock();
        st.wanting[lane] = true;
        while st.holder.is_some_and(|h| h != lane) {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.holder = Some(lane);
        st.wanting[lane] = false;
        let ctx = st.ctx[lane];
        drop(st);
        crate::model::prompt_lanes::stats::baton_take();
        crate::model::prompt_lanes::stats::baton_wait(lane, start.elapsed().as_micros() as u64);
        ctx
    }

    /// Release the baton (`lane` must hold it), saving `ctx` for its next
    /// take. A waiting other lane gets it directly (so a lane that gives and
    /// takes again at once cannot starve the other).
    pub(crate) fn give(&self, lane: usize, ctx: IssueContext) {
        let mut st = self.lock();
        debug_assert_eq!(st.holder, Some(lane), "baton released by a lane that does not hold it");
        st.ctx[lane] = Some(ctx);
        if st.holder == Some(lane) {
            st.holder = st.wanting[lane ^ 1].then_some(lane ^ 1);
        }
        drop(st);
        self.cv.notify_all();
    }

    /// Whether the other lane waits for the baton.
    pub(crate) fn other_wants(&self, lane: usize) -> bool {
        self.lock().wanting[lane ^ 1]
    }

    /// Same-session order: may `lane` issue its attention half of `layer`?
    pub(crate) fn attention_ready(&self, lane: usize, layer: usize) -> bool {
        let st = self.lock();
        crate::model::prompt_lanes::attention_ready(lane, layer, st.issued, st.gone)
    }

    /// Block (without the baton) until `lane` may issue attention `layer`.
    fn wait_attention(&self, lane: usize, layer: usize) {
        let mut st = self.lock();
        while !crate::model::prompt_lanes::attention_ready(lane, layer, st.issued, st.gone) {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// `lane` issued one more attention half.
    pub(crate) fn note_attention(&self, lane: usize) {
        self.lock().issued[lane] += 1;
        self.cv.notify_all();
    }

    /// `lane` is done (finished or failed): release the baton if it holds
    /// it and never be waited for again.
    pub(crate) fn finish(&self, lane: usize) {
        let mut st = self.lock();
        st.gone[lane] = true;
        st.wanting[lane] = false;
        if st.holder == Some(lane) {
            st.holder = st.wanting[lane ^ 1].then_some(lane ^ 1);
        }
        drop(st);
        self.cv.notify_all();
    }

    /// Both lanes start from the runtime's context at the pair's start (so
    /// neither inherits a half-issued call's one-shot fields from the other).
    pub(crate) fn seeded(ctx: IssueContext) -> Self {
        let baton = Self::default();
        baton.lock().ctx = [Some(ctx); 2];
        baton
    }

    #[cfg(test)]
    fn holder(&self) -> Option<usize> {
        self.lock().holder
    }
}

thread_local! {
    /// The baton this thread issues under and its lane (threaded pairs only).
    static CURRENT: std::cell::Cell<Option<(*const Baton, usize)>> = const { std::cell::Cell::new(None) };
}

/// Marks the calling thread as lane `lane` of `baton` for its lifetime
/// (`wait_unlocked` finds it). The baton outlives the guard (both live in
/// the pair's thread scope).
pub(crate) struct BatonThread;
impl BatonThread {
    pub(crate) fn enter(baton: &Baton, lane: usize) -> Self {
        CURRENT.with(|c| c.set(Some((baton as *const Baton, lane))));
        Self
    }
}
impl Drop for BatonThread {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(None));
    }
}

impl Runtime {
    pub(crate) fn issue_context(&self) -> IssueContext {
        IssueContext {
            device: self.device,
            moe_y_b16: self.moe_y_b16,
        }
    }

    /// After a take: lane `lane`'s resources installed, its context back.
    fn resume_lane(&mut self, lane: usize, ctx: Option<IssueContext>) -> Result<()> {
        let installed = self.lanes.as_ref().context("prompt lanes not open")?.installed;
        if installed != lane {
            self.swap_lane_resources();
        }
        if let Some(ctx) = ctx {
            self.device = ctx.device;
            self.moe_y_b16 = ctx.moe_y_b16;
        }
        checked(unsafe { super::ds_set_device(self.device) })
    }

    /// Take the baton for `lane` (blocking) and resume its issue state.
    pub(crate) fn baton_take(&mut self, baton: &Baton, lane: usize) -> Result<()> {
        let ctx = baton.take(lane);
        self.resume_lane(lane, ctx)
    }

    /// Between halves: hand the baton to the other lane if it waits.
    pub(crate) fn baton_yield(&mut self, baton: &Baton, lane: usize) -> Result<()> {
        if !baton.other_wants(lane) {
            return Ok(());
        }
        baton.give(lane, self.issue_context());
        self.baton_take(baton, lane)
    }

    /// Same-session order: wait (baton released) until `lane` may issue its
    /// attention half of `layer`.
    pub(crate) fn baton_wait_attention(&mut self, baton: &Baton, lane: usize, layer: usize) -> Result<()> {
        if baton.attention_ready(lane, layer) {
            return Ok(());
        }
        let start = std::time::Instant::now();
        baton.give(lane, self.issue_context());
        baton.wait_attention(lane, layer);
        crate::model::prompt_lanes::stats::dep_wait(lane, start.elapsed().as_micros() as u64);
        self.baton_take(baton, lane)
    }

    /// The lane is done: give the baton up for good.
    pub(crate) fn baton_finish(&mut self, baton: &Baton, lane: usize) {
        baton.finish(lane);
    }

}

/// Whether this thread issues a lane of a threaded pair (`BatonThread`).
pub(crate) fn on_threaded_lane() -> bool {
    CURRENT.with(|c| c.get().is_some())
}

/// A host wait that needs no engine state (an event the lane recorded, a
/// channel of its own worker). On a threaded pair's lane the baton is
/// released for its duration, so the other lane issues meanwhile; anywhere
/// else `wait` just runs. `rt` goes through the call on purpose: the other
/// lane changes the runtime while this one waits.
pub(crate) fn wait_unlocked<R>(rt: &mut Runtime, wait: impl FnOnce() -> R) -> R {
    let Some((baton, lane)) = CURRENT.with(|c| c.get()) else {
        return wait();
    };
    // SAFETY: `BatonThread` is dropped before the baton (same scope).
    let baton = unsafe { &*baton };
    let start = std::time::Instant::now();
    baton.give(lane, rt.issue_context());
    let out = wait();
    crate::model::prompt_lanes::stats::unlocked_wait(lane, start.elapsed().as_micros() as u64);
    let ctx = baton.take(lane);
    if let Err(error) = rt.resume_lane(lane, ctx) {
        // Only a failing cudaSetDevice; the next CUDA call reports it again.
        eprintln!("prompt lanes: resuming lane {lane} after a released wait: {error:#}");
    }
    out
}

/// One lane's swappable resources (the set that is not installed).
#[derive(Default)]
pub(crate) struct LaneResources {
    contexts: HashMap<i32, *mut c_void>,
    parallel: Option<parallel_dense::ParallelDense>,
    attention_scratch: crate::attention::Workspace,
    peer_picks: crate::copy_hide::PeerPicks,
    moe: crate::moe::LaneMoe,
}

pub(crate) struct Lanes {
    /// The lane that is not installed in the runtime.
    other: LaneResources,
    /// The lane whose resources are installed (0 outside a pair).
    installed: usize,
}

impl Lanes {
    fn drop_contexts(&mut self) {
        for (_, ctx) in self.other.contexts.drain() {
            super::dev_dense_destroy(ctx);
        }
    }
}

fn free_bytes(device: i32) -> Option<usize> {
    let (mut free, mut total) = (0usize, 0usize);
    unsafe { (cudaSetDevice(device) == 0 && cudaMemGetInfo(&mut free, &mut total) == 0).then_some(free) }
}

impl Runtime {
    /// Boot (`WW_PROMPT_LANES=2`): create both lanes' streams and lane B's
    /// objects (dense contexts with the legacy workspace size, a second TP
    /// link set). Lane B's grow-only buffers (TP staging, LT / kernel / cold
    /// scratch, peer link, attention workspace) grow on its first chunks, like
    /// lane A's. `Ok(None)`: lanes unavailable (no stream tracking); any error
    /// leaves the runtime as it was (the caller falls back to one lane).
    pub(crate) fn open_prompt_lanes(&mut self) -> Result<Option<[usize; 2]>> {
        ensure!(self.lanes.is_none(), "prompt lanes already open");
        let devices = self.devices;
        let before = devices.map(free_bytes);
        let code = unsafe { ds_prompt_lanes_prepare(devices.as_ptr(), 2) };
        checked(unsafe { super::ds_set_device(self.device) })?;
        if code == anyhow_not_supported() {
            return Ok(None);
        }
        ensure!(code == 0, "prompt lane streams: CUDA error {code}");
        let workspace = super::dense_contexts::workspace()?;
        let mut other = LaneResources::default();
        let created = (|| -> Result<()> {
            for dev in devices {
                let ctx = super::create_dense_context(dev, super::dense_contexts::Role::PromptLaneB, workspace)?;
                unsafe { ds_dense_set_lane(ctx, 1) };
                other.contexts.insert(dev, ctx);
            }
            if self.parallel.is_some() {
                other.parallel = Some(parallel_dense::ParallelDense::new(devices)?);
            }
            Ok(())
        })();
        if let Err(error) = created {
            for (_, ctx) in other.contexts.drain() {
                super::dev_dense_destroy(ctx);
            }
            checked(unsafe { super::ds_set_device(self.device) })?;
            return Err(error);
        }
        // Lane A is the runtime's own set: tag its contexts so a lane B call
        // that reached one would fail instead of sharing its scratch.
        for ctx in self.contexts.values() {
            unsafe { ds_dense_set_lane(*ctx, 0) };
        }
        let after = devices.map(free_bytes);
        let mut boot_bytes = [0usize; 2];
        for i in 0..2 {
            if let (Some(b), Some(a)) = (before[i], after[i]) {
                boot_bytes[i] = b.saturating_sub(a);
            }
        }
        checked(unsafe { super::ds_set_device(self.device) })?;
        self.lanes = Some(Box::new(Lanes { other, installed: 0 }));
        ENABLED.store(true, Relaxed);
        Ok(Some(boot_bytes))
    }

    pub(crate) fn prompt_lanes_open(&self) -> bool {
        self.lanes.is_some()
    }

    fn swap_lane_resources(&mut self) {
        let lanes = self.lanes.as_mut().expect("prompt lanes");
        std::mem::swap(&mut self.contexts, &mut lanes.other.contexts);
        std::mem::swap(&mut self.parallel, &mut lanes.other.parallel);
        std::mem::swap(&mut self.attention_scratch, &mut lanes.other.attention_scratch);
        std::mem::swap(&mut self.peer_picks, &mut lanes.other.peer_picks);
        self.moe_cache.swap_lane(&mut lanes.other.moe);
        lanes.installed ^= 1;
    }

    /// Issue the following calls as `lane` (0 = A, 1 = B): its resources
    /// installed, its streams entered on this thread. Leaves any lane first.
    pub(crate) fn lane_enter(&mut self, lane: usize) -> Result<()> {
        ensure!(lane < 2, "invalid prompt lane {lane}");
        let installed = self.lanes.as_ref().context("prompt lanes not open")?.installed;
        unsafe { ds_prompt_lane_exit() };
        if installed != lane {
            self.swap_lane_resources();
        }
        let code = unsafe { ds_prompt_lane_enter(lane as i32) };
        ensure!(code == 0, "prompt lanes: entering lane {lane}: CUDA error {code}");
        Ok(())
    }

    /// Leave the lanes: legacy streams on this thread, lane A's resources
    /// installed. Never fails; a no-op without lanes.
    pub(crate) fn lane_leave(&mut self) {
        let Some(lanes) = self.lanes.as_ref() else { return };
        let installed = lanes.installed;
        unsafe { ds_prompt_lane_exit() };
        if installed != 0 {
            self.swap_lane_resources();
        }
    }

    /// Re-select the runtime's current device (after per-device calls).
    pub(crate) fn lanes_restore_device(&self) -> Result<()> {
        checked(unsafe { super::ds_set_device(self.device) })
    }

    /// After both lanes of a pair were issued (outside the lanes): the legacy
    /// streams wait for both lanes' queued work.
    pub(crate) fn lanes_join(&mut self) -> Result<()> {
        let code = unsafe { ds_prompt_lanes_join() };
        checked(unsafe { super::ds_set_device(self.device) })?;
        ensure!(code == 0, "prompt lanes: join: CUDA error {code}");
        Ok(())
    }

    /// Error path: wait for both lanes' streams before a failed pair's
    /// buffers can drop. Returns the first CUDA error (0 = clean).
    pub(crate) fn lanes_drain(&mut self) -> i32 {
        let code = unsafe { ds_prompt_lanes_drain() };
        let _ = unsafe { super::ds_set_device(self.device) };
        code
    }

    /// Device bytes held by one lane's grow-only prompt buffers, per runtime
    /// device (TP staging, dense context buffers, MoE kernel / cold scratch,
    /// peer link, attention workspace, persistent peer picks).
    pub(crate) fn lane_bytes(&self, lane: usize) -> [usize; 2] {
        let Some(lanes) = self.lanes.as_ref() else { return [0; 2] };
        let devices = self.devices;
        let mine = lanes.installed == lane;
        let (contexts, parallel, workspace, moe) = if mine {
            (&self.contexts, &self.parallel, &self.attention_scratch, None)
        } else {
            (&lanes.other.contexts, &lanes.other.parallel, &lanes.other.attention_scratch, Some(&lanes.other.moe))
        };
        let mut out = [0usize; 2];
        for (i, dev) in devices.iter().enumerate() {
            let mut bytes = contexts.get(dev).map_or(0, |c| unsafe { ds_dense_buffer_bytes(*c) });
            bytes += parallel.as_ref().map_or(0, |p| p.device_bytes(*dev));
            bytes += workspace.device_bytes(*dev);
            bytes += match moe {
                Some(m) => m.device_bytes(*dev),
                None => self.moe_cache.installed_lane_bytes(*dev),
            };
            out[i] = bytes;
        }
        out
    }

    /// Lane B's grow-only buffers (`lane_bytes(1)`), for the pair metrics.
    pub(crate) fn lane_b_bytes_now(&self) -> [usize; 2] {
        self.lane_bytes(1)
    }

    /// `WW_PROMPT_BUFFER_RELEASE=1`: free lane B's grow-only buffers above
    /// `floor` (the same classes and rules as lane A's) plus its attention
    /// workspace and peer picks. Between scheduler steps only (no pair in
    /// flight): lane A is installed and no lane is entered.
    pub(crate) fn release_lane_b(&mut self, floor: usize) -> Result<usize> {
        let Some(lanes) = self.lanes.as_ref() else { return Ok(0) };
        ensure!(lanes.installed == 0 && current() < 0, "prompt lane B released while a pair is issued");
        self.swap_lane_resources();
        let released = (|| -> Result<usize> {
            let mut bytes = self.parallel.as_mut().map_or(0, |p| p.release_above(floor));
            let mut devices: Vec<_> = self.contexts.keys().copied().collect();
            devices.sort_unstable();
            for device in devices {
                bytes += unsafe { super::ds_dense_release_prompt(self.contexts[&device], floor) };
            }
            for dev in self.devices {
                bytes += self.attention_scratch.device_bytes(dev);
            }
            self.attention_scratch = Default::default();
            self.peer_picks.release();
            let moe = self.moe_cache.release_prompt_buffers(floor)?;
            Ok(bytes + moe.kernel_scratch + moe.cold_scratch + moe.peer_link + moe.rank_io)
        })();
        self.swap_lane_resources();
        checked(unsafe { super::ds_set_device(self.device) })?;
        released
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        self.drop_contexts();
    }
}

/// `cudaErrorNotSupported` (801): `ds_prompt_lanes_prepare` without stream tracking.
fn anyhow_not_supported() -> i32 {
    801
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn ds_prompt_lanes_selftest(mode: i32, ns: u64, out: *mut i64) -> i32;
    }

    /// `cuda_prompt_lanes_streams_ordering` (GPU agent, no weights): the lane
    /// stream protocol on the real devices. Lane B reads what lane A wrote
    /// late only when the publish fence orders it (negative control: without
    /// it lane B reads the stale value); two lanes' kernels overlap (no
    /// implicit ordering between the lane streams); a legacy-stream kernel
    /// issued after both waits for both (the lane streams are blocking: a
    /// missed legacy call is a barrier, not a race). Run:
    ///   WW_FREE_ALL_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///     cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///     cuda_prompt_lanes_streams_ordering -- --ignored --nocapture
    #[test]
    #[ignore = "requires two GPUs (CUDA_VISIBLE_DEVICES) and WW_FREE_ALL_DEVICES=1"]
    fn cuda_prompt_lanes_streams_ordering() {
        assert_eq!(crate::env::var("WW_FREE_ALL_DEVICES").as_deref(), Ok("1"), "lanes need stream tracking");
        let devices = [0i32, 1];
        assert_eq!(unsafe { ds_prompt_lanes_prepare(devices.as_ptr(), 2) }, 0);
        let run = |mode: i32, ns: u64| {
            let mut out = [0i64; 3];
            let rc = unsafe { ds_prompt_lanes_selftest(mode, ns, out.as_mut_ptr()) };
            assert_eq!(rc, 0, "self-test mode {mode}: CUDA error {rc}");
            out
        };
        let late = 200_000_000; // 200 ms: the reader runs long before the write
        let fenced = run(0, late);
        assert_eq!(fenced[0], 7, "lane B read before lane A's published write");
        let unfenced = run(1, late);
        assert_eq!(unfenced[0], 0, "negative control: lane B waited without a publish fence (implicit cross-lane ordering)");
        let spin = 100_000_000; // 100 ms each
        let overlap = run(2, spin);
        assert!(overlap[2] < 150_000_000, "the two lanes did not overlap: {} ms for 2 x 100 ms", overlap[2] / 1_000_000);
        let barrier = run(3, spin);
        assert_eq!((barrier[0], barrier[1]), (1, 2), "a legacy-stream kernel ran before both lanes' work");
        eprintln!(
            "prompt lanes ordering: fenced {} / unfenced {}; overlap {} ms for 2 x 100 ms; legacy barrier ok",
            fenced[0], unfenced[0], overlap[2] / 1_000_000
        );
    }

    #[test]
    fn baton_hands_over_and_keeps_each_lanes_context() {
        let baton = Baton::default();
        assert_eq!(baton.take(0), None);
        assert_eq!(baton.holder(), Some(0));
        let a = IssueContext { device: 0, moe_y_b16: true };
        let b = IssueContext { device: 1, moe_y_b16: false };
        std::thread::scope(|s| {
            let lane_b = s.spawn(|| {
                // Blocks until lane A gives the baton up.
                let ctx = baton.take(1);
                assert_eq!(ctx, None);
                baton.give(1, b);
            });
            // Wait until lane B asks, then hand over.
            while !baton.other_wants(0) {
                std::thread::yield_now();
            }
            baton.give(0, a);
            lane_b.join().unwrap();
        });
        // Each lane gets back exactly the context it saved.
        assert_eq!(baton.take(0), Some(a));
        baton.give(0, a);
        assert_eq!(baton.take(1), Some(b));
        baton.finish(1);
        assert_eq!(baton.holder(), None);
    }

    #[test]
    fn baton_yield_hands_over_to_a_waiting_lane() {
        // A lane that gives and takes again at once (the between-halves
        // yield) must let the waiting lane run first.
        let baton = Baton::default();
        let ctx = IssueContext { device: 0, moe_y_b16: false };
        baton.take(0);
        let order = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            let b = s.spawn(|| {
                baton.take(1);
                order.lock().unwrap().push(1);
                baton.give(1, ctx);
            });
            while !baton.other_wants(0) {
                std::thread::yield_now();
            }
            baton.give(0, ctx);
            baton.take(0);
            order.lock().unwrap().push(0);
            b.join().unwrap();
        });
        assert_eq!(order.into_inner().unwrap(), [1, 0]);
    }

    #[test]
    fn baton_attention_order_alternates_and_never_waits_for_a_gone_lane() {
        let baton = Baton::default();
        // A0 first; B0 only after A0; A1 only after B0.
        assert!(baton.attention_ready(0, 0));
        assert!(!baton.attention_ready(1, 0));
        baton.note_attention(0);
        assert!(baton.attention_ready(1, 0));
        assert!(!baton.attention_ready(0, 1));
        baton.note_attention(1);
        assert!(baton.attention_ready(0, 1));
        // A failed lane releases the other one at once.
        baton.finish(0);
        assert!(baton.attention_ready(1, 5));
    }

    #[test]
    fn threaded_lanes_issue_in_dependency_order_under_one_baton() {
        // Two threads issue 20 layers of (attention, MoE) halves the way a
        // threaded same-session pair does, yielding between halves; the
        // shared log must show one holder at a time and the alternating
        // attention order.
        let baton = Baton::default();
        let log = std::sync::Mutex::new(Vec::new());
        let active = std::sync::atomic::AtomicUsize::new(0);
        let lane = |l: usize| {
            let ctx = IssueContext { device: l as i32, moe_y_b16: false };
            baton.take(l);
            for layer in 0..20 {
                if !baton.attention_ready(l, layer) {
                    baton.give(l, ctx);
                    baton.wait_attention(l, layer);
                    baton.take(l);
                }
                assert_eq!(active.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 0, "two lanes issued at once");
                log.lock().unwrap().push((l, layer, 'a'));
                active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                baton.note_attention(l);
                if baton.other_wants(l) {
                    baton.give(l, ctx);
                    baton.take(l);
                }
                assert_eq!(active.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 0, "two lanes issued at once");
                log.lock().unwrap().push((l, layer, 'm'));
                active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }
            baton.finish(l);
        };
        std::thread::scope(|s| {
            let b = s.spawn(|| lane(1));
            lane(0);
            b.join().unwrap();
        });
        let log = log.into_inner().unwrap();
        assert_eq!(log.len(), 80);
        let attn: Vec<(usize, usize)> = log.iter().filter(|e| e.2 == 'a').map(|e| (e.0, e.1)).collect();
        let expect: Vec<(usize, usize)> = (0..20).flat_map(|l| [(0, l), (1, l)]).collect();
        assert_eq!(attn, expect, "attention halves must alternate A0 B0 A1 B1 ...");
        // Every MoE half follows its own attention half.
        for (i, e) in log.iter().enumerate() {
            if e.2 == 'm' {
                assert!(log[..i].contains(&(e.0, e.1, 'a')));
            }
        }
    }

    #[test]
    fn tags_and_publish_are_inert_without_lanes() {
        // No boot created lane B in unit tests: nothing is tagged, nothing
        // fences, no native lane call is made.
        assert!(!enabled());
        assert_eq!(current(), -1);
        assert_eq!(tag(), -1);
        publish(0).unwrap();
        assert_eq!(native_counters(), [0; 8]);
        let guard = ThreadLane::enter(-1).unwrap();
        assert!(!guard.0);
    }
}
