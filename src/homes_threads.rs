//! `DS4_HOMES_THREADS=1` (requires `DS4_HOMES=2`, default off): two-home
//! decode steps issue each home's per-layer segment from its own host thread.
//!
//! The merged two-home path (`DS4_HOMES_MERGE=1`) runs, per layer, an
//! attention + dense + residual + router/shared-expert segment for each home's
//! rows on that home's GPU, then one merged expert pass over both. With one
//! host thread the two segments are issued back to back and, since each
//! lane's GPU time is about its issue time, never overlap on the GPUs (see
//! `docs/session-parallel-attention.md`). Here the inference worker issues the
//! first home's segment while a scoped helper thread, bound to the second
//! home's device, issues the second's. They meet once per layer: the helper
//! hands back its segment output and the borrowed device state, the worker
//! runs the rest of the merged expert pass (both devices), and passes the
//! helper its MoE output for the next layer.
//!
//! This module holds the device-independent part: the one-slot mailboxes, the
//! per-step driver (rendezvous, error and panic propagation, ownership of the
//! token that carries the second device's expert cache) and the counters for
//! `/metrics`. The model code supplies the per-layer work as closures; the
//! unit tests below drive the same code with fake lanes.
use anyhow::{anyhow, Result};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Parsed once; `validate` (called when the model opens) rejects bad values
/// and missing prerequisites before any request runs.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_HOMES_THREADS").as_deref() == Ok("1"))
}

/// Check the flag and its prerequisites: `DS4_HOMES=2` and the merged expert
/// pass (`DS4_HOMES_MERGE` not 0), which is the only path the threads drive.
pub(crate) fn validate(homes: usize, merge: bool) -> Result<bool> {
    gate(crate::moe::switch("DS4_HOMES_THREADS", false)?, homes, merge)
}

fn gate(on: bool, homes: usize, merge: bool) -> Result<bool> {
    anyhow::ensure!(!on || homes == 2, "DS4_HOMES_THREADS=1 requires DS4_HOMES=2");
    anyhow::ensure!(!on || merge, "DS4_HOMES_THREADS=1 requires the merged expert pass (DS4_HOMES_MERGE=1)");
    Ok(on)
}

/// How long a waiting thread spins before parking on the condition variable
/// (`DS4_HOMES_THREADS_SPIN_US`, default 20 µs). Waking a parked thread costs
/// a futex round trip; the segments differ by tens of microseconds per layer.
fn spin() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("DS4_HOMES_THREADS_SPIN_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20)
    }))
}

// ---------------------------------------------------------------------------
// Counters (`/metrics` → `homes_threads`). Present only when the flag is on.

static STEPS: AtomicU64 = AtomicU64::new(0);
static LAYERS: AtomicU64 = AtomicU64::new(0);
static SERIAL_STEPS: AtomicU64 = AtomicU64::new(0);
static STOPPED_STEPS: AtomicU64 = AtomicU64::new(0);
static FAILED_STEPS: AtomicU64 = AtomicU64::new(0);
static WAIT_MAIN_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_HELPER_NS: AtomicU64 = AtomicU64::new(0);
static LEND_NS: AtomicU64 = AtomicU64::new(0);
static MAX_WAIT_MAIN_NS: AtomicU64 = AtomicU64::new(0);
static MAX_WAIT_HELPER_NS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// Two-home target passes issued by two host threads.
    pub homes_threads_steps: u64,
    /// Layers issued that way (40 per complete step).
    pub layers: u64,
    /// Two-home passes that ran on the single thread (merged-path
    /// preconditions not met: prompt rows, batch over 512 rows, a lane dead
    /// at entry, or graph/slot-table prerequisites).
    pub serial_steps: u64,
    /// Threaded passes that left the threads early because a lane's sessions
    /// all failed in attention; the remaining layers ran serially.
    pub stopped_steps: u64,
    /// Threaded passes that returned an error.
    pub failed_steps: u64,
    /// Per threaded step: time the worker (first home) waited at the
    /// per-layer rendezvous for the helper's segment, summed over layers.
    pub wait_ms_per_step_main: f64,
    /// Per threaded step: time the helper (second home) waited for its next
    /// layer, i.e. the merged expert pass plus the worker's lag.
    pub wait_ms_per_step_helper: f64,
    /// Largest single-step wait of either thread since boot.
    pub max_wait_ms_main: f64,
    pub max_wait_ms_helper: f64,
    /// Per threaded step: lending the second home's device state to the
    /// helper and taking it back (host time on the worker).
    pub lend_ms_per_step: f64,
}

pub(crate) fn stats() -> Stats {
    let steps = STEPS.load(Ordering::Relaxed);
    let per = |ns: &AtomicU64| {
        if steps == 0 {
            0.0
        } else {
            ns.load(Ordering::Relaxed) as f64 / steps as f64 / 1e6
        }
    };
    Stats {
        homes_threads_steps: steps,
        layers: LAYERS.load(Ordering::Relaxed),
        serial_steps: SERIAL_STEPS.load(Ordering::Relaxed),
        stopped_steps: STOPPED_STEPS.load(Ordering::Relaxed),
        failed_steps: FAILED_STEPS.load(Ordering::Relaxed),
        wait_ms_per_step_main: per(&WAIT_MAIN_NS),
        wait_ms_per_step_helper: per(&WAIT_HELPER_NS),
        max_wait_ms_main: MAX_WAIT_MAIN_NS.load(Ordering::Relaxed) as f64 / 1e6,
        max_wait_ms_helper: MAX_WAIT_HELPER_NS.load(Ordering::Relaxed) as f64 / 1e6,
        lend_ms_per_step: per(&LEND_NS),
    }
}

/// Forget the boot warm-up's passes so the metrics describe served traffic.
pub(crate) fn reset() {
    for c in [
        &STEPS, &LAYERS, &SERIAL_STEPS, &STOPPED_STEPS, &FAILED_STEPS, &WAIT_MAIN_NS,
        &WAIT_HELPER_NS, &LEND_NS, &MAX_WAIT_MAIN_NS, &MAX_WAIT_HELPER_NS,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn count_serial() {
    SERIAL_STEPS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn add_lend(spent: Duration) {
    LEND_NS.fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
}

/// Record one driven step. `DS4_STEP_TIMING=1` also prints averages every
/// 256 threaded steps next to the `step-timing` line.
fn record(report: &Report, exit: &Result<Exit>) {
    STEPS.fetch_add(1, Ordering::Relaxed);
    LAYERS.fetch_add(report.layers as u64, Ordering::Relaxed);
    let main = report.wait_main.as_nanos() as u64;
    let helper = report.wait_helper.as_nanos() as u64;
    WAIT_MAIN_NS.fetch_add(main, Ordering::Relaxed);
    WAIT_HELPER_NS.fetch_add(helper, Ordering::Relaxed);
    MAX_WAIT_MAIN_NS.fetch_max(main, Ordering::Relaxed);
    MAX_WAIT_HELPER_NS.fetch_max(helper, Ordering::Relaxed);
    match exit {
        Ok(Exit::Stopped(_)) => {
            STOPPED_STEPS.fetch_add(1, Ordering::Relaxed);
        }
        Err(_) => {
            FAILED_STEPS.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Exit::Complete) => (),
    }
    static TIMING: OnceLock<bool> = OnceLock::new();
    let timing = *TIMING.get_or_init(|| std::env::var("DS4_STEP_TIMING").as_deref() == Ok("1"));
    if timing && STEPS.load(Ordering::Relaxed).is_multiple_of(256) {
        let s = stats();
        eprintln!(
            "homes-threads steps={} wait_main_ms={:.2} wait_helper_ms={:.2} lend_ms={:.3} serial_steps={} stopped={} failed={}",
            s.homes_threads_steps,
            s.wait_ms_per_step_main,
            s.wait_ms_per_step_helper,
            s.lend_ms_per_step,
            s.serial_steps,
            s.stopped_steps,
            s.failed_steps
        );
    }
}

// ---------------------------------------------------------------------------
// One-slot mailbox: `put` stores a value and wakes the taker; `take` spins
// briefly, then parks. Closing (either endpoint going away, including by
// unwinding) wakes a parked taker, which then sees `None`.

struct Slot<T> {
    state: Mutex<SlotState<T>>,
    ready: AtomicBool,
    cv: Condvar,
    /// Takers currently parked on `cv` (read by the tests).
    parked: AtomicU64,
}

struct SlotState<T> {
    value: Option<T>,
    closed: bool,
}

impl<T> Slot<T> {
    fn new() -> Self {
        Self {
            state: Mutex::new(SlotState { value: None, closed: false }),
            ready: AtomicBool::new(false),
            cv: Condvar::new(),
            parked: AtomicU64::new(0),
        }
    }

    /// Store `value` for the taker. Returns it back if the slot is closed.
    /// The protocol never has two values in flight per direction.
    fn put(&self, value: T) -> std::result::Result<(), T> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.closed {
            return Err(value);
        }
        assert!(s.value.is_none(), "two-home mailbox overrun");
        s.value = Some(value);
        self.ready.store(true, Ordering::Release);
        drop(s);
        self.cv.notify_one();
        Ok(())
    }

    /// Wait for a value. `None` once the slot is closed and empty.
    fn take(&self, spin: Duration) -> Option<T> {
        let deadline = Instant::now() + spin;
        while !self.ready.load(Ordering::Acquire) && Instant::now() < deadline {
            std::hint::spin_loop();
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(v) = s.value.take() {
                self.ready.store(false, Ordering::Release);
                return Some(v);
            }
            if s.closed {
                return None;
            }
            self.parked.fetch_add(1, Ordering::SeqCst);
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
            self.parked.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn close(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.closed = true;
        drop(s);
        self.cv.notify_all();
    }
}

enum ToHelper<I, T> {
    /// Issue `layer`: apply `input` (the previous layer's result for this
    /// lane), run the segment, give the token back.
    Go { layer: usize, input: I, token: T },
    /// Apply the last input, if any, and return.
    Stop { input: Option<I> },
}

struct Done<O, T> {
    layer: usize,
    result: Result<O>,
    token: T,
}

struct Link<I, O, T> {
    to_helper: Slot<ToHelper<I, T>>,
    to_main: Slot<Done<O, T>>,
}

impl<I, O, T> Link<I, O, T> {
    fn close(&self) {
        self.to_helper.close();
        self.to_main.close();
    }
}

/// Closes both mailboxes when dropped, including during a panic, so the
/// other thread never waits for a peer that is gone.
struct CloseOnDrop<'l, I, O, T>(&'l Link<I, O, T>);
impl<I, O, T> Drop for CloseOnDrop<'_, I, O, T> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// What the worker decides after a layer's rendezvous.
pub(crate) enum Flow<I> {
    /// Continue with the next layer; `I` is the helper's next input.
    Next(I),
    /// Leave the threaded loop after this layer; the helper applies the
    /// input (if any) and returns. The caller finishes the step serially.
    Stop(Option<I>),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    /// Every layer of the range ran threaded.
    Complete,
    /// `Flow::Stop` after this layer.
    Stopped(usize),
}

#[derive(Default, Debug)]
pub(crate) struct Report {
    pub layers: usize,
    pub wait_main: Duration,
    pub wait_helper: Duration,
}

pub(crate) struct Driven<S, T> {
    pub exit: Result<Exit>,
    /// Always `Some` unless the helper died holding it (then `drive` has
    /// already resumed the helper's panic).
    pub token: Option<T>,
    pub state: S,
    pub report: Report,
}

/// Run `layers` with the helper thread issuing the second lane.
///
/// Per layer the worker sends the helper `Go { layer, input, token }`, runs
/// `main_step(m, layer)` concurrently with `helper_step(s, layer, input,
/// token)`, waits for the helper's result and the token, then runs
/// `merge(m, layer, output, token)` alone (it may use the token's device
/// state; it must leave the token as it found it). Errors from either side or
/// from `merge` end the loop after the rendezvous, the helper is stopped
/// without input and joined, and the first error is returned (an error on
/// both sides keeps both messages). A panic on either thread wakes the other
/// and is resumed on the worker after the join. `helper_finish(s, input)`
/// applies the input that `merge` produced for the last layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive<S, T, I, O, M>(
    layers: Range<usize>,
    token: T,
    first: I,
    state: S,
    helper_step: impl FnMut(&mut S, usize, I, &mut T) -> Result<O> + Send,
    helper_finish: impl FnOnce(&mut S, I) -> Result<()> + Send,
    main: &mut M,
    mut main_step: impl FnMut(&mut M, usize) -> Result<()>,
    mut merge: impl FnMut(&mut M, usize, O, &mut T) -> Result<Flow<I>>,
) -> Driven<S, T>
where
    S: Send,
    T: Send,
    I: Send,
    O: Send,
{
    let link: Link<I, O, T> = Link { to_helper: Slot::new(), to_main: Slot::new() };
    let spin = spin();
    let driven = std::thread::scope(|scope| {
        let helper = scope.spawn(|| helper_loop(&link, state, helper_step, helper_finish, spin));
        // Declared after the spawn: on an unwind it closes the mailboxes
        // before the scope joins the helper.
        let _close = CloseOnDrop(&link);
        let mut token = Some(token);
        let mut input = Some(first);
        let mut report = Report::default();
        let mut exit: Result<Exit> = Ok(Exit::Complete);
        let mut last = None;
        for layer in layers {
            let go = ToHelper::Go {
                layer,
                input: input.take().expect("helper input"),
                token: token.take().expect("helper token"),
            };
            if link.to_helper.put(go).is_err() {
                exit = Err(anyhow!("two-home helper thread exited before layer {layer}"));
                break;
            }
            let mine = main_step(main, layer);
            let waited = Instant::now();
            let reply = link.to_main.take(spin);
            report.wait_main += waited.elapsed();
            let Some(done) = reply else {
                exit = Err(anyhow!("two-home helper thread exited during layer {layer}"));
                break;
            };
            assert_eq!(done.layer, layer, "two-home helper answered for the wrong layer");
            token = Some(done.token);
            report.layers += 1;
            match (mine, done.result) {
                (Ok(()), Ok(out)) => {
                    match merge(main, layer, out, token.as_mut().expect("token")) {
                        Ok(Flow::Next(next)) => input = Some(next),
                        Ok(Flow::Stop(next)) => {
                            last = next;
                            exit = Ok(Exit::Stopped(layer));
                            break;
                        }
                        Err(e) => {
                            exit = Err(e);
                            break;
                        }
                    }
                }
                (Err(e), Ok(out)) => {
                    drop(out);
                    exit = Err(e.context(format!("first home, layer {layer}")));
                    break;
                }
                (Ok(()), Err(e)) => {
                    exit = Err(e.context(format!("second home (helper thread), layer {layer}")));
                    break;
                }
                (Err(a), Err(b)) => {
                    exit = Err(a.context(format!(
                        "first home, layer {layer}; the second home failed too: {b:#}"
                    )));
                    break;
                }
            }
        }
        if matches!(exit, Ok(Exit::Complete)) {
            last = input.take();
        }
        // A closed mailbox here means the helper is gone (panicked); the
        // join below resumes its panic.
        let _ = link.to_helper.put(ToHelper::Stop { input: last });
        match helper.join() {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok((state, finished, waited)) => {
                report.wait_helper = waited;
                if let Err(e) = finished {
                    exit = match exit {
                        Ok(_) => Err(e.context("second home (helper thread), final input")),
                        Err(first) => Err(first.context(format!("then the helper's final input failed: {e:#}"))),
                    };
                }
                Driven { exit, token, state, report }
            }
        }
    });
    record(&driven.report, &driven.exit);
    driven
}

fn helper_loop<S, T, I, O>(
    link: &Link<I, O, T>,
    mut state: S,
    mut step: impl FnMut(&mut S, usize, I, &mut T) -> Result<O>,
    finish: impl FnOnce(&mut S, I) -> Result<()>,
    spin: Duration,
) -> (S, Result<()>, Duration) {
    let _close = CloseOnDrop(link);
    let mut waited = Duration::ZERO;
    loop {
        let started = Instant::now();
        let message = link.to_helper.take(spin);
        waited += started.elapsed();
        match message {
            // The worker is gone (it panicked; the scope resumes that panic).
            None => return (state, Ok(()), waited),
            Some(ToHelper::Stop { input }) => {
                let finished = match input {
                    Some(input) => finish(&mut state, input),
                    None => Ok(()),
                };
                return (state, finished, waited);
            }
            Some(ToHelper::Go { layer, input, mut token }) => {
                let result = step(&mut state, layer, input, &mut token);
                // After an error the worker stops the loop with `Stop`.
                if link.to_main.put(Done { layer, result, token }).is_err() {
                    return (state, Ok(()), waited);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    /// A fake lane: logs what it did; can fail or panic at a given layer.
    #[derive(Default)]
    struct Lane {
        log: Vec<String>,
        fail_at: Option<usize>,
        panic_at: Option<usize>,
        finished: Option<usize>,
    }

    struct Main {
        lane: Lane,
        merges: Vec<usize>,
        merge_fail_at: Option<usize>,
        merge_panic_at: Option<usize>,
        stop_at: Option<usize>,
    }

    fn main_lane() -> Main {
        Main { lane: Lane::default(), merges: Vec::new(), merge_fail_at: None, merge_panic_at: None, stop_at: None }
    }

    /// The token stands in for the second device's expert cache: a counter
    /// that each side increments while it holds it.
    #[derive(Debug)]
    struct Token(usize);

    fn run(helper: Lane, main: &mut Main, layers: Range<usize>) -> Driven<Lane, Token> {
        drive(
            layers,
            Token(0),
            0usize,
            helper,
            |lane: &mut Lane, layer, input: usize, token: &mut Token| {
                token.0 += 1;
                if lane.panic_at == Some(layer) {
                    panic!("helper panic at {layer}");
                }
                if lane.fail_at == Some(layer) {
                    anyhow::bail!("helper failure at {layer}");
                }
                lane.log.push(format!("h{layer}<{input}"));
                Ok(layer * 10)
            },
            |lane: &mut Lane, input| {
                if lane.fail_at == Some(usize::MAX) {
                    anyhow::bail!("helper final failure");
                }
                lane.finished = Some(input);
                Ok(())
            },
            main,
            |m: &mut Main, layer| {
                if m.lane.panic_at == Some(layer) {
                    panic!("main panic at {layer}");
                }
                if m.lane.fail_at == Some(layer) {
                    anyhow::bail!("main failure at {layer}");
                }
                m.lane.log.push(format!("m{layer}"));
                Ok(())
            },
            |m: &mut Main, layer, out: usize, token: &mut Token| {
                token.0 += 1;
                assert_eq!(out, layer * 10, "helper output of this layer");
                if m.merge_fail_at == Some(layer) {
                    anyhow::bail!("merge failure at {layer}");
                }
                if m.merge_panic_at == Some(layer) {
                    panic!("merge panic at {layer}");
                }
                m.merges.push(layer);
                if m.stop_at == Some(layer) {
                    return Ok(Flow::Stop(Some(out + 1)));
                }
                Ok(Flow::Next(out + 1))
            },
        )
    }

    #[test]
    fn complete_step_alternates_and_returns_everything() {
        let mut m = main_lane();
        let d = run(Lane::default(), &mut m, 0..40);
        assert_eq!(d.exit.unwrap(), Exit::Complete);
        assert_eq!(d.report.layers, 40);
        // Each layer the helper sees the previous merge's output.
        assert_eq!(d.state.log[0], "h0<0");
        assert_eq!(d.state.log[1], "h1<1");
        assert_eq!(d.state.log[39], "h39<381");
        assert_eq!(d.state.finished, Some(391), "the last merge output reaches the helper");
        assert_eq!(m.lane.log.len(), 40);
        assert_eq!(m.merges, (0..40).collect::<Vec<_>>());
        assert_eq!(d.token.unwrap().0, 80, "the token visited both sides every layer");
    }

    #[test]
    fn helper_error_stops_after_that_layer_and_returns_the_token() {
        let mut m = main_lane();
        let helper = Lane { fail_at: Some(7), ..Default::default() };
        let d = run(helper, &mut m, 0..40);
        let e = format!("{:#}", d.exit.unwrap_err());
        assert!(e.contains("helper failure at 7") && e.contains("second home"), "{e}");
        assert_eq!(m.lane.log.len(), 8, "the worker's own layer 7 still ran");
        assert_eq!(m.merges, (0..7).collect::<Vec<_>>(), "no merge for the failed layer");
        assert_eq!(d.state.finished, None, "stopped without input");
        assert_eq!(d.token.unwrap().0, 7 * 2 + 1);
    }

    #[test]
    fn main_error_waits_for_the_helper_and_returns_the_token() {
        let mut m = main_lane();
        m.lane.fail_at = Some(3);
        let d = run(Lane::default(), &mut m, 0..40);
        let e = format!("{:#}", d.exit.unwrap_err());
        assert!(e.contains("main failure at 3") && e.contains("first home"), "{e}");
        assert_eq!(d.state.log.len(), 4, "the helper finished its layer 3 before stopping");
        assert_eq!(m.merges, vec![0, 1, 2]);
        assert!(d.token.is_some());
    }

    #[test]
    fn errors_on_both_sides_keep_both_messages() {
        let mut m = main_lane();
        m.lane.fail_at = Some(5);
        let helper = Lane { fail_at: Some(5), ..Default::default() };
        let d = run(helper, &mut m, 0..40);
        let e = format!("{:#}", d.exit.unwrap_err());
        assert!(e.contains("main failure at 5") && e.contains("helper failure at 5"), "{e}");
    }

    #[test]
    fn merge_error_and_stop() {
        let mut m = main_lane();
        m.merge_fail_at = Some(5);
        let d = run(Lane::default(), &mut m, 0..40);
        assert!(format!("{:#}", d.exit.unwrap_err()).contains("merge failure at 5"));
        assert_eq!(d.state.log.len(), 6);
        assert!(d.token.is_some());

        let mut m = main_lane();
        m.stop_at = Some(10);
        let d = run(Lane::default(), &mut m, 0..40);
        assert_eq!(d.exit.unwrap(), Exit::Stopped(10));
        assert_eq!(d.state.finished, Some(101), "the stop input is applied by the helper");
        assert_eq!(m.merges.last(), Some(&10));
    }

    #[test]
    fn a_partial_range_starts_where_asked() {
        let mut m = main_lane();
        let d = run(Lane::default(), &mut m, 20..23);
        assert_eq!(d.exit.unwrap(), Exit::Complete);
        assert_eq!(m.merges, vec![20, 21, 22]);
        assert_eq!(d.state.log, vec!["h20<0", "h21<201", "h22<211"]);
    }

    #[test]
    fn helper_panic_wakes_the_worker_and_is_resumed() {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut m = main_lane();
            let helper = Lane { panic_at: Some(4), ..Default::default() };
            run(helper, &mut m, 0..40)
        }));
        let payload = caught.err().expect("the helper's panic reaches the worker");
        let message = payload.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(message.contains("helper panic at 4"), "{message}");
    }

    #[test]
    fn worker_panic_wakes_the_helper() {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut m = main_lane();
            m.lane.panic_at = Some(2);
            run(Lane::default(), &mut m, 0..40)
        }));
        let payload = caught.err().expect("the worker's panic propagates");
        let message = payload.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(message.contains("main panic at 2"), "{message}");
    }

    /// The two segments of a layer run at the same time: each side waits (with
    /// a timeout) for the other to have started the same layer.
    #[test]
    fn segments_overlap() {
        let started = Arc::new([AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX)]);
        let meet = |me: usize, other: usize, layer: usize, s: &[AtomicUsize; 2]| -> Result<()> {
            s[me].store(layer, Ordering::SeqCst);
            let t = Instant::now();
            while s[other].load(Ordering::SeqCst) != layer {
                anyhow::ensure!(t.elapsed() < Duration::from_secs(5), "segments did not overlap at {layer}");
                std::thread::yield_now();
            }
            Ok(())
        };
        let (a, b) = (started.clone(), started.clone());
        let mut unit = ();
        let d = drive(
            0..8,
            (),
            (),
            (),
            move |_: &mut (), layer, _: (), _: &mut ()| meet(1, 0, layer, &b),
            |_: &mut (), _: ()| Ok(()),
            &mut unit,
            move |_: &mut (), layer| meet(0, 1, layer, &a),
            |_: &mut (), _, _: (), _: &mut ()| Ok(Flow::Next(())),
        );
        d.exit.unwrap();
    }

    #[test]
    fn helper_final_step_error_fails_the_pass_with_the_token_back() {
        let mut m = main_lane();
        let helper = Lane { fail_at: Some(usize::MAX), ..Default::default() };
        let d = run(helper, &mut m, 0..40);
        let e = format!("{:#}", d.exit.unwrap_err());
        assert!(e.contains("helper final failure") && e.contains("final input"), "{e}");
        assert_eq!(m.merges.len(), 40, "every layer ran");
        assert_eq!(d.token.unwrap().0, 80);
    }

    #[test]
    fn merge_panic_wakes_the_parked_helper() {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut m = main_lane();
            m.merge_panic_at = Some(6);
            run(Lane::default(), &mut m, 0..40)
        }));
        let payload = caught.err().expect("the merge panic propagates");
        let message = payload.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(message.contains("merge panic at 6"), "{message}");
    }

    /// Wait (bounded) until `slot` has a parked taker.
    fn until_parked<T>(slot: &Slot<T>) {
        let t = Instant::now();
        while slot.parked.load(Ordering::SeqCst) == 0 {
            assert!(t.elapsed() < Duration::from_secs(10), "taker never parked");
            std::thread::yield_now();
        }
    }

    #[test]
    fn slot_close_wakes_a_parked_taker() {
        let slot = Arc::new(Slot::<u32>::new());
        let taker = {
            let slot = slot.clone();
            std::thread::spawn(move || slot.take(Duration::ZERO))
        };
        // The taker is blocked in `Condvar::wait`, not spinning.
        until_parked(&slot);
        slot.close();
        assert_eq!(taker.join().unwrap(), None);
        assert_eq!(slot.parked.load(Ordering::SeqCst), 0);
        // A put wakes a parked taker too.
        let slot = Arc::new(Slot::<u32>::new());
        let taker = {
            let slot = slot.clone();
            std::thread::spawn(move || slot.take(Duration::ZERO))
        };
        until_parked(&slot);
        slot.put(5).unwrap();
        assert_eq!(taker.join().unwrap(), Some(5));
        slot.close();
        assert_eq!(slot.put(1), Err(1), "a closed slot refuses values");

        let slot = Slot::new();
        slot.put(7).unwrap();
        slot.close();
        assert_eq!(slot.take(Duration::ZERO), Some(7), "a value put before closing is still delivered");
        assert_eq!(slot.take(Duration::ZERO), None);
    }

    #[test]
    fn the_flag_requires_two_homes_and_the_merge() {
        assert!(gate(true, 1, true).is_err());
        assert!(gate(true, 2, false).is_err());
        assert!(gate(true, 2, true).unwrap());
        assert!(!gate(false, 1, false).unwrap(), "off is valid in any configuration");
    }
}
