//! `WW_PROMPT_LANES=2`: one pair step (docs/notes/prompt-lanes-2026-12-08.md).
//!
//! Two sessions' prompt chunks run through layers 0–19 as lanes A and B: the
//! engine thread issues them in `prompt_lanes::issue_plan` order (lane B half
//! a layer behind lane A), each half with its lane's resources installed
//! (`Runtime::lane_enter`) and its lane's streams entered. After layer 19 both
//! lanes are joined into the legacy streams and each chunk finishes alone
//! (layer 20's hand-off and bounded-replay tail, layers 21–39 when it keeps
//! rows, the logits), lane A first.
//!
//! Exactness: a lane's per-layer body (`lane_attention`, `lane_moe`) is
//! `Model::forward_layers`' loop body for exactly the configuration pairs are
//! limited to (one bounded-replay prompt chunk, Engram rows from the prefetch
//! worker, no feature capture, no decode graph), with the same calls, the same
//! arguments and the same order. Lane B reaches its own scratch through the
//! same fields, so no kernel, shape or split plan changes; only the streams
//! the kernels run on and the interleaving with the other lane do.
use super::{
    batch::history, prompt_lanes, residual, ChunkPlan, ForwardItem, Model, Session, Target, DIM,
};
use crate::{
    attention,
    engram::{with_prefetched_engrams, EngramRows},
    moe,
    runtime::{phase, Dev},
};
use anyhow::{Context, Result};
use std::sync::mpsc::Receiver;

/// Layers issued as lanes (0–19: owner GPU 0, peer GPU 1). Layer 20 moves the
/// residual streams to the other GPU and starts the bounded-replay tail.
pub(super) const LANE_LAYERS: usize = 20;

/// One chunk of a pair.
pub(super) struct PairChunk<'a> {
    pub item: ForwardItem<'a>,
    pub skip_decoder: bool,
    /// `MoeCache::set_prompt_remaining` / `set_prompt_full_path` inputs for
    /// this chunk (per lane: each lane's expert-cache policy fields).
    pub remaining: usize,
    pub new_tokens: usize,
}

fn pair_chunk<'a>(s: &'a mut Session, p: &ChunkPlan) -> PairChunk<'a> {
    PairChunk {
        remaining: s.prompt_len - p.pos,
        new_tokens: s.prompt_len - s.reused,
        skip_decoder: p.skip_decoder,
        item: ForwardItem {
            home: s.home,
            cache: &mut s.cache,
            ids: &s.ids[..s.prompt_len],
            pos: p.pos,
            rows: p.n,
            logit_rows: usize::from(p.last),
            capture_features: p.observe,
            feed: None,
            images: None,
        },
    }
}

struct LaneChunk<'a> {
    item: ForwardItem<'a>,
    skip_decoder: bool,
    remaining: usize,
    new_tokens: usize,
    rows: usize,
    h: Option<Dev>,
    mix: Option<Dev>,
    /// The next layer's attention input (fused residual path).
    prepared: Option<Dev>,
    gathered: Option<EngramRows>,
    engram: Receiver<Result<EngramRows>>,
    /// The FFN input between the attention half and the MoE half.
    ffn: Option<Dev>,
    started: bool,
    /// The chunk left the layer loop (bounded replay with no decoder rows) or
    /// finished layer 39.
    done: bool,
    dead: Option<anyhow::Error>,
    label: &'static str,
    /// Lane B of a same-session pair: its attention in layers 0–19 runs with
    /// the session's second chunk-local set (`AttentionState::swap_lane_local`).
    swap_local: bool,
    /// The drafter's feature rows of a chunk with `capture_features` (layers
    /// 37–39 of its retained rows, captured in the tail as `forward_layers`
    /// captures them).
    features: Option<Dev>,
}

impl<'a> LaneChunk<'a> {
    fn new(c: PairChunk<'a>, engram: Receiver<Result<EngramRows>>, label: &'static str) -> Self {
        Self {
            rows: c.item.rows,
            item: c.item,
            skip_decoder: c.skip_decoder,
            remaining: c.remaining,
            new_tokens: c.new_tokens,
            h: None,
            mix: None,
            prepared: None,
            gathered: None,
            engram,
            ffn: None,
            started: false,
            done: false,
            dead: None,
            label,
            swap_local: false,
            features: None,
        }
    }
}

/// How a pair runs (`prefill_pair`, `prefill_same`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PairMode {
    /// Two consecutive chunks of one session (`WW_PROMPT_LANES_SAME_SESSION`):
    /// lane B's attention follows lane A's per layer (host order and GPU
    /// publish fences), lane B uses the second chunk-local attention set, and
    /// a failing lane fails both.
    pub same: bool,
    /// Lane B issued from its own host thread (`WW_PROMPT_LANES_THREADED`).
    pub threaded: bool,
}

/// A raw pointer handed to the lane B thread of a threaded pair. Only the
/// baton holder dereferences it (note §4).
struct Shared<T>(*mut T);
impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Shared<T> {}
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

impl LaneChunk<'_> {
    fn live(&self) -> bool {
        self.dead.is_none() && !self.done
    }
    /// Fail this lane: its session fails, its buffers drop (the caller has
    /// drained both lanes' streams first).
    fn fail(&mut self, error: anyhow::Error) {
        self.h = None;
        self.mix = None;
        self.prepared = None;
        self.ffn = None;
        self.gathered = None;
        self.features = None;
        if self.dead.is_none() {
            self.dead = Some(error);
        }
    }
}

/// A same-session pair whose one chunk failed: fail the other as well.
fn fail_both_if_one_failed(lanes: &mut [LaneChunk<'_>; 2]) {
    let text = lanes.iter().find_map(|l| l.dead.as_ref().map(|e| format!("{e:#}")));
    if let Some(text) = text {
        for l in lanes.iter_mut() {
            l.fail(anyhow::anyhow!("same-session prompt pair failed: {text}"));
        }
    }
}

impl Model {
    /// Whether this chunk may run as a lane: one bounded-replay chunk of more
    /// than 128 rows on the layer-staged homes, with the Engram rows from the
    /// prefetch worker, no DSpark observe rows (no feature capture), not an
    /// interruptible agent turn, on the full-slot expert path (no TP2 rank
    /// threads), outside the boot warm-up, with lane B open, and without image
    /// rows (the vision encoder stages its weights per device, not per lane).
    pub(super) fn chunk_pairable(&self, session: &Session, plan: &ChunkPlan) -> bool {
        self.rt.prompt_lanes_open()
            && !self.warming
            && plan.replay
            && plan.n > 128
            && !plan.observe
            && !plan.interruptible
            && session.home.is_none()
            && self.overlap_prefill_engram
            && moe::prompt_full_path(session.prompt_len - session.reused)
            && session.images.range(plan.pos, plan.n).is_empty()
    }

    /// Run two prepared chunks as a pair. `None`: lane B's working set could
    /// not be reserved (the caller runs both chunks alone).
    pub(super) fn prefill_pair(
        &mut self,
        a: &mut Session,
        plan_a: &ChunkPlan,
        b: &mut Session,
        plan_b: &ChunkPlan,
    ) -> Option<[Result<super::Step>; 2]> {
        // Admission: make room for what lane B still has to grow to match
        // lane A's buffers (both were sized by the same chunk shapes). A
        // refused reservation runs the two chunks alone instead.
        if !self.admit_lane_b() {
            return None;
        }
        // `prefill_apply`'s release flags for both chunks (the expert-cache
        // inputs are set per lane in `lane_start`).
        if plan_a.n >= 4096 || plan_b.n >= 4096 {
            self.prompt_dirty = true;
        }
        self.prompt_buffers_dirty = true;
        self.rt.set_home(None);
        phase::reset();
        phase::mark_chunk_start();
        let chunk_timer = phase::start();
        let started = std::time::Instant::now();
        self.rt.target_prefill = true;
        let mode = PairMode { same: false, threaded: prompt_lanes::threaded() };
        let [ra, rb] = self.forward_prompt_pair([pair_chunk(a, plan_a), pair_chunk(b, plan_b)], mode);
        self.rt.target_prefill = false;
        a.cache.replay_fresh_window = false;
        b.cache.replay_fresh_window = false;
        phase::report(
            chunk_timer,
            &format!(
                "lanes=2 a: pos={} rows={} skip_decoder={} b: pos={} rows={} skip_decoder={}",
                plan_a.pos, plan_a.n, plan_a.skip_decoder, plan_b.pos, plan_b.n, plan_b.skip_decoder
            ),
        );
        phase::mark_chunk_end();
        prompt_lanes::stats::pair(plan_a.n + plan_b.n, started.elapsed());
        let lane_b = self.rt.lane_b_bytes_now();
        prompt_lanes::stats::lane_b_bytes(lane_b);
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            let lane_a = self.rt.lane_bytes(0);
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            eprintln!(
                "prompt lanes: first pair ({} + {} rows) took {:.3} s; grow-only prompt buffers lane A {:.2} / {:.2} GiB, lane B {:.2} / {:.2} GiB (device0 / device1)",
                plan_a.n,
                plan_b.n,
                started.elapsed().as_secs_f64(),
                gib(lane_a[0]),
                gib(lane_a[1]),
                gib(lane_b[0]),
                gib(lane_b[1])
            );
        });
        if ra.is_err() || rb.is_err() {
            prompt_lanes::stats::pair_failure();
        }
        let ra = self.prefill_finish(a, plan_a, ra);
        let rb = self.prefill_finish(b, plan_b, rb);
        Some([ra, rb])
    }

    /// `WW_PROMPT_LANES_SAME_SESSION=1`: a double prompt step (`plan.n` is
    /// two chunks: the pipeline step rule, `plan_step`) runs its chunks as
    /// lanes A and B of one session (note §3). Chunk A is the serial run's
    /// first chunk (it skips its decoder: the next chunk follows with more
    /// than 128 rows), chunk B keeps the step's decisions. Not pairable, or
    /// lane B's working set refused: the two chunks run one after the other,
    /// exactly as with the flag off.
    pub(super) fn prefill_same(&mut self, s: &mut Session, plan: ChunkPlan) -> Result<super::Step> {
        let half = self.chunk;
        anyhow::ensure!(plan.n == 2 * half && half > 128, "same-session pair shape");
        let (plan_a, plan_b) = super::split_double(plan, half);
        // Chunk B may be the drafter's observed chunk: the lane tail
        // captures its features (`capture_features`).
        let pairable = self.chunk_pairable(s, &plan_a) && self.chunk_pairable(s, &ChunkPlan { observe: false, ..plan_b });
        if !pairable || !self.admit_lane_b() {
            prompt_lanes::stats::same_session_serial();
            let first = self.prefill_run(s, plan_a)?;
            if s.pos != plan_b.pos || first.finished {
                return Ok(first);
            }
            return self.prefill_run(s, plan_b);
        }
        if plan.n >= 4096 {
            self.prompt_dirty = true;
        }
        self.prompt_buffers_dirty = true;
        self.rt.moe_cache.keep_transient_floor()?;
        self.rt.set_home(None);
        phase::reset();
        phase::mark_chunk_start();
        let chunk_timer = phase::start();
        let started = std::time::Instant::now();
        let mode = PairMode { same: true, threaded: prompt_lanes::threaded() };
        self.rt.target_prefill = true;
        let (remaining_a, remaining_b) = (s.prompt_len - plan_a.pos, s.prompt_len - plan_b.pos);
        let new_tokens = s.prompt_len - s.reused;
        let home = s.home;
        let ids = &s.ids[..s.prompt_len];
        let cache: *mut crate::attention::AttentionState = &mut s.cache;
        // SAFETY: both chunks are one session's; their attention calls never
        // overlap on the host (one thread, or the issue baton), lane B uses
        // the second chunk-local set, and the per-layer order is enforced
        // (`attention_ready`, publish fences).
        let item = |pos: usize, rows: usize, logit_rows: usize, capture_features: bool| ForwardItem {
            home,
            cache: unsafe { &mut *cache },
            ids,
            pos,
            rows,
            logit_rows,
            capture_features,
            feed: None,
            images: None,
        };
        let a = PairChunk { item: item(plan_a.pos, plan_a.n, 0, false), skip_decoder: true, remaining: remaining_a, new_tokens };
        let b = PairChunk {
            item: item(plan_b.pos, plan_b.n, usize::from(plan.last), plan_b.observe),
            skip_decoder: plan.skip_decoder,
            remaining: remaining_b,
            new_tokens,
        };
        let [ra, rb] = self.forward_prompt_pair([a, b], mode);
        self.rt.target_prefill = false;
        s.cache.replay_fresh_window = false;
        if !self.store_pending.is_empty() {
            self.finish_store_copies();
        }
        phase::report(
            chunk_timer,
            &format!(
                "pos={} rows={} skip_decoder={} prompt={} reused={} clip={} same=1 threaded={}",
                plan.pos,
                plan.n,
                plan.skip_decoder,
                s.prompt_len,
                s.reused,
                u8::from(plan.clip),
                u8::from(mode.threaded)
            ),
        );
        phase::mark_chunk_end();
        prompt_lanes::stats::pair(plan.n, started.elapsed());
        prompt_lanes::stats::same_session_pair();
        prompt_lanes::stats::lane_b_bytes(self.rt.lane_b_bytes_now());
        let target = match (ra, rb) {
            (Err(error), _) | (Ok(_), Err(error)) => {
                prompt_lanes::stats::pair_failure();
                Err(error)
            }
            (Ok(_), Ok(target)) => Ok(target),
        };
        if plan.last || target.is_err() {
            s.cache.drop_lane_local();
        }
        self.prefill_finish(s, &plan, target)
    }

    /// Admission of a pair: reserve what lane B still has to grow to match
    /// lane A's buffers. `false`: refused (counted; the chunks run alone).
    fn admit_lane_b(&mut self) -> bool {
        let need = prompt_lanes::admission_bytes(self.rt.lane_bytes(0), self.rt.lane_bytes(1));
        for (i, device) in self.rt.devices.into_iter().enumerate() {
            if need[i] > 0 {
                if let Err(error) = self.rt.moe_cache.reserve_transient(device, need[i]) {
                    eprintln!("prompt lanes: lane B reservation of {} MiB on device {device} refused ({error:#}); the pair runs as two single chunks", need[i] >> 20);
                    let _ = self.rt.lanes_restore_device();
                    prompt_lanes::stats::admission_refused();
                    return false;
                }
            }
        }
        let _ = self.rt.lanes_restore_device();
        true
    }

    /// Two chunks of two sessions through the model, layers 0–19 as lanes.
    /// Each result is that chunk's alone: a failing lane fails its session
    /// only (after both lanes' streams are drained), the other completes.
    pub(super) fn forward_prompt_pair(&mut self, chunks: [PairChunk<'_>; 2], mode: PairMode) -> [Result<Target>; 2] {
        let [a, b] = chunks;
        let checked = [history(&a.item).map(|_| ()), history(&b.item).map(|_| ())];
        if checked.iter().any(Result::is_err) {
            let [ca, cb] = checked;
            let err = |r: Result<()>| match r {
                Ok(()) => Err(anyhow::anyhow!("prompt pair aborted: the other chunk's history is invalid")),
                Err(e) => Err(e),
            };
            return [err(ca), err(cb)];
        }
        let weights = self.rt.weights.clone();
        let engram = self.engram.clone();
        let (ha, pa, na) = (a.item.ids, a.item.pos, a.item.rows);
        let (hb, pb, nb) = (b.item.ids, b.item.pos, b.item.rows);
        let (weights_b, engram_b) = (weights.clone(), engram.clone());
        let outcome = with_prefetched_engrams(
            move |layer| engram.gather(&weights, layer, ha, pa, na),
            |rx_a| {
                with_prefetched_engrams(
                    move |layer| engram_b.gather(&weights_b, layer, hb, pb, nb),
                    |rx_b| Ok(self.pair_layers(a, rx_a, b, rx_b, mode)),
                )
            },
        );
        match outcome {
            Ok(results) => results,
            Err(error) => {
                let text = format!("{error:#}");
                [Err(error), Err(anyhow::anyhow!(text))]
            }
        }
    }

    fn pair_layers(
        &mut self,
        a: PairChunk<'_>,
        rx_a: Receiver<Result<EngramRows>>,
        b: PairChunk<'_>,
        rx_b: Receiver<Result<EngramRows>>,
        mode: PairMode,
    ) -> [Result<Target>; 2] {
        crate::hop::clear_direct();
        let mut lanes = [LaneChunk::new(a, rx_a, "lane=a "), LaneChunk::new(b, rx_b, "lane=b ")];
        lanes[1].swap_local = mode.same;
        if mode.threaded {
            prompt_lanes::stats::threaded_pair();
            self.pair_layers_threaded(&mut lanes, mode);
        } else {
            self.pair_layers_one_thread(&mut lanes, mode);
        }
        self.rt.lane_leave();
        if let Err(error) = self.rt.lanes_join() {
            self.rt.lanes_drain();
            for l in lanes.iter_mut() {
                l.fail(anyhow::anyhow!("prompt pair join failed: {error:#}"));
            }
        }
        if mode.same {
            // One session: a failed chunk leaves the other's KV without its
            // predecessor; both fail (no partial commit).
            fail_both_if_one_failed(&mut lanes);
        }
        // Layer 20 onwards and the logits: one chunk at a time on the legacy
        // streams with lane A's resources, exactly as a single chunk.
        let mut out = Vec::with_capacity(2);
        for mut c in lanes {
            let result = self.lane_tail(&mut c);
            out.push(match (c.dead.take(), result) {
                (Some(error), _) => Err(error),
                (None, result) => result,
            });
        }
        let b = out.pop().unwrap();
        let a = out.pop().unwrap();
        [a, b]
    }

    /// After a same-session lane's attention half: the other lane's streams
    /// on both GPUs wait for everything this lane issued so far (its layer's
    /// window, compressed rows and index keys, and their peer mirrors).
    fn publish_attention(&mut self) -> Result<()> {
        for device in self.rt.devices {
            crate::runtime::lanes::publish(device)?;
        }
        self.rt.lanes_restore_device()
    }

    /// Stage 1's issue loop: one engine thread, lane B half a layer behind
    /// lane A (`prompt_lanes::issue_plan`). With `mode.same` it also keeps the
    /// same-session order: the plan already issues A.attn(L) before B.attn(L)
    /// and B.attn(L) before A.attn(L+1); the publish fences order the GPUs.
    fn pair_layers_one_thread(&mut self, lanes: &mut [LaneChunk<'_>; 2], mode: PairMode) {
        for (index, layer, half) in prompt_lanes::issue_plan(LANE_LAYERS) {
            if !lanes[index].live() {
                continue;
            }
            if let Err(error) = self.rt.lane_enter(index).and_then(|_| self.rt.lanes_restore_device()) {
                // Nothing of this half was issued; stop both lanes.
                self.rt.lane_leave();
                self.rt.lanes_drain();
                for l in lanes.iter_mut() {
                    l.fail(anyhow::anyhow!("prompt pair aborted: {error:#}"));
                }
                break;
            }
            let result = match half {
                prompt_lanes::Half::Attention => self
                    .lane_attention(&mut lanes[index], layer)
                    .and_then(|()| if mode.same { self.publish_attention() } else { Ok(()) }),
                prompt_lanes::Half::Moe => self.lane_moe(&mut lanes[index], layer),
            };
            if let Err(error) = result {
                // Both lanes' issued work is drained before this lane's
                // buffers drop; the other lane continues (a same-session
                // pair stops both).
                self.rt.lane_leave();
                self.rt.lanes_drain();
                lanes[index].fail(error.context(format!("prompt lane {} layer {layer}", lanes[index].label.trim())));
                if mode.same {
                    fail_both_if_one_failed(lanes);
                }
            }
        }
    }

    /// `WW_PROMPT_LANES_THREADED=1`: lane A on this (the engine) thread, lane
    /// B on a scoped thread, both under one issue baton (note §4). Each lane
    /// issues its halves in order; it hands the baton over in released host
    /// waits (router read-back, Engram rows), between halves when the other
    /// lane waits, and (same session) while the other lane's attention half
    /// it depends on is not issued yet. Returns with both lanes finished,
    /// no lane's streams entered on this thread, and either lane's resources
    /// installed (the caller's `lane_leave` restores lane A's).
    fn pair_layers_threaded(&mut self, lanes: &mut [LaneChunk<'_>; 2], mode: PairMode) {
        // Leave any lane this thread entered (none in the pair path) so the
        // engine thread can enter lane A's streams itself.
        self.rt.lane_leave();
        let baton = crate::runtime::lanes::Baton::seeded(self.rt.issue_context());
        let model = Shared(self as *mut Model);
        let [la, lb] = lanes;
        let (pa, pb) = (Shared(la as *mut LaneChunk<'_>), Shared(lb as *mut LaneChunk<'_>));
        let baton_ref = &baton;
        std::thread::scope(|scope| {
            let lane_b = std::thread::Builder::new()
                .name("prompt-lane-b".into())
                .spawn_scoped(scope, move || {
                    // SAFETY: the baton serialises every use of the model;
                    // lane B's chunk is used by this thread only.
                    let (model, chunk) = (model, pb);
                    unsafe { (*model.0).lane_thread(1, &mut *chunk.0, baton_ref, mode) }
                });
            match lane_b {
                Ok(handle) => {
                    // SAFETY: as above, for lane A on the engine thread.
                    unsafe { (*model.0).lane_thread(0, &mut *pa.0, baton_ref, mode) };
                    if handle.join().is_err() {
                        // A panicking lane B thread: its chunk is failed below
                        // (its baton use ended with the panic's unwind).
                        baton_ref.finish(1);
                        unsafe { (*pb.0).fail(anyhow::anyhow!("prompt lane B thread panicked")) };
                    }
                }
                Err(error) => {
                    // No second thread: run lane B on this thread after A
                    // (still exact: the issue order only changes overlap).
                    eprintln!("prompt lanes: lane B thread not started ({error}); issuing both lanes on the engine thread");
                    baton_ref.finish(1);
                    unsafe { (*model.0).lane_thread(0, &mut *pa.0, baton_ref, mode) };
                    unsafe { (*pb.0).fail(anyhow::anyhow!("prompt lane B thread not started: {error}")) };
                }
            }
        });
    }

    /// One lane of a threaded pair: enter its streams on this thread, take
    /// the baton, issue layers 0–19 (attention, MoE), give the baton up.
    fn lane_thread(&mut self, lane: usize, c: &mut LaneChunk<'_>, baton: &crate::runtime::lanes::Baton, mode: PairMode) {
        let _baton_thread = crate::runtime::lanes::BatonThread::enter(baton, lane);
        let entered = crate::runtime::lanes::ThreadLane::enter(lane as i32);
        let _streams = match entered {
            Ok(guard) => guard,
            Err(error) => {
                c.fail(anyhow::anyhow!("prompt pair aborted: {error:#}"));
                baton.finish(lane);
                return;
            }
        };
        if let Err(error) = self.rt.baton_take(baton, lane) {
            c.fail(anyhow::anyhow!("prompt pair aborted: {error:#}"));
            baton.finish(lane);
            return;
        }
        'layers: for layer in 0..LANE_LAYERS {
            for half in [prompt_lanes::Half::Attention, prompt_lanes::Half::Moe] {
                if !c.live() {
                    break 'layers;
                }
                let result = match half {
                    prompt_lanes::Half::Attention => (|| {
                        if mode.same {
                            self.rt.baton_wait_attention(baton, lane, layer)?;
                        }
                        self.lane_attention(c, layer)?;
                        if mode.same {
                            self.publish_attention()?;
                            baton.note_attention(lane);
                        }
                        Ok(())
                    })(),
                    prompt_lanes::Half::Moe => self.lane_moe(c, layer),
                };
                if let Err(error) = result {
                    // Both lanes' queued work drains before this chunk's
                    // buffers drop; the other lane goes on (same session:
                    // the caller fails it after the join).
                    self.rt.lanes_drain();
                    c.fail(error.context(format!("prompt lane {} layer {layer}", c.label.trim())));
                    break 'layers;
                }
                if let Err(error) = self.rt.baton_yield(baton, lane) {
                    self.rt.lanes_drain();
                    c.fail(anyhow::anyhow!("prompt lane {} layer {layer}: {error:#}", c.label.trim()));
                    break 'layers;
                }
            }
        }
        self.rt.baton_finish(baton, lane);
    }

    /// Lane setup at its first half: the chunk's expert-cache policy inputs on
    /// this lane's fields, then the embedding (`forward_layers` before its loop).
    fn lane_start(&mut self, c: &mut LaneChunk<'_>) -> Result<()> {
        c.started = true;
        self.rt.moe_cache.set_prompt_remaining(c.remaining);
        self.rt.moe_cache.set_prompt_full_path(c.new_tokens);
        self.rt.layer(0)?;
        let t = phase::start();
        let ids = history(&c.item)?;
        // Chunks with image rows never pair (`chunk_pairable`): the encoder's
        // staging is per device, not per lane.
        anyhow::ensure!(c.item.images.is_none(), "image rows reached a prompt lane");
        c.h = Some(residual::embed(&mut self.rt, ids)?);
        c.mix = Some(residual::initial_mix(&mut self.rt, c.rows)?);
        phase::add(phase::EMBED, t);
        Ok(())
    }

    /// `forward_layers`' loop body from the top through the FFN input
    /// (`note_staging_x`), for one bounded-replay prompt chunk.
    fn lane_attention(&mut self, c: &mut LaneChunk<'_>, layer: usize) -> Result<()> {
        if !c.started {
            self.lane_start(c)?;
        }
        let stem = format!("layers.{layer}");
        if layer == 20 {
            let t = phase::start();
            residual::hc_join()?;
            self.rt.layer(layer)?;
            let h = c.h.take().context("lane residual stream")?;
            c.h = Some(self.rt.move_activation_bf16(h)?);
            let mix = c.mix.take().context("lane mix")?;
            c.mix = Some(self.rt.move_activation(mix)?);
            self.rt.debug_sync("layer-20 activation move")?;
            phase::add(phase::MOVE20, t);
        }
        if matches!(layer, 1 | 14) {
            let t = phase::start();
            // A threaded lane releases the issue baton while its own Engram
            // worker finishes (`wait_unlocked`; inline everywhere else).
            let engram = &c.engram;
            let rows = crate::runtime::lanes::wait_unlocked(&mut self.rt, || engram.recv());
            c.gathered = Some(rows.context("prefill Engram worker ended early")??);
            phase::add(phase::ENGRAM_WAIT, t);
        }
        let rows = c.rows;
        let h = c.h.as_mut().context("lane residual stream")?;
        let mix = c.mix.as_mut().context("lane mix")?;
        if let Some(engram) = c.gathered.take() {
            let t = phase::start();
            residual::hc_join()?;
            engram.apply(&mut self.rt, h)?;
            self.rt.debug_sync_with(|| format!("engram layer {layer}"))?;
            self.rt.trace_act_with(|| format!("{}engram layer {layer}", c.label), h)?;
            phase::add(phase::ENGRAM_APPLY, t);
        }
        // DSpark observe rows (same-session lane B before a drafter-observed
        // point): as `forward_layers` captures them, at the top of layers 37–39.
        if c.item.capture_features && layer >= 37 {
            if layer == 37 {
                c.features = Some(self.rt.buffer(rows * 3 * DIM)?);
            }
            let features = c.features.as_mut().context("lane feature buffer")?;
            residual::capture(&self.rt, h, features, layer - 37, rows)?;
        }
        let t = phase::start();
        let mut x = match c.prepared.take() {
            Some(x) => x,
            None => residual::prepare(&mut self.rt, &stem, "attn", h, mix, rows)?,
        };
        phase::add(phase::HC_ATTN, t);
        let mut rows = rows;
        if layer + 1 == attention::FIRST_LOCAL_DECODER {
            let retain = if c.skip_decoder { 0 } else { 128 };
            attention::write_last_source(&mut self.rt, c.item.cache, c.item.pos, c.item.rows, &x, retain)?;
            if retain == 0 {
                c.done = true;
                return Ok(());
            }
            let skip = rows - retain;
            let mix_cols = mix.len() / rows;
            let h_row = residual::h_row(h, rows);
            *h = self.rt.slice(h, skip * h_row, retain * h_row)?;
            *mix = self.rt.slice(mix, skip * mix_cols, retain * mix_cols)?;
            x = self.rt.slice(&x, skip * DIM, retain * DIM)?;
            c.item.pos += skip;
            c.item.rows = retain;
            rows = retain;
            c.rows = retain;
        }
        moe::lookahead_route(&mut self.rt, layer, &x, rows)?;
        moe::prefetch_start(&mut self.rt, layer, &x, rows)?;
        let t = phase::start();
        let y = {
            let _r = phase::range(c"attention");
            let (cache, pos, item_rows) = (&mut *c.item.cache, c.item.pos, c.item.rows);
            let local = c.swap_local && layer < LANE_LAYERS;
            if local {
                cache.swap_lane_local();
            }
            let y = self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Attention, |rt| {
                attention::forward_dev(rt, cache, layer, pos, &x, item_rows)
            });
            if local {
                cache.swap_lane_local();
            }
            y?
        };
        moe::prefetch_issue(&mut self.rt, layer)?;
        phase::add(phase::ATTENTION, t);
        self.rt
            .debug_sync_with(|| format!("attention layer {layer} rows {rows}"))?;
        self.rt.trace_act_with(|| format!("{}attention layer {layer}", c.label), &y)?;
        let t = phase::start();
        let mut fused_ffn = None;
        let mut ffn_remote = false;
        if residual::fuse_residual() {
            let remote = moe::staging_x_target(&mut self.rt, rows)?;
            fused_ffn = Some(residual::expand_prepare_to(
                &mut self.rt,
                &stem,
                "ffn",
                h,
                &y,
                mix,
                rows,
                remote,
            )?);
            ffn_remote = !remote.is_null();
            drop((x, y));
        } else {
            residual::expand(&self.rt, h, &y, mix, rows)?;
            drop((x, y));
        }
        phase::add(phase::EXPAND, t);
        // The Engram rows come from the prefetch worker (no inline gather).
        let t = phase::start();
        phase::add(phase::ENGRAM, t);
        let t = phase::start();
        let x = match fused_ffn.take() {
            Some(x) => x,
            None => {
                let remote = moe::staging_x_target(&mut self.rt, rows)?;
                ffn_remote = !remote.is_null();
                residual::prepare_to(&mut self.rt, &stem, "ffn", h, mix, rows, remote)?
            }
        };
        moe::note_staging_x(&self.rt, layer, &x, rows, ffn_remote);
        phase::add(phase::RESIDUAL, t);
        c.ffn = Some(x);
        Ok(())
    }

    /// `forward_layers`' loop body from the MoE through the residual expand.
    fn lane_moe(&mut self, c: &mut LaneChunk<'_>, layer: usize) -> Result<()> {
        let x = c.ffn.take().context("lane FFN input")?;
        let rows = c.rows;
        let fuse = residual::fuse_residual();
        let next = layer + 1;
        // Bounded replay never breaks at the next layer; the Engram rows come
        // from the prefetch worker, so layers 1 and 14 never fuse.
        let fuse_next = fuse && next < 40 && next != 20 && !matches!(next, 1 | 14);
        let defer = fuse_next && moe::defer_finish() && residual::h_bf16(&self.rt);
        anyhow::ensure!(!defer, "WW_DEFER_FINISH is refused with WW_PROMPT_LANES=2");
        let t = phase::start();
        self.rt.moe_y_b16 = fuse_next
            && residual::h_bf16(&self.rt)
            && crate::runtime::y_bf16();
        let result = {
            let _r = phase::range(c"moe");
            self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Moe, |rt| {
                moe::forward_dev(rt, layer, &x, rows)
            })
        };
        self.rt.moe_y_b16 = false;
        let y = result?;
        phase::add(phase::MOE, t);
        if crate::runtime::act_trace_on() || crate::runtime::debug_sync_on() {
            moe::flush_deferred_finish(&self.rt)?;
        }
        self.rt
            .debug_sync_with(|| format!("moe layer {layer} rows {rows}"))?;
        self.rt.trace_act_with(|| format!("{}moe layer {layer}", c.label), &y)?;
        let t = phase::start();
        let h = c.h.as_mut().context("lane residual stream")?;
        let mix = c.mix.as_mut().context("lane mix")?;
        if fuse_next {
            c.prepared = Some(residual::expand_prepare(
                &mut self.rt,
                &format!("layers.{next}"),
                "attn",
                h,
                &y,
                mix,
                rows,
            )?);
        } else {
            residual::expand(&self.rt, h, &y, mix, rows)?;
        }
        phase::add(phase::EXPAND, t);
        self.rt.trace_act_with(|| format!("{}residual layer {layer}", c.label), h)?;
        drop((x, y));
        if next == 40 {
            c.done = true;
        }
        Ok(())
    }

    /// Layers 20–39 (until the chunk leaves the loop) and the logits, alone.
    fn lane_tail(&mut self, c: &mut LaneChunk<'_>) -> Result<Target> {
        if c.dead.is_some() {
            return Err(c.dead.take().unwrap());
        }
        // The tail runs with lane A's expert-cache fields installed: give
        // them this chunk's policy inputs (lane B's tail would otherwise
        // evict by lane A's prompt_remaining; placement only).
        if !c.done {
            self.rt.moe_cache.set_prompt_remaining(c.remaining);
            self.rt.moe_cache.set_prompt_full_path(c.new_tokens);
        }
        for layer in LANE_LAYERS..40 {
            if c.done {
                break;
            }
            self.lane_attention(c, layer)?;
            if c.done {
                break;
            }
            self.lane_moe(c, layer)?;
        }
        let tail_timer = phase::start();
        let mut logits = None;
        let logit_rows = c.item.logit_rows;
        if logit_rows > 0 {
            let rows = c.rows;
            let h = c.h.as_ref().context("lane residual stream")?;
            let mix = c.mix.as_mut().context("lane mix")?;
            let inputs = residual::readout(&mut self.rt, h, mix, "norm.weight", rows - logit_rows, logit_rows)?;
            logits = Some(self.rt.head_logits(&inputs, logit_rows)?);
        }
        phase::add(phase::TAIL, tail_timer);
        anyhow::ensure!(!c.item.capture_features || c.features.is_some(), "lane chunk lost its feature rows");
        Ok(Target {
            logits,
            features: c.features.take(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::ensure;

    /// `cuda_same_session_lanes_matches_serial` (GPU agent; weights pack):
    /// stage 2 (docs/notes/prompt-lanes-threaded-2026-12-17.md). One prompt
    /// with two double steps (`WW_LANES_TEST_CHUNK` x `WW_LANES_TEST_CHUNKS`
    /// + 77 tokens, default 12288 x 6), then two such prompts at once. Arms on
    /// one model, switched through the runtime-flag cells as `/admin/flags`
    /// would: serial (both stage-2 flags 0), same-session pairs on one
    /// thread, same-session pairs threaded, cross-session pairs threaded (two
    /// prompts), serial again. Every arm's KV snapshots at every checkpoint and
    /// tokens must equal the serial arm's bit for bit; the paired arms must
    /// have run pairs; no lane-tag violation. Run with the production flags
    /// and `WW_PROMPT_LANES=2`, no disk prefix:
    ///   set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
    ///   WW_PROMPT_LANES=2 env -u SHELLOPTS bash tools/test_gpu.sh cuda_same_session_lanes_matches_serial -- --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK, WW_PROMPT_LANES=2 and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_same_session_lanes_matches_serial() -> Result<()> {
        use crate::prefix::PrefixCache;
        use crate::runtime_flags::{PROMPT_LANES_SAME_SESSION as SAME, PROMPT_LANES_THREADED as THREADED};
        use std::path::PathBuf;
        use tokenizers::Tokenizer;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(crate::env::var("WW_PROMPT_LANES").as_deref() == Ok("2"), "set WW_PROMPT_LANES=2");
        ensure!(
            crate::env::var("WW_PREFIX_DIR").map_or(true, |v| v.is_empty()),
            "unset WW_PREFIX_DIR: a disk prefix would let the later arms restore"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let env_n = |k: &str, d: usize| crate::env::int_or(k, d as u64) as usize;
        let chunk = env_n("WW_LANES_TEST_CHUNK", 12288);
        let chunks = env_n("WW_LANES_TEST_CHUNKS", 6);
        let decode = env_n("WW_LANES_TEST_DECODE", 4);
        let mut model = Model::open(&pack, &tok, [0, 1], 131072, chunk)?;
        ensure!(model.rt.prompt_lanes_open(), "lane B was not created at boot");
        let prompt = |seed: u64| -> Result<Vec<u32>> {
            let text: String = (0..14000)
                .map(|i| format!("fn g{seed}_{i}(x: u64) -> u64 {{ (x ^ {}) .rotate_left({}) }}\n", (i * 2654435761u64 + seed) % 65521, (i + seed) % 61))
                .collect();
            let ids = tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
            let len = chunks * chunk + 77;
            ensure!(ids.get_ids().len() >= len, "test prompt too short");
            Ok(ids.get_ids()[..len].to_vec())
        };
        let prompts = [prompt(1)?, prompt(2)?];
        type Out = Vec<(Vec<(usize, Vec<u8>)>, Vec<u32>)>;
        let mut arm = |label: &str, n: usize, same: bool, threaded: bool| -> Result<Out> {
            let code = |on: bool| Some(u64::from(on));
            SAME.set(code(same));
            THREADED.set(code(threaded));
            // Serial arms run one lane (no cross-session pair either).
            model.force_lanes = Some(if same || threaded { 2 } else { 1 });
            let fresh = PrefixCache::new(&pack, chunk, 131072)?;
            drop(std::mem::replace(&mut model.prefix, fresh));
            let mut sessions = prompts[..n]
                .iter()
                .map(|ids| model.start_request(ids.clone(), 2 + decode, 0.))
                .collect::<Result<Vec<_>>>()?;
            ensure!(sessions.iter().all(|s| s.pos == 0), "{label}: restored from a prefix cache");
            let mut snaps = vec![Vec::new(); n];
            let mut tokens = vec![Vec::new(); n];
            while sessions.iter().any(|s| !s.finished) {
                let live: Vec<usize> = (0..n).filter(|&i| !sessions[i].finished).collect();
                let steps = model.step_batch(&mut sessions.iter_mut().filter(|s| !s.finished).collect::<Vec<_>>());
                for (j, step) in steps.into_iter().enumerate() {
                    let i = live[j];
                    tokens[i].extend(step.map_err(|e| e.context(format!("{label}")))?.tokens);
                    let pos = sessions[i].pos;
                    if sessions[i].points.contains(&pos) && !snaps[i].iter().any(|(p, _)| *p == pos) {
                        snaps[i].push((pos, sessions[i].cache.encode_snapshot(pos)?));
                    }
                }
            }
            SAME.set(None);
            THREADED.set(None);
            model.force_lanes = None;
            Ok(snaps.into_iter().zip(tokens).collect())
        };
        let stats = || prompt_lanes::stats::stats().unwrap_or_else(|| panic!("prompt_lanes stats missing"));
        // A discarded first arm: the first prompts after boot take other prompt
        // kernel families (cold expert cache; the r80 harness note), so the
        // compared arms all start warm.
        arm("warm-up (discarded)", 2, false, false)?;
        let s0 = stats();
        let serial1 = arm("serial", 1, false, false)?;
        let s1 = stats();
        let same1 = arm("same-session", 1, true, false)?;
        let s2 = stats();
        let same_t = arm("same-session threaded", 1, true, true)?;
        let s3 = stats();
        let serial2 = arm("serial two prompts", 2, false, false)?;
        let s4 = stats();
        let cross_t = arm("cross-session threaded", 2, false, true)?;
        let s5 = stats();
        let both_t = arm("same-session threaded, two prompts", 2, true, true)?;
        let s6 = stats();
        let serial1b = arm("serial again", 1, false, false)?;
        ensure!(serial1 == serial1b, "the two serial arms differ: the harness is not deterministic");
        ensure!(serial1[0].0.len() >= 2, "too few checkpoints compared");
        for (label, out, base) in [
            ("same-session", &same1, &serial1),
            ("same-session threaded", &same_t, &serial1),
            ("cross-session threaded", &cross_t, &serial2),
            ("same-session threaded, two prompts", &both_t, &serial2),
        ] {
            for (i, ((sp, tp), (sb, tb))) in out.iter().zip(base).enumerate() {
                ensure!(sp.len() == sb.len(), "{label}: session {i}: checkpoint count differs");
                for ((pa, a), (pb, b)) in sp.iter().zip(sb) {
                    ensure!(pa == pb && a == b, "{label}: session {i}: KV snapshot differs at {pa}");
                }
                ensure!(tp == tb, "{label}: session {i}: tokens differ: {tp:?} vs {tb:?}");
            }
        }
        ensure!(s1.same_session_pairs == s0.same_session_pairs && s1.threaded_pairs == s0.threaded_pairs, "the serial arm paired");
        ensure!(s2.same_session_pairs > s1.same_session_pairs && s2.threaded_pairs == s1.threaded_pairs, "same-session arm: no pair, or threaded");
        ensure!(s3.same_session_pairs > s2.same_session_pairs && s3.threaded_pairs > s2.threaded_pairs, "threaded arm: no threaded pair");
        ensure!(s4.prompt_lanes_steps_two == s3.prompt_lanes_steps_two, "the two-prompt serial arm paired");
        ensure!(s5.threaded_pairs > s4.threaded_pairs && s5.same_session_pairs == s4.same_session_pairs, "cross-session threaded arm: no threaded pair");
        ensure!(s6.same_session_pairs > s5.same_session_pairs, "two prompts, same-session: no pair");
        ensure!(s6.lane_tag_violations == s0.lane_tag_violations, "lane-tag violations: {}", s6.lane_tag_violations - s0.lane_tag_violations);
        ensure!(s6.pair_failures == s0.pair_failures, "a pair failed");
        eprintln!(
            "same-session lanes identity: {} same-session pairs ({} serial fallbacks), {} threaded pairs, {} baton takes; outputs identical",
            s6.same_session_pairs - s0.same_session_pairs,
            s6.same_session_serial - s0.same_session_serial,
            s6.threaded_pairs - s0.threaded_pairs,
            s6.baton_takes - s0.baton_takes
        );
        Ok(())
    }

    /// `cuda_prompt_lanes_matches_serial` (GPU agent; weights pack): two
    /// different prompts, four 12288-row chunks each (three keep a decoder
    /// tail, one skips it) plus a 77-row tail. Arm S: lanes forced off,
    /// each chunk alone (round robin, one lane). Arm P: the same chunks as
    /// pairs. Every chunk's KV / checkpoint snapshot and the last chunk's
    /// greedy first token (from the logits) must be bit identical between the
    /// arms, the pair arm must have run pairs, and no lane-tag violation may
    /// be counted. Run with the production flags, `WW_PROMPT_LANES=2`, no
    /// disk prefix (a later arm must not restore):
    ///   set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
    ///   WW_PROMPT_LANES=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 WW_TEST_PACK=<pack> \
    ///     cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///     cuda_prompt_lanes_matches_serial -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK, WW_PROMPT_LANES=2 and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_prompt_lanes_matches_serial() -> Result<()> {
        use crate::prefix::PrefixCache;
        use std::path::PathBuf;
        use tokenizers::Tokenizer;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(crate::env::var("WW_PROMPT_LANES").as_deref() == Ok("2"), "set WW_PROMPT_LANES=2");
        ensure!(
            crate::env::var("WW_PREFIX_DIR").map_or(true, |v| v.is_empty()),
            "unset WW_PREFIX_DIR: a disk prefix would let the later arm restore"
        );
        let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        // `WW_LANES_TEST_CHUNK` / `WW_LANES_TEST_CHUNKS` (r80, sanitizer
        // runs): a smaller pair (default 4 x 12288 + 77).
        let env_n = |k: &str, d: usize| crate::env::int_or(k, d as u64) as usize;
        let chunk = env_n("WW_LANES_TEST_CHUNK", 12288);
        let chunks = env_n("WW_LANES_TEST_CHUNKS", 4);
        let mut model = Model::open(&pack, &tok, [0, 1], 65536, chunk)?;
        ensure!(model.rt.prompt_lanes_open(), "lane B was not created at boot");
        let prompt = |seed: u64| -> Result<Vec<u32>> {
            let text: String = (0..9000)
                .map(|i| format!("fn f{seed}_{i}(x: u64) -> u64 {{ (x ^ {}) .rotate_left({}) }}\n", (i * 2654435761u64 + seed) % 65521, (i + seed) % 61))
                .collect();
            let ids = tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?;
            // Chunks 0-12288 and 12288-24576 keep their 128-row decoder tails
            // (a checkpoint follows), 24576-36864 skips the decoder (bounded
            // replay, nothing retained), 36864-49152 keeps its tail; the
            // 77-row last chunk runs alone (not pairable) in both arms.
            let len = chunks * chunk + 77;
            ensure!(ids.get_ids().len() >= len, "test prompt too short");
            Ok(ids.get_ids()[..len].to_vec())
        };
        let prompts = [prompt(1)?, prompt(2)?];
        // `WW_LANES_TEST_DECODE=N` (r80, slot-table race check): also decode N
        // tokens per session after the prompt, so `WW_SLOT_TABLE_VERIFY=1`
        // (checked in decode steps) sees the table the pairs left behind.
        let decode = crate::env::int_or("WW_LANES_TEST_DECODE", 0) as usize;
        // One arm: both prompts admitted together, stepped to completion;
        // the KV snapshot of each session after each chunk, the first token.
        let mut arm = |pairs: bool| -> Result<Vec<(Vec<(usize, Vec<u8>)>, Vec<u32>)>> {
            let fresh = PrefixCache::new(&pack, chunk, 65536)?;
            drop(std::mem::replace(&mut model.prefix, fresh));
            model.force_lanes = Some(if pairs { 2 } else { 1 });
            let mut sessions = prompts
                .iter()
                .map(|ids| model.start_request(ids.clone(), 2 + decode, 0.))
                .collect::<Result<Vec<_>>>()?;
            ensure!(sessions.iter().all(|s| s.pos == 0), "an arm restored from a prefix cache");
            let mut snaps = vec![Vec::new(); 2];
            let mut tokens = vec![Vec::new(); 2];
            while sessions.iter().any(|s| s.is_prefill() || (decode > 0 && !s.finished)) {
                let live: Vec<usize> = (0..sessions.len()).filter(|&i| !sessions[i].finished).collect();
                let steps = model.step_batch(
                    &mut sessions.iter_mut().filter(|s| !s.finished).collect::<Vec<_>>(),
                );
                for (j, step) in steps.into_iter().enumerate() {
                    let i = live[j];
                    tokens[i].extend(step?.tokens);
                    let pos = sessions[i].pos;
                    if sessions[i].points.contains(&pos) && !snaps[i].iter().any(|(p, _)| *p == pos) {
                        snaps[i].push((pos, sessions[i].cache.encode_snapshot(pos)?));
                    }
                }
            }
            model.force_lanes = None;
            Ok(snaps.into_iter().zip(tokens).collect())
        };
        // `WW_LANES_TEST_WARM=1` (r80): one discarded serial arm first, so a
        // small expert cache starts every compared arm warm (a cold cache
        // takes other prompt kernel families: not comparable).
        if crate::env::var("WW_LANES_TEST_WARM").as_deref() == Ok("1") {
            arm(false)?;
        }
        let before = prompt_lanes::stats::stats().map(|s| (s.prompt_lanes_steps_two, s.lane_tag_violations));
        let serial = arm(false)?;
        let mid = prompt_lanes::stats::stats().map(|s| (s.prompt_lanes_steps_two, s.lane_tag_violations));
        let paired = arm(true)?;
        let after = prompt_lanes::stats::stats().map(|s| (s.prompt_lanes_steps_two, s.lane_tag_violations));
        let serial2 = arm(false)?;
        ensure!(serial == serial2, "the two serial arms differ: the harness is not deterministic");
        for (i, ((ss, ts), (ps, tp))) in serial.iter().zip(&paired).enumerate() {
            ensure!(!ss.is_empty() && ss.len() == ps.len(), "session {i}: checkpoint count differs");
            for ((pa, sa), (pb, sb)) in ss.iter().zip(ps) {
                ensure!(pa == pb && sa == sb, "session {i}: KV snapshot differs at {pa}");
            }
            ensure!(ts == tp, "session {i}: first token differs: {ts:?} vs {tp:?}");
        }
        let (b, m, a) = (before.unwrap_or_default(), mid.unwrap_or_default(), after.unwrap_or_default());
        ensure!(m.0 == b.0, "the serial arm ran pairs");
        ensure!(a.0 > m.0, "the pair arm ran no pairs");
        ensure!(a.1 == b.1, "lane-tag violations counted: {}", a.1 - b.1);
        eprintln!("prompt lanes identity: {} pairs, outputs identical", a.0 - m.0);
        Ok(())
    }
}
