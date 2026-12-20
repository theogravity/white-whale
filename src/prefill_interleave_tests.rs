//! CPU tests of `WW_PREFILL_INTERLEAVE`: the parsers, the pause points and a
//! fake engine that mirrors `Model::step_batch`'s use of `start` / `next_stop`
//! (prompt chunks first, in slot order, then one decode round for every
//! session that decodes; `prefill_prepare`'s checkpoint and row rules via the
//! real `checkpoints` / `prefill_rows`).
use super::*;
use crate::model::{checkpoints, prefill_rows};

const CHUNK: usize = 12288;
/// Bounded replay: a chunk of more than 128 rows runs layers 0..=20 on all
/// rows (`attention::FIRST_LOCAL_DECODER`).
const WORK: usize = 21;
/// Fake costs: one full-row layer of a full chunk, one decode round.
const LAYER_MS: f64 = 45.0;
const DECODE_MS: f64 = 25.0;

fn config(on: bool, rows: usize, cap_ms: u64) -> Config {
    Config { on, rows, max_delay: Duration::from_millis(cap_ms) }
}

/// The committed token at `pos` of session `id`: a function of the text only
/// (greedy decode is batch-invariant), so any scheduling that loses,
/// duplicates or reorders a round shows up as a different sequence.
fn token(id: u32, pos: usize) -> u32 {
    (id.wrapping_mul(2_654_435_761) ^ (pos as u32).wrapping_mul(40_503)) % 129_280
}

#[derive(Default)]
struct Run {
    pos: usize,
    n: usize,
    points: Vec<usize>,
    next: usize,
    at: usize,
    paused_at: f64,
    /// Time this chunk spent paused (the cap is per chunk).
    delay: Duration,
    layers: Vec<usize>,
}

struct Fake {
    id: u32,
    prompt: usize,
    pos: usize,
    points: Vec<usize>,
    next_point: usize,
    decode_left: usize,
    tokens: Vec<u32>,
    run: Option<Run>,
    stats: PromptStats,
    /// (pos, rows) of every completed chunk, in order.
    chunks: Vec<(usize, usize)>,
    /// The layers each completed chunk ran, in order.
    traces: Vec<Vec<usize>>,
    /// Decode rounds this session ran while another session's prompt was in progress.
    rounds_beside_prefill: usize,
    first_token_ms: Option<f64>,
}

impl Fake {
    fn prompt(id: u32, prompt: usize, decode: usize) -> Self {
        Self {
            id,
            prompt,
            pos: 0,
            points: checkpoints(prompt, CHUNK),
            next_point: 0,
            decode_left: decode,
            tokens: Vec::new(),
            run: None,
            stats: PromptStats::default(),
            chunks: Vec::new(),
            traces: Vec::new(),
            rounds_beside_prefill: 0,
            first_token_ms: None,
        }
    }
    /// A session whose prompt is already done (it decodes from step 0).
    fn decoder(id: u32, context: usize, decode: usize) -> Self {
        let mut s = Self::prompt(id, context, decode);
        s.pos = context;
        s.tokens.push(token(id, context));
        s
    }
    fn prefilling(&self) -> bool {
        self.pos < self.prompt
    }
    fn decoding(&self) -> bool {
        !self.prefilling() && self.decode_left > 0
    }
}

#[derive(Default)]
struct Engine {
    clock: f64,
    steps: usize,
    counts: Counts,
}

impl Engine {
    /// One scheduler step; `config` as read at its start.
    fn step(&mut self, sessions: &mut [Fake], config: Config) {
        self.steps += 1;
        let decoders = sessions.iter().filter(|s| s.decoding()).count();
        let ctx = StepContext { config, decoders, chunk: CHUNK, path_ok: true };
        // Rows of the chunks paused now (`Model::step_batch` keeps the same tally).
        let mut paused: usize = sessions.iter().filter_map(|s| s.run.as_ref().map(|r| r.n)).sum();
        let decoding: Vec<bool> = sessions.iter().map(Fake::decoding).collect();
        for s in sessions.iter_mut().filter(|s| s.prefilling()) {
            let held = s.run.as_ref().map_or(0, |r| r.n);
            let (mut run, stop) = match s.run.take() {
                Some(run) => {
                    let waited = Duration::from_secs_f64((self.clock - run.paused_at) / 1e3);
                    s.stats.delay += waited;
                    let mut run = run;
                    run.delay += waited;
                    self.counts.delay_ms += waited.as_secs_f64() * 1e3;
                    let (stop, why) = next_stop(&ctx, &run.points, run.next, run.delay);
                    self.whole(&mut s.stats, why, true);
                    (run, stop)
                }
                None => {
                    // `prefill_prepare`: store at a checkpoint, then the rows.
                    if s.points.get(s.next_point) == Some(&s.pos) {
                        s.next_point += 1;
                    }
                    let n = prefill_rows(s.pos, s.prompt, CHUNK, s.points.get(s.next_point).copied());
                    let work = if n > 128 { WORK } else { LAYERS };
                    let started = start(&ctx, n, work, true, paused);
                    if eligible(&started) {
                        self.counts.eligible_chunks += 1;
                    }
                    match started {
                        Ok(points) => {
                            let stop = points[0];
                            self.counts.chunks += 1;
                            (Run { pos: s.pos, n, points, ..Run::default() }, stop)
                        }
                        Err(why) => {
                            self.whole(&mut s.stats, Some(why), false);
                            (Run { pos: s.pos, n, ..Run::default() }, LAYERS)
                        }
                    }
                }
            };
            let sliced = !run.points.is_empty();
            for layer in run.at..stop {
                run.layers.push(layer);
                let full = layer < WORK;
                self.clock += if full { LAYER_MS * run.n as f64 / CHUNK as f64 } else { 0.6 };
            }
            if sliced {
                self.counts.subchunks += 1;
                s.stats.slices += 1;
                if decoders > 0 {
                    self.counts.rounds += 1;
                }
            }
            if stop < LAYERS {
                run.at = stop;
                run.next += 1;
                run.paused_at = self.clock;
                s.stats.yields += 1;
                self.counts.yielded_decode_steps += 1;
                paused = paused - held + run.n;
                s.run = Some(run);
                continue;
            }
            paused -= held;
            assert_eq!(run.pos, s.pos);
            s.chunks.push((run.pos, run.n));
            s.traces.push(run.layers);
            s.pos += run.n;
            if !s.prefilling() {
                s.tokens.push(token(s.id, s.pos));
                s.first_token_ms = Some(self.clock);
            }
        }
        if decoders > 0 {
            self.clock += DECODE_MS;
        }
        let prefill_in_progress = sessions.iter().any(Fake::prefilling);
        for (s, &decodes) in sessions.iter_mut().zip(&decoding) {
            if decodes {
                s.pos += 1;
                s.decode_left -= 1;
                s.tokens.push(token(s.id, s.pos));
                if prefill_in_progress {
                    s.rounds_beside_prefill += 1;
                }
            }
        }
    }

    fn whole(&mut self, stats: &mut PromptStats, why: Option<Whole>, early: bool) {
        if let Some(why) = why.filter(|w| w.is_fallback()) {
            stats.fallbacks += 1;
            tally_fallback(&mut self.counts, why, early);
        }
    }

    fn run(&mut self, sessions: &mut [Fake], config: Config) {
        while sessions.iter().any(|s| s.prefilling() || s.decoding()) {
            self.step(sessions, config);
            assert!(self.steps < 100_000, "fake engine does not terminate");
        }
    }
}

/// Every step end of a cold prefill (`prefill_prepare` from position 0).
fn cold_chunks(prompt: usize) -> Vec<(usize, usize)> {
    let points = checkpoints(prompt, CHUNK);
    let (mut pos, mut next, mut out) = (0, 0, Vec::new());
    while pos < prompt {
        if points.get(next) == Some(&pos) {
            next += 1;
        }
        let n = prefill_rows(pos, prompt, CHUNK, points.get(next).copied());
        out.push((pos, n));
        pos += n;
    }
    out
}

fn mixed(on: bool, rows: usize, cap_ms: u64, prompt: usize, decoders: usize) -> (Vec<Fake>, Engine) {
    let mut sessions = vec![Fake::prompt(0, prompt, 64)];
    for d in 0..decoders {
        // Long enough to decode through the whole prompt.
        sessions.push(Fake::decoder(1 + d as u32, 50_000 + d * 7, 4_000));
    }
    let mut engine = Engine::default();
    engine.run(&mut sessions, config(on, rows, cap_ms));
    (sessions, engine)
}

#[test]
fn parsers_accept_the_documented_values_only() {
    assert_eq!(parse_on(None), Ok(false));
    assert_eq!(parse_on(Some("0")), Ok(false));
    assert_eq!(parse_on(Some("1")), Ok(true));
    for bad in ["", "2", "on", "true", " 1"] {
        assert!(parse_on(Some(bad)).is_err(), "{bad:?}");
    }
    assert_eq!(parse_rows(None, Some(CHUNK)), Ok(DEFAULT_ROWS));
    for (v, rows) in [("4096", 4096), ("6144", 6144), ("1024", 1024), ("64", 64), ("12288", 12288)] {
        assert_eq!(parse_rows(Some(v), Some(CHUNK)), Ok(rows), "{v}");
    }
    // Must divide the chunk (full chunks get exactly chunk / ROWS slices).
    assert!(parse_rows(Some("8192"), Some(CHUNK)).is_err());
    assert!(parse_rows(Some("16384"), Some(CHUNK)).is_err());
    assert_eq!(parse_rows(Some("8192"), Some(16384)), Ok(8192));
    // Before the boot recorded the chunk, only the shape is checked.
    assert_eq!(parse_rows(Some("8192"), None), Ok(8192));
    for bad in ["0", "100", "4097", "16448", "-64", "+64", " 64", "4k", ""] {
        assert!(parse_rows(Some(bad), None).is_err(), "{bad:?}");
    }
    assert_eq!(parse_max_delay(None), Ok(DEFAULT_MAX_DELAY_MS));
    assert_eq!(parse_max_delay(Some("0")), Ok(0));
    assert_eq!(parse_max_delay(Some("60000")), Ok(60_000));
    for bad in ["60001", "-1", "1.5", "+1", "", "250ms"] {
        assert!(parse_max_delay(Some(bad)).is_err(), "{bad:?}");
    }
}

#[test]
fn pause_points_are_strictly_inside_the_work_layers() {
    // A full chunk: exactly chunk / ROWS slices.
    assert_eq!(pause_points(CHUNK, 4096, WORK), [7, 14]);
    assert_eq!(pause_points(CHUNK, 6144, WORK), [10]);
    assert_eq!(pause_points(CHUNK, 12288, WORK), Vec::<usize>::new());
    assert_eq!(pause_points(CHUNK, 1024, WORK).len(), 11);
    // A partial chunk: ceil(rows / ROWS).
    assert_eq!(pause_points(5_424, 4096, WORK), [10]);
    assert_eq!(pause_points(4_096, 4096, WORK), Vec::<usize>::new());
    // Never more slices than layers.
    assert_eq!(pause_points(CHUNK, 64, WORK), (1..WORK).collect::<Vec<_>>());
    for work in [WORK, LAYERS] {
        for per in [64, 1024, 4096, 6144, 12288] {
            for rows in (1..=16384).step_by(61) {
                let p = pause_points(rows, per, work);
                assert!(p.windows(2).all(|w| w[0] < w[1]), "{rows}/{per}/{work}: {p:?}");
                assert!(p.iter().all(|&l| (1..work).contains(&l)), "{rows}/{per}/{work}: {p:?}");
                assert_eq!(p.len() + 1, rows.div_ceil(per).clamp(1, work));
            }
        }
    }
}

#[test]
fn decode_only_steps_never_interleave() {
    let mut sessions = vec![Fake::decoder(1, 40_000, 200), Fake::decoder(2, 52_000, 150)];
    let mut engine = Engine::default();
    engine.run(&mut sessions, config(true, 4096, 250));
    assert_eq!(engine.counts, Counts::default());
    assert_eq!(engine.steps, 200);
    assert_eq!(sessions[0].tokens.len(), 201);
}

#[test]
fn prefill_only_steps_run_whole_chunks() {
    let mut sessions = vec![Fake::prompt(0, 61_441, 0)];
    let mut engine = Engine::default();
    engine.run(&mut sessions, config(true, 4096, 250));
    assert_eq!(engine.counts, Counts::default(), "no decoder: nothing to yield to, not a fallback");
    assert_eq!(sessions[0].chunks, cold_chunks(61_441));
    assert_eq!(engine.steps, cold_chunks(61_441).len());
    assert!(sessions[0].traces.iter().all(|t| *t == (0..LAYERS).collect::<Vec<_>>()));
}

#[test]
fn mixed_steps_interleave_slices_with_decode_rounds() {
    let (off, off_engine) = mixed(false, 4096, 10_000, 30_000, 1);
    let (on, on_engine) = mixed(true, 4096, 10_000, 30_000, 1);
    let chunks = cold_chunks(30_000);
    assert_eq!(on[0].chunks, chunks);
    // Each chunk pauses ceil(n / 4096) - 1 times; one decode round per pause.
    let pauses: usize = chunks.iter().map(|&(_, n)| n.div_ceil(4096).min(WORK) - 1).sum();
    assert!(pauses >= 4, "{chunks:?}");
    assert_eq!(on_engine.counts.yielded_decode_steps as usize, pauses);
    assert_eq!(on_engine.counts.subchunks as usize, pauses + on_engine.counts.chunks as usize);
    assert_eq!(on_engine.counts.rounds, on_engine.counts.subchunks);
    assert_eq!(on_engine.counts.fallback_whole_chunks, 0);
    assert_eq!(off_engine.counts, Counts::default());
    // The decoder gets one round per step instead of one per chunk.
    assert_eq!(off[1].rounds_beside_prefill, chunks.len() - 1);
    assert_eq!(on[1].rounds_beside_prefill, chunks.len() - 1 + pauses);
    // The prompt's first token comes later by about one decode round per pause.
    let late = on[0].first_token_ms.unwrap() - off[0].first_token_ms.unwrap();
    assert!((late - pauses as f64 * DECODE_MS).abs() < 1e-6, "{late}");
    assert_eq!(on[0].stats.yields as usize, pauses);
    assert!((on[0].stats.delay.as_secs_f64() * 1e3 - pauses as f64 * DECODE_MS).abs() < 1e-3);
    // Every chunk ran each layer once, in order, slices or not.
    assert!(on[0].traces.iter().all(|t| *t == (0..LAYERS).collect::<Vec<_>>()));
}

#[test]
fn the_delay_cap_is_per_chunk() {
    // 60 ms cap, 25 ms per pause, ROWS 1024: each chunk of four or more
    // slices pauses three times (at 0, 25 and 50 ms of delay) and finishes
    // its remaining layers whole; the next chunk starts with a fresh budget.
    let prompt = 98_304;
    let (on, engine) = mixed(true, 1024, 60, prompt, 2);
    let cold = cold_chunks(prompt);
    assert_eq!(on[0].chunks, cold);
    let slices = |n: usize| n.div_ceil(1024).min(WORK);
    let capped = cold.iter().filter(|&&(_, n)| slices(n) > 4).count();
    let pauses: usize = cold.iter().map(|&(_, n)| (slices(n) - 1).min(3)).sum();
    assert!(capped >= 7, "{cold:?}");
    assert_eq!(engine.counts.yielded_decode_steps as usize, pauses);
    assert_eq!(on[0].stats.yields as usize, pauses);
    assert_eq!(engine.counts.fallback_finished_early as usize, capped);
    assert_eq!(engine.counts.fallback_delay_cap as usize, capped);
    assert_eq!(engine.counts.fallback_whole_chunks, 0, "every chunk paused: none ran whole from its start");
    assert_eq!(engine.counts.chunks, engine.counts.eligible_chunks);
    assert_eq!(on[0].stats.fallbacks as usize, capped);
    // Session F's rule (one budget per prompt) would have stopped after the
    // first chunk's three pauses.
    assert!(pauses > 3);
    // Cap 0: never pauses, every eligible chunk is a counted whole-chunk fallback.
    let (zero, engine) = mixed(true, 4096, 0, 30_000, 1);
    assert_eq!(engine.counts.yielded_decode_steps, 0);
    // Chunks of one slice or less (the 48-row tail) are neither eligible nor fallbacks.
    let sliceable = cold_chunks(30_000).iter().filter(|&&(_, n)| n > 4096).count();
    assert_eq!(sliceable, 3);
    assert_eq!(engine.counts.eligible_chunks as usize, sliceable);
    assert_eq!(engine.counts.fallback_whole_chunks as usize, sliceable);
    assert_eq!(engine.counts.fallback_delay_cap as usize, sliceable);
    assert_eq!(zero[0].chunks, cold_chunks(30_000));
}

/// Session F's setting (ROWS 1024) at C3 with a per-chunk cap: every
/// eligible chunk pauses, until its own cap; the next chunk starts afresh.
/// (240 ms = between nine and ten 25 ms rounds, robust to float rounding.)
#[test]
fn a_full_chunk_pauses_until_its_own_cap_at_rows_1024() {
    let (on, engine) = mixed(true, 1024, 240, 98_304, 2);
    assert_eq!(engine.counts.chunks, engine.counts.eligible_chunks);
    assert_eq!(engine.counts.fallback_whole_chunks, 0);
    // Ten pauses (at 0, 25, ..., 225 ms of delay), then the rest of a chunk with more than eleven slices'
    // worth of rows (n > 11 x 1,024) runs whole.
    let full = cold_chunks(98_304).iter().filter(|&&(_, n)| n > 11 * 1024).count();
    assert!(full >= 7);
    assert_eq!(engine.counts.fallback_finished_early as usize, full);
    assert!(engine.counts.yielded_decode_steps as usize >= 10 * full);
    assert!(on[0].stats.delay <= Duration::from_millis((240 + DECODE_MS as u64) * 8));
}

/// Image chunks never pause (their routing mask is per chunk): a counted
/// path fallback when a decoder waits.
#[test]
fn a_chunk_that_cannot_pause_is_a_path_fallback() {
    let ctx = StepContext { config: config(true, 4096, 250), decoders: 1, chunk: CHUNK, path_ok: true };
    assert_eq!(start(&ctx, CHUNK, WORK, false, 0), Err(Whole::Path));
    assert!(eligible(&start(&ctx, CHUNK, WORK, false, 0)));
    assert_eq!(start(&ctx, 4096, WORK, false, 0), Err(Whole::Small));
    assert!(!eligible(&start(&ctx, 4096, WORK, false, 0)));
    let quiet = StepContext { decoders: 0, ..ctx };
    assert_eq!(start(&quiet, CHUNK, WORK, false, 0), Err(Whole::NoDecoder));
    assert_eq!(start(&ctx, CHUNK, WORK, true, 0), Ok(vec![7, 14]));
    // The paused-rows budget: one full chunk's activations in total.
    assert_eq!(start(&ctx, 6144, WORK, true, 6144), Ok(vec![10]));
    assert_eq!(start(&ctx, 6144, WORK, true, 6145), Err(Whole::OtherPrompt));
    assert!(eligible(&start(&ctx, 6144, WORK, true, 6145)));
}

#[test]
fn chunk_ends_match_the_whole_chunk_split() {
    for prompt in [10_000, 30_000, 61_441, 98_304] {
        let cold = cold_chunks(prompt);
        for rows in [4096, 6144] {
            for decoders in [1, 2] {
                let (off, _) = mixed(false, rows, 10_000, prompt, decoders);
                let (on, engine) = mixed(true, rows, 10_000, prompt, decoders);
                assert_eq!(off[0].chunks, cold, "off {prompt}");
                assert_eq!(on[0].chunks, cold, "on {prompt} rows {rows} decoders {decoders}");
                for (pos, n) in &cold {
                    // Up to the last full chunk every step ends on a chunk
                    // multiple (the prefix grid's restore points).
                    if pos + n <= (prompt - 1) / CHUNK * CHUNK {
                        assert_eq!((pos + n) % CHUNK, 0, "{prompt}: {cold:?}");
                    }
                }
                assert!(on[0].traces.iter().all(|t| *t == (0..LAYERS).collect::<Vec<_>>()));
                if prompt > rows {
                    assert!(engine.counts.yielded_decode_steps > 0, "{prompt}/{rows}");
                }
            }
        }
    }
}

#[test]
fn flag_on_commits_the_same_tokens() {
    for prompt in [10_000, 30_000, 61_441, 98_304] {
        for (rows, cap) in [(4096, 250), (6144, 10_000), (1024, 10_000), (4096, 0)] {
            let (off, _) = mixed(false, rows, cap, prompt, 2);
            let (on, _) = mixed(true, rows, cap, prompt, 2);
            for (a, b) in off.iter().zip(&on) {
                assert_eq!(a.tokens, b.tokens, "session {} prompt {prompt} rows {rows}", a.id);
                assert_eq!(a.chunks, b.chunks);
            }
        }
    }
}

#[test]
fn a_runtime_flip_never_repeats_or_skips_a_layer() {
    let full: Vec<usize> = (0..LAYERS).collect();
    let on = config(true, 4096, 10_000);
    let off = config(false, 4096, 10_000);
    // Flag off while paused: the rest of the chunk runs in the next step.
    let mut sessions = vec![Fake::prompt(0, 40_000, 8), Fake::decoder(1, 50_000, 4_000)];
    let mut engine = Engine::default();
    engine.step(&mut sessions, on);
    assert_eq!(sessions[0].run.as_ref().map(|r| r.at), Some(7));
    engine.step(&mut sessions, off);
    assert!(sessions[0].run.is_none());
    assert_eq!(sessions[0].traces, [full.clone()]);
    assert_eq!(sessions[0].chunks, [(0, CHUNK)]);
    assert_eq!(engine.counts.fallback_whole_chunks + engine.counts.fallback_finished_early, 0, "flag off is not a fallback");
    // Still off: a whole chunk.
    engine.step(&mut sessions, off);
    assert_eq!(sessions[0].chunks.len(), 2);
    assert!(sessions[0].run.is_none());
    // On again mid-prompt: the next chunk is sliced.
    engine.step(&mut sessions, on);
    assert_eq!(sessions[0].run.as_ref().map(|r| r.at), Some(7));
    engine.run(&mut sessions, on);
    assert_eq!(sessions[0].chunks, cold_chunks(40_000));
    assert!(sessions[0].traces.iter().all(|t| *t == full));

    // A ROWS change while paused applies from the next chunk only.
    let mut sessions = vec![Fake::prompt(0, 40_000, 8), Fake::decoder(1, 50_000, 4_000)];
    let mut engine = Engine::default();
    engine.step(&mut sessions, on);
    engine.step(&mut sessions, config(true, 1024, 10_000));
    assert_eq!(sessions[0].run.as_ref().map(|r| (r.at, r.points.clone())), Some((14, vec![7, 14])));
    engine.step(&mut sessions, config(true, 1024, 10_000));
    assert_eq!(sessions[0].traces, [full.clone()]);
    // The next chunk takes the new value: 12 slices.
    engine.step(&mut sessions, config(true, 1024, 10_000));
    assert_eq!(sessions[0].run.as_ref().map(|r| r.points.len()), Some(11));

    // A decoder leaving mid-chunk: the rest of the chunk runs whole.
    let mut sessions = vec![Fake::prompt(0, 30_000, 4), Fake::decoder(1, 50_000, 1)];
    let mut engine = Engine::default();
    engine.step(&mut sessions, on);
    assert_eq!(sessions[0].run.as_ref().map(|r| r.at), Some(7));
    assert!(!sessions[1].decoding());
    engine.step(&mut sessions, on);
    assert!(sessions[0].run.is_none());
    assert_eq!(sessions[0].traces, [full.clone()]);
    assert_eq!(engine.counts.fallback_whole_chunks + engine.counts.fallback_finished_early, 0, "no decoder: not a fallback");

    // A second prompt arriving mid-chunk: the paused one keeps its slices
    // (it holds its activations already); the newcomer's full chunk would
    // exceed the paused-rows budget and runs whole (one counted fallback).
    let mut sessions = vec![Fake::prompt(0, 30_000, 4), Fake::decoder(1, 50_000, 4_000)];
    let mut engine = Engine::default();
    engine.step(&mut sessions, on);
    sessions.push(Fake::prompt(2, 20_000, 4));
    engine.step(&mut sessions, on);
    assert_eq!(sessions[0].run.as_ref().map(|r| r.at), Some(14));
    assert!(sessions[2].run.is_none());
    assert_eq!(sessions[2].chunks, [(0, CHUNK)]);
    assert_eq!(engine.counts.fallback_finished_early, 0);
    assert_eq!(engine.counts.fallback_whole_chunks, 1);
    assert_eq!(engine.counts.fallback_other_prompt, 1);
    engine.run(&mut sessions, on);
    assert_eq!(sessions[0].traces[0], full);
    assert_eq!(sessions[0].chunks, cold_chunks(30_000));
    assert_eq!(sessions[2].chunks, cold_chunks(20_000));
}

/// The rejected alternative: cutting a chunk's rows (12,288 -> 3 x 4,096)
/// would end prompt steps where cold prefill never does, so the rows after
/// them would run in matrix shapes cold prefill never uses (round 55) and
/// the chunk-multiple snapshots would come from a different split.
#[test]
fn a_row_split_would_end_steps_off_the_cold_split() {
    for prompt in [30_000, 61_441, 98_304] {
        let cold: Vec<usize> = cold_chunks(prompt).iter().map(|&(p, n)| p + n).collect();
        let rows_split: Vec<usize> = cold_chunks(prompt)
            .iter()
            .flat_map(|&(p, n)| (1..=n.div_ceil(4096)).map(move |i| (p + i * 4096).min(p + n)))
            .collect();
        assert!(rows_split.iter().any(|e| !cold.contains(e)), "{prompt}");
        assert!(rows_split.contains(&4096) && !cold.contains(&4096));
    }
}

#[test]
fn the_request_line_is_unchanged_when_nothing_was_sliced() {
    assert_eq!(PromptStats::default().log_suffix(), "");
    let stats = PromptStats { slices: 3, yields: 2, fallbacks: 1, delay: Duration::from_millis(51) };
    assert_eq!(stats.log_suffix(), " interleave_slices=3 yields=2 delay_ms=51 fallback_chunks=1");
}

#[test]
fn live_guard_counts_paused_chunks() {
    let before = live();
    let a = Live::new();
    let b = Live::new();
    assert!(live() >= before + 2);
    drop((a, b));
    // No other CPU test creates a guard (the fake engine keeps its own state).
    assert_eq!(live(), before);
}

/// Turn tails at C3 (production's turn steps leave ~2.6k-row chunks): two
/// prompts prefilling in the same step both slice while their rows fit the
/// budget, and each still runs every layer once on the cold split.
#[test]
fn two_short_prompts_slice_in_the_same_step() {
    let on = config(true, 1024, 10_000);
    let mut sessions = vec![
        Fake::prompt(0, 2_600, 4),
        Fake::prompt(1, 3_100, 4),
        Fake::decoder(2, 50_000, 4_000),
    ];
    let mut engine = Engine::default();
    engine.step(&mut sessions, on);
    assert!(sessions[0].run.is_some() && sessions[1].run.is_some(), "both paused in the first step");
    engine.run(&mut sessions, on);
    assert_eq!(engine.counts.fallback_whole_chunks + engine.counts.fallback_finished_early, 0);
    assert_eq!(engine.counts.chunks, engine.counts.eligible_chunks);
    for (s, prompt) in sessions.iter().zip([2_600, 3_100]) {
        assert_eq!(s.chunks, cold_chunks(prompt));
        assert!(s.traces.iter().all(|t| *t == (0..LAYERS).collect::<Vec<_>>()));
    }
    // The same tokens as the flag-off schedule.
    let mut off = vec![
        Fake::prompt(0, 2_600, 4),
        Fake::prompt(1, 3_100, 4),
        Fake::decoder(2, 50_000, 4_000),
    ];
    Engine::default().run(&mut off, config(false, 1024, 10_000));
    for (a, b) in off.iter().zip(&sessions) {
        assert_eq!(a.tokens, b.tokens);
    }
}
