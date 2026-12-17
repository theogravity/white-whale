//! The span bookkeeping on synthetic chunk plans: intersection, encode once, drop after the last row, straddling
//! chunks, spans the restore covers, and which spans start their pixel decode at admission.
use super::*;
use crate::vision::plan::ImagePlan;

/// Spans over a shared dummy source (the bookkeeping reads only `start`, `len`, `plan` and `digest`).
pub(crate) mod support {
    use super::*;
    use crate::vision::intake::ImageSource;
    use std::sync::{Arc, OnceLock};

    pub(crate) fn source() -> Arc<ImageSource> {
        static SOURCE: OnceLock<Arc<ImageSource>> = OnceLock::new();
        SOURCE
            .get_or_init(|| {
                let bytes = std::fs::read(format!(
                    "{}/tests/fixtures/vision/inputs/rgba_partial.png",
                    env!("CARGO_MANIFEST_DIR")
                ))
                .unwrap();
                Arc::new(ImageSource::new(bytes, crate::vision::decode::DEFAULT_MAX_PIXELS, &crate::vision::plan::PlanConfig::default()).unwrap())
            })
            .clone()
    }

    /// A span at `start` with an `n_llm_h` x `n_llm_w` grid and a digest made of `seed`.
    pub(crate) fn span_at(start: usize, n_llm_h: usize, n_llm_w: usize, seed: u8) -> ImageSpan {
        let plan = ImagePlan {
            best_w: n_llm_w * 42,
            best_h: n_llm_h * 42,
            n_vit_h: n_llm_h * 3,
            n_vit_w: n_llm_w * 3,
            n_llm_h,
            n_llm_w,
        };
        ImageSpan { start, len: plan.tokens(), plan, digest: [seed; 32], source: source() }
    }
}
use support::span_at;

/// Two spans: [10, 20) (2 x 3 grid: 2 * 4 + 2 = 10 positions) and [30, 34) (1 x 1 grid).
fn two() -> Vec<ImageSpan> {
    vec![span_at(10, 2, 3, 1), span_at(30, 1, 1, 2)]
}

/// Run a prompt of `len` rows in chunks of `chunk` from `reused`, as `prefill_run` does: encode what the chunk
/// needs, check the merge view, release after the chunk. Returns (encode order, spans held after each chunk).
fn run(spans: Vec<ImageSpan>, reused: usize, len: usize, chunk: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut images: SessionImages<u32> = SessionImages::new(spans, reused);
    let (mut encodes, mut held) = (vec![], vec![]);
    let mut pos = reused;
    while pos < len {
        let rows = chunk.min(len - pos);
        for i in images.to_encode(pos, rows) {
            encodes.push(i);
            images.set_encoded(i, i as u32);
        }
        if let Some(view) = images.chunk(pos, rows) {
            assert!(view.encoded.iter().all(Option::is_some), "every merged span is encoded");
            for s in view.spans {
                assert!(s.start < pos + rows && s.start + s.len > pos, "only intersecting spans are merged");
            }
        }
        assert!(images.to_encode(pos, rows).is_empty(), "encoded once");
        pos += rows;
        images.release_before(pos);
        held.push(images.held());
    }
    (encodes, held)
}

#[test]
fn one_chunk_encodes_each_span_once_and_drops_them_after() {
    let (encodes, held) = run(two(), 0, 40, 64);
    assert_eq!(encodes, [0, 1]);
    assert_eq!(held, [Vec::<usize>::new()]);
}

#[test]
fn a_straddling_span_is_encoded_at_its_first_chunk_and_kept_until_its_last() {
    // Chunks of 8: [0,8) none, [8,16) encodes span 0, [16,24) merges the rest of it and drops it, [24,32) encodes
    // span 1 (rows 30, 31), [32,40) ends it.
    let (encodes, held) = run(two(), 0, 40, 8);
    assert_eq!(encodes, [0, 1]);
    assert_eq!(held, [vec![], vec![0], vec![], vec![1], vec![]]);
    // Chunks of 3: span 0 spans four chunks.
    let (encodes, held) = run(two(), 0, 40, 3);
    assert_eq!(encodes, [0, 1]);
    let holding_0 = held.iter().filter(|h| h.contains(&0)).count();
    assert_eq!(holding_0, 3, "{held:?}");
}

#[test]
fn restored_spans_are_never_encoded_and_a_partly_restored_one_is() {
    // The restore covers span 0 completely.
    let (encodes, _) = run(two(), 20, 40, 8);
    assert_eq!(encodes, [1]);
    // The restore ends inside span 0: its remaining rows need the whole image encoded.
    let (encodes, held) = run(two(), 16, 40, 8);
    assert_eq!(encodes, [0, 1]);
    assert_eq!(held[0], Vec::<usize>::new());
    // Everything restored.
    let images: SessionImages<u32> = SessionImages::new(two(), 40);
    assert!(images.to_encode(40, 1).is_empty() && images.chunk(40, 1).is_none());
}

#[test]
fn chunk_views_cover_exactly_the_intersecting_spans() {
    let images: SessionImages<u32> = SessionImages::new(two(), 0);
    assert_eq!(images.range(0, 10), 0..0);
    assert_eq!(images.range(0, 11), 0..1);
    assert_eq!(images.range(19, 1), 0..1);
    assert_eq!(images.range(20, 10), 1..1);
    assert_eq!(images.range(19, 12), 0..2);
    assert_eq!(images.range(34, 100), 2..2);
    assert!(images.chunk(20, 10).is_none());
    assert_eq!(images.chunk(15, 20).unwrap().spans.len(), 2);
}

#[test]
fn a_jump_past_a_span_drops_its_rows_and_suspend_drops_all() {
    let mut images: SessionImages<u32> = SessionImages::new(two(), 0);
    images.set_encoded(0, 7);
    images.set_encoded(1, 8);
    images.release_before(25);
    assert_eq!(images.held(), [1]);
    images.drop_encoded();
    assert!(images.held().is_empty());
}

#[test]
fn only_spans_past_the_restore_start_their_decode() {
    let spans = two();
    let starts = |reused| pending(&spans, reused).map(|s| s.start).collect::<Vec<_>>();
    assert_eq!(starts(0), [10, 30]);
    assert_eq!(starts(19), [10, 30]);
    assert_eq!(starts(20), [30]);
    assert_eq!(starts(33), [30]);
    assert_eq!(starts(34), Vec::<usize>::new());
    // Admission counts the covered spans as restored.
    let before = crate::vision::intake::stats::stats(true, false).restored_spans;
    let _: SessionImages<u32> = SessionImages::new(two(), 34);
    assert!(crate::vision::intake::stats::stats(true, false).restored_spans >= before + 2);
}

#[test]
fn prefixes_share_images_only_when_their_digests_and_grids_match() {
    let a = two();
    let mut b = two();
    assert!(same_images(&a, &b, 0, 40));
    b[1].digest = [9; 32];
    assert!(same_images(&a, &b, 0, 30), "span 1 starts at 30, outside the range");
    assert!(!same_images(&a, &b, 0, 31));
    assert!(!same_images(&a, &b[..1], 0, 40));
    assert!(same_images(&[], &[], 0, 40));
}

/// Security review 2026-12-16, F3: `decoded_for` never waits. While a span the chunk still has to encode is not
/// decoded it answers false at once and starts that decode on the decode pool; once the decode has finished it
/// answers true. Spans outside the chunk are neither counted nor started.
#[test]
fn decoded_for_starts_the_decode_and_never_waits() {
    use crate::vision::intake::ImageSource;
    let fresh = || {
        let bytes = std::fs::read(format!("{}/tests/fixtures/vision/inputs/corn.jpeg", env!("CARGO_MANIFEST_DIR"))).unwrap();
        std::sync::Arc::new(
            ImageSource::new(bytes, crate::vision::decode::DEFAULT_MAX_PIXELS, &crate::vision::plan::PlanConfig::default())
                .unwrap(),
        )
    };
    let mut spans = two();
    spans[0].source = fresh();
    spans[1].source = fresh();
    let images: SessionImages<u32> = SessionImages::new(spans, 40);
    assert!(images.decoded_for(0, 5), "no span in the chunk");
    assert!(!images.decoded_for(0, 15), "span 0 not decoded yet");
    let t0 = std::time::Instant::now();
    while !images.spans()[0].source.decoded() {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "the decode was not started");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(images.decoded_for(0, 15));
    assert!(!images.spans()[1].source.decoded(), "span 1 is outside the chunk: not started");
}
