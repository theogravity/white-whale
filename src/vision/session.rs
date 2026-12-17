//! A session's image spans on the model path (docs/notes/vision-design-2026-12-16.md §3 "Straddling chunks", §5
//! steps 3–4): which spans a prompt chunk computes rows of, which of them still need the encoder, and when an
//! encoded span's rows can be dropped.
//!
//! | Event | What happens |
//! |---|---|
//! | Admission (`new`) | Spans the prefix restore covers completely are counted (`/metrics` `vision.restored_spans`) and never decoded; the others start their pixel decode on the image decode pool (`ImageSource::prefetch`) |
//! | Before a step | A session whose next chunk meets a span still decoding sits the step out (`decoded_for`); the inference thread never waits on a decode |
//! | A chunk starts | Every span it computes a row of and that has no encoded rows yet is encoded (`to_encode`), once |
//! | The chunk's embedding | Each intersecting span's sub-range is merged (`chunk`) |
//! | The chunk ends | Encoded rows of spans that end at or before the new position are dropped (`release_before`) |
//!
//! The encoded rows are generic (`R`) so the bookkeeping is testable without a GPU; the model keeps device rows.
use super::intake::ImageSpan;
use std::ops::Range;

/// The image spans of one session and the encoded rows of the spans in progress.
pub(crate) struct SessionImages<R> {
    spans: Vec<ImageSpan>,
    /// Per span: the aligner rows, from the first chunk that computes a row of the span until the chunk that
    /// computes its last row.
    encoded: Vec<Option<R>>,
}

impl<R> Default for SessionImages<R> {
    fn default() -> Self {
        Self { spans: Vec::new(), encoded: Vec::new() }
    }
}

/// The spans whose rows start at or past `reused` in part: those a prefill computes rows of (the pixel decode is
/// started for them at admission).
pub(crate) fn pending(spans: &[ImageSpan], reused: usize) -> impl Iterator<Item = &ImageSpan> {
    spans.iter().filter(move |s| s.start + s.len > reused)
}

impl<R> SessionImages<R> {
    /// An admitted request's spans (prompt order) with `reused` rows restored from the prefix tier: start the pixel
    /// decode of every span the prefill will compute rows of, count the others as restored.
    pub(crate) fn new(spans: Vec<ImageSpan>, reused: usize) -> Self {
        let mut started = 0;
        for span in pending(&spans, reused) {
            span.source.prefetch();
            started += 1;
        }
        if spans.len() > started {
            super::intake::stats::restored(spans.len() - started);
        }
        let encoded = spans.iter().map(|_| None).collect();
        Self { spans, encoded }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    pub(crate) fn spans(&self) -> &[ImageSpan] {
        &self.spans
    }

    /// The indices of the spans that meet the prompt rows `[pos, pos + rows)`.
    pub(crate) fn range(&self, pos: usize, rows: usize) -> Range<usize> {
        let first = self.spans.partition_point(|s| s.start + s.len <= pos);
        let end = self.spans.partition_point(|s| s.start < pos + rows);
        first..end.max(first)
    }

    /// Spans the chunk `[pos, pos + rows)` computes rows of that have no encoded rows yet.
    pub(crate) fn to_encode(&self, pos: usize, rows: usize) -> Vec<usize> {
        self.range(pos, rows).filter(|&i| self.encoded[i].is_none()).collect()
    }

    /// Every span the chunk `[pos, pos + rows)` still has to encode has finished its pixel decode; the
    /// decode of any that has not is started (idempotent). The model checks this instead of waiting on
    /// a decode (security review 2026-12-16, F3).
    pub(crate) fn decoded_for(&self, pos: usize, rows: usize) -> bool {
        let mut all = true;
        for i in self.to_encode(pos, rows) {
            let source = &self.spans[i].source;
            if !source.decoded() {
                source.prefetch();
                all = false;
            }
        }
        all
    }

    pub(crate) fn set_encoded(&mut self, index: usize, rows: R) {
        self.encoded[index] = Some(rows);
    }

    /// The chunk's view: the intersecting spans and their encoded rows (`None` when no span meets the chunk).
    pub(crate) fn chunk(&self, pos: usize, rows: usize) -> Option<ChunkImages<'_, R>> {
        let range = self.range(pos, rows);
        (!range.is_empty()).then(|| ChunkImages { spans: &self.spans[range.clone()], encoded: &self.encoded[range] })
    }

    /// The prompt reached `pos`: drop the encoded rows of every span that ends at or before it (a prefix-share
    /// restore that jumps over a span drops its rows too).
    pub(crate) fn release_before(&mut self, pos: usize) {
        for (span, rows) in self.spans.iter().zip(self.encoded.iter_mut()) {
            if span.start + span.len > pos {
                break;
            }
            *rows = None;
        }
    }

    /// Drop every encoded row (a suspended session gives its device memory back; the next chunk re-encodes).
    pub(crate) fn drop_encoded(&mut self) {
        self.encoded.iter_mut().for_each(|r| *r = None);
    }

    /// Spans holding encoded rows (tests).
    #[cfg(test)]
    pub(crate) fn held(&self) -> Vec<usize> {
        (0..self.spans.len()).filter(|&i| self.encoded[i].is_some()).collect()
    }
}

/// The image spans starting in `[from, to)` are the same images (digest and grid) at the same positions in both
/// prompts: with equal ids there, their prefix keys agree over the range too.
pub(crate) fn same_images(a: &[ImageSpan], b: &[ImageSpan], from: usize, to: usize) -> bool {
    let within = move |s: &&ImageSpan| s.start >= from && s.start < to;
    let mark = |s: &ImageSpan| (s.start, s.digest, s.plan);
    a.iter().filter(within).map(mark).eq(b.iter().filter(within).map(mark))
}

/// The image spans that meet one prompt chunk and their encoded rows (same indices).
pub(crate) struct ChunkImages<'a, R> {
    pub spans: &'a [ImageSpan],
    pub encoded: &'a [Option<R>],
}

#[cfg(test)]
#[path = "session_tests.rs"]
pub(crate) mod tests;
