//! Images on the model path (docs/notes/vision-design-2026-12-16.md §3, §5 steps 3–5): the admission check of a
//! prompt's image spans, the encoder run when the first chunk that computes a row of a span starts, the merge of the
//! chunk's sub-range of each span right after the token embedding, and the chunk's routing mask.
//!
//! | Step | Where | Text prompt |
//! |---|---|---|
//! | Span check, prefetch of the pixel decode | `start_request_images` (`check_spans`, `SessionImages::new`) | skipped (no spans) |
//! | Decode check (the scheduler defers a session whose chunk is still decoding), encode (layer-0 device) | `images_waiting`, `prefill_run` → `encode_chunk_images` | `to_encode` of an empty list |
//! | Merge into `h` | `forward_layers` / `forward_layers_two_chunks` → `merge_chunk_images` | `ForwardItem::images` is `None` |
//! | Routing mask | `prefill_run` → `Runtime::image_rows` | stays `None` |
//! | Encoded rows dropped | after the chunk (`release_before`), on suspend (`drop_encoded`) | nothing held |
use super::{Model, Session};
use crate::{
    runtime::{phase, Dev},
    vision::{
        error::classify,
        intake::{stats, ImageSpan},
        plan::IMAGE_TOKEN_ID,
        route::{self, RouteMask},
        session::ChunkImages,
    },
};
use anyhow::{ensure, Context, Result};

unsafe extern "C" {
    fn cudaStreamSynchronize(stream: *mut std::ffi::c_void) -> i32;
}

/// A prompt's image spans against its ids: in prompt order, disjoint, inside the prompt, each `plan.tokens()` long
/// and made of image ids only, and no image id outside a span (an image row without a span would embed the bare
/// placeholder token). Called only for a prompt with spans.
pub(super) fn check_spans(ids: &[u32], spans: &[ImageSpan]) -> Result<()> {
    let mut end = 0;
    let mut covered = 0;
    for (i, span) in spans.iter().enumerate() {
        ensure!(
            span.start >= end && span.len == span.plan.tokens() && span.start + span.len <= ids.len(),
            "image span {i} ({}+{}) is out of order, misplaced or not its plan's length",
            span.start,
            span.len
        );
        ensure!(
            ids[span.start..span.start + span.len].iter().all(|&t| t == IMAGE_TOKEN_ID),
            "image span {i} holds ids other than the image token"
        );
        end = span.start + span.len;
        covered += span.len;
    }
    ensure!(
        ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count() == covered,
        "the prompt holds image token ids outside its image spans"
    );
    Ok(())
}

/// The chunk's routing mask (`vision::route`): `Some` only when the chunk computes image rows.
pub(super) fn chunk_mask(chunk_ids: &[u32], images: bool) -> Option<RouteMask> {
    if !images {
        return None;
    }
    route::image_rows(chunk_ids).map(RouteMask::new)
}

impl Model {
    /// The session's next prompt chunk meets an image span whose pixel decode has not finished (security review
    /// 2026-12-16, F3): the scheduler leaves the session out of this step, the others step, and it is checked again
    /// at the next one. A prompt chunk is at most two chunk sizes (`plan_step`), the window checked here.
    pub(crate) fn images_waiting(&self, session: &Session) -> bool {
        session.is_prefill()
            && !session.images.is_empty()
            && !session.images.decoded_for(session.pos, 2 * self.chunk.max(1))
    }

    /// Before a prompt chunk of `rows` rows at `pos`: encode every image span the chunk computes rows of and that is
    /// not encoded yet, on the layer-0 device (where the chunk's embedding runs). The caller has checked that their
    /// pixel decodes finished (`prefill_run`); a decode failure fails the request as an image error
    /// (`vision::error::ImageError`, recorded under `/metrics` `request_errors.image`).
    pub(super) fn encode_chunk_images(&mut self, session: &mut Session, pos: usize, rows: usize) -> Result<()> {
        let todo = session.images.to_encode(pos, rows);
        if todo.is_empty() {
            return Ok(());
        }
        let encoder = self.vision.clone().context("image spans reached the model without a pinned encoder")?;
        self.rt.layer(0)?;
        for index in todo {
            let t = phase::start();
            let span = &session.images.spans()[index];
            let image = span
                .source
                .try_preprocessed()
                .context("an image span reached its encode before its pixel decode finished")?
                .map_err(|e| anyhow::Error::from(classify(e, index, &format!("images[{index}]"))))?;
            let started = std::time::Instant::now();
            let encoded = encoder.encode(&mut self.rt, image)?;
            // The encode's device work completes here: its time is counted whole and a CUDA error fails this
            // chunk, not a later one (image chunks only; a text chunk never reaches this).
            let code = unsafe { cudaStreamSynchronize(std::ptr::null_mut()) };
            ensure!(code == 0, "vision encoder: CUDA error {code} on device {}", self.rt.device);
            stats::encoded(span.plan.image_rows(), started.elapsed());
            phase::add(phase::VISION, t);
            session.images.set_encoded(index, encoded);
        }
        Ok(())
    }

    /// Merge the image rows of `images` that lie in prompt rows `[pos, pos + rows)` into those rows' residual
    /// streams `h` (just embedded on the current device): every intersecting span's sub-range, delimiters included.
    pub(super) fn merge_chunk_images(
        &mut self,
        h: &mut Dev,
        pos: usize,
        rows: usize,
        images: &ChunkImages<'_, Dev>,
    ) -> Result<()> {
        let t = phase::start();
        let encoder = self.vision.clone().context("image spans reached the model without a pinned encoder")?;
        for (span, encoded) in images.spans.iter().zip(images.encoded) {
            let encoded = encoded.as_ref().context("an image span was merged before its encode")?;
            encoder.merge(&mut self.rt, h, pos, rows, span.start, &span.plan, encoded)?;
        }
        self.rt.debug_sync_with(|| format!("vision merge pos {pos} rows {rows}"))?;
        phase::add(phase::VISION, t);
        Ok(())
    }

    /// The next FFN calls of the chunk in flight route its rows `[start, start + len)` (bounded replay keeps the last
    /// rows, the two-chunk pipeline routes each half): moves the routing mask's window. No mask: nothing.
    pub(super) fn route_window(&mut self, start: usize, len: usize) -> Result<()> {
        if let Some(mask) = &mut self.rt.image_rows {
            mask.set_window(start, len)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::session::tests::support::span_at;

    #[test]
    fn spans_must_cover_exactly_the_image_ids() {
        // A 1x1 LLM grid: START, IMAGE, NEWLINE, END (4 positions).
        let a = span_at(2, 1, 1, 1);
        let mut ids = vec![5, 6, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 7];
        assert!(check_spans(&ids, std::slice::from_ref(&a)).is_ok());
        // A bare image id outside the span.
        ids.push(IMAGE_TOKEN_ID);
        assert!(check_spans(&ids, std::slice::from_ref(&a)).is_err());
        ids.pop();
        // A span over text ids, one that runs past the prompt, out of order.
        assert!(check_spans(&ids, &[span_at(1, 1, 1, 1)]).is_err());
        assert!(check_spans(&ids[..5], std::slice::from_ref(&a)).is_err());
        let mut two = ids.clone();
        two.extend([IMAGE_TOKEN_ID; 4]);
        assert!(check_spans(&two, &[a.clone(), span_at(7, 1, 1, 2)]).is_ok());
        assert!(check_spans(&two, &[span_at(7, 1, 1, 2), a]).is_err());
    }

    #[test]
    fn only_image_chunks_get_a_routing_mask() {
        assert!(chunk_mask(&[1, 2, 3], false).is_none());
        assert!(chunk_mask(&[1, 2, 3], true).is_none());
        assert!(chunk_mask(&[1, IMAGE_TOKEN_ID, 3], false).is_none());
        let mask = chunk_mask(&[1, IMAGE_TOKEN_ID, 3], true).unwrap();
        assert_eq!(mask.host(), Some(&[0, 1, 0][..]));
    }
}

#[cfg(test)]
#[path = "model_vision_gpu_tests.rs"]
mod gpu_tests;
