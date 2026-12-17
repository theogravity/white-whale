//! The image rows of the prompt chunk in flight (docs/notes/vision-design-2026-12-16.md §3 "Image mask", "Routing
//! bias"): a row is an image row exactly when its id is `IMAGE_TOKEN_ID`. The model sets the mask on the runtime for
//! a prompt chunk that holds image rows (`Runtime::image_rows`) and moves its window with the rows of each FFN call
//! (bounded replay keeps the last rows, the two-chunk pipeline routes each half alone); the MoE router then adds
//! `ffn.gate.bias_vl` instead of `ffn.gate.bias` on those rows.
//!
//! A chunk without image rows never gets a mask: every router keeps today's kernels and host code (one `Option`
//! test per FFN call). A window without image rows (the text tail of an image chunk) counts as no mask too.
use super::plan::IMAGE_TOKEN_ID;
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Result};

/// One byte per row, 1 for an image row; `None` when no row is one (the text-only path).
pub(crate) fn image_rows(ids: &[u32]) -> Option<Vec<u8>> {
    ids.contains(&IMAGE_TOKEN_ID).then(|| ids.iter().map(|&t| u8::from(t == IMAGE_TOKEN_ID)).collect())
}

/// Bytes packed four per F32 slot (little-endian), the runtime's upload unit; the device copy is read as bytes.
pub(crate) fn pack_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut word = [0u8; 4];
            word[..c.len()].copy_from_slice(c);
            f32::from_bits(u32::from_le_bytes(word))
        })
        .collect()
}

/// Upload a byte mask to the runtime's current device (packed in F32 slots).
pub(crate) fn upload(rt: &mut Runtime, bytes: &[u8]) -> Result<Dev> {
    rt.to_device(&pack_bytes(bytes))
}

/// The image mask of one prompt chunk and the rows of the FFN call it applies to.
pub(crate) struct RouteMask {
    rows: Vec<u8>,
    /// `[start, start + len)` of `rows`: the rows of the next FFN call.
    window: (usize, usize),
    /// The whole mask on each device that routed with it so far.
    device: Vec<(i32, Dev)>,
}

impl RouteMask {
    pub(crate) fn new(rows: Vec<u8>) -> Self {
        let len = rows.len();
        Self { rows, window: (0, len), device: Vec::new() }
    }

    /// The next FFN calls route chunk rows `[start, start + len)`.
    pub(crate) fn set_window(&mut self, start: usize, len: usize) -> Result<()> {
        ensure!(start + len <= self.rows.len(), "image mask window {start}+{len} outside {} rows", self.rows.len());
        self.window = (start, len);
        Ok(())
    }

    /// The window's bytes; `None` when it holds no image row.
    pub(crate) fn host(&self) -> Option<&[u8]> {
        let rows = &self.rows[self.window.0..self.window.0 + self.window.1];
        rows.contains(&1).then_some(rows)
    }
}

impl Runtime {
    /// The host image mask of the FFN call about to route `batch` rows: `None` without a mask, outside a prompt
    /// chunk, or when the window holds no image row.
    pub(crate) fn image_rows_host(&self, batch: usize) -> Result<Option<&[u8]>> {
        let Some(mask) = self.image_rows.as_ref().filter(|_| self.target_prefill) else { return Ok(None) };
        let Some(rows) = mask.host() else { return Ok(None) };
        ensure!(rows.len() == batch, "image mask window of {} rows for an FFN call of {batch}", rows.len());
        Ok(Some(rows))
    }

    /// `image_rows_host` as a device pointer on the current device (the mask is uploaded once per device and
    /// chunk; the window is an offset into it).
    pub(crate) fn image_rows_device(&mut self, batch: usize) -> Result<Option<*const u8>> {
        if self.image_rows_host(batch)?.is_none() {
            return Ok(None);
        }
        let mut mask = self.image_rows.take().expect("checked above");
        let device = self.device;
        let result = (|| {
            if !mask.device.iter().any(|(d, _)| *d == device) {
                let dev = upload(self, &mask.rows)?;
                mask.device.push((device, dev));
            }
            let dev = &mask.device.iter().find(|(d, _)| *d == device).expect("uploaded above").1;
            // SAFETY: the window lies inside the uploaded rows (`set_window`).
            Ok(unsafe { dev.as_ptr().cast::<u8>().add(mask.window.0) })
        })();
        self.image_rows = Some(mask);
        result.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_marks_exactly_the_image_id_and_is_absent_for_text() {
        assert_eq!(image_rows(&[1, 2, 3, 128815]), None);
        assert_eq!(image_rows(&[]), None);
        let ids = [7, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 9, IMAGE_TOKEN_ID - 1, IMAGE_TOKEN_ID + 1, IMAGE_TOKEN_ID];
        assert_eq!(image_rows(&ids), Some(vec![0, 1, 1, 0, 0, 0, 1]));
    }

    #[test]
    fn windows_follow_the_ffn_rows_and_text_windows_count_as_no_mask() -> Result<()> {
        let mut mask = RouteMask::new(vec![0, 1, 1, 0, 0, 0]);
        assert_eq!(mask.host(), Some(&[0, 1, 1, 0, 0, 0][..]));
        mask.set_window(1, 2)?;
        assert_eq!(mask.host(), Some(&[1, 1][..]));
        mask.set_window(3, 3)?;
        assert_eq!(mask.host(), None);
        assert!(mask.set_window(4, 3).is_err());
        Ok(())
    }

    #[test]
    fn bytes_pack_four_per_slot_little_endian() {
        let packed = pack_bytes(&[1, 0, 0, 1, 1]);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0].to_bits().to_le_bytes(), [1, 0, 0, 1]);
        assert_eq!(packed[1].to_bits().to_le_bytes(), [1, 0, 0, 0]);
    }
}
