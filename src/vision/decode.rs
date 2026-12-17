//! Image bytes to ViT patches (design note §2 "Pixels", §2b, §4 `decode.rs`).
//!
//! The pipeline is the vLLM stack's image load followed by the pack's `load_image`
//! (`inference/image_processor.py`):
//!
//! 1. sniff the format from the bytes (a request's `media_type` is advisory and not read) and read
//!    the header: dimensions and EXIF orientation; refuse an image over the pixel cap before any
//!    pixel is decoded (`VLLM_MAX_IMAGE_PIXELS` semantics, `WW_IMAGE_MAX_PIXELS`);
//! 2. decode (a GIF's first frame), apply the EXIF orientation (vLLM `normalize_image`);
//! 3. an image with an alpha channel (RGBA, LA, a palette or grey image with a transparent index)
//!    is composited on white with Pillow's paste arithmetic (vLLM `rgba_to_rgb`); everything else
//!    is converted to 8-bit RGB;
//! 4. `ImageOps.pad` to the planned size: Pillow's `contain` (aspect-preserving size, ties to even)
//!    resized with Pillow's BICUBIC resampler (`Resample.c`: Catmull-Rom with a = -0.5, support
//!    scaled when downsampling, 22-bit fixed-point coefficients, a horizontal then a vertical pass
//!    with 8-bit clipping between them), centred on a grey (127, 127, 127) canvas;
//! 5. `(x / 255 - 0.5) / 0.5` in F32, rounded to BF16, cut into `[patch][c][dy][dx]`.
//!
//! Goldens: tests/fixtures/vision/patches.json (tools/gen_vision_goldens.py).

use super::plan::{plan_with, ImagePlan, PlanConfig, Preprocessed, PATCH, PATCH_FEATURES};
use super::error::{fail, ImageErrorCode};
use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use sha2::{Digest, Sha256};
use std::io::Cursor;

/// vLLM's `VLLM_MAX_IMAGE_PIXELS` default, the `WW_IMAGE_MAX_PIXELS` default.
pub const DEFAULT_MAX_PIXELS: u64 = 178_956_970;
/// The pad colour of `load_image`.
const GREY: u8 = 127;

/// The decoder of `bytes`, its oriented size (width, height) and orientation, after the pixel cap.
fn open(bytes: &[u8], max_pixels: u64) -> Result<(impl ImageDecoder + '_, (u32, u32), image::metadata::Orientation)> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| fail(ImageErrorCode::InvalidImageFormat, "cannot read the image", format!("cannot read the image: {e}")))?;
    let Some(format) = reader.format() else {
        return Err(fail(
            ImageErrorCode::InvalidImageFormat,
            "unrecognised image format",
            "unsupported or unrecognised image format",
        ));
    };
    let mut reader = reader;
    let mut limits = Limits::no_limits();
    // The decoder's own allocations: room for the capped pixel count at 16 bits per RGBA channel.
    limits.max_alloc = Some(max_pixels.saturating_mul(8).saturating_add(64 << 20));
    reader.limits(limits);
    let mut decoder = reader.into_decoder().map_err(|e| {
        fail(
            ImageErrorCode::InvalidImageFormat,
            "cannot decode the image",
            format!("cannot decode the image ({}): {e}", format.to_mime_type()),
        )
    })?;
    let (w, h) = decoder.dimensions();
    let pixels = u64::from(w) * u64::from(h);
    if pixels > max_pixels {
        return Err(fail(
            ImageErrorCode::ImageTooLarge,
            "over WW_IMAGE_MAX_PIXELS",
            format!("the image is {w}x{h} ({pixels} pixels), over the limit of {max_pixels} pixels (WW_IMAGE_MAX_PIXELS)"),
        ));
    }
    if pixels == 0 {
        return Err(fail(ImageErrorCode::InvalidImageFormat, "empty image", format!("the image is empty ({w}x{h})")));
    }
    // vLLM suppresses every orientation error (`normalize_image`); so does the engine.
    let orientation = decoder.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
    use image::metadata::Orientation::*;
    let size = match orientation {
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH => (h, w),
        _ => (w, h),
    };
    Ok((decoder, size, orientation))
}

/// The displayed size (width, height) of an image from its header only (EXIF orientation applied),
/// for token counting: no pixel is decoded. `max_pixels`: `WW_IMAGE_MAX_PIXELS` (the server's
/// intake policy, src/vision/intake.rs `Policy`).
pub fn dimensions(bytes: &[u8], max_pixels: u64) -> Result<(u32, u32)> {
    open(bytes, max_pixels).map(|(_, size, _)| size)
}

/// Decode, plan, pad, normalise and patchify one image (module doc) under the pixel cap; the digest
/// is the SHA-256 of `bytes`.
#[allow(dead_code)] // the pack's defaults: goldens and GPU tests; the server uses `preprocess_with`
pub fn preprocess(bytes: &[u8], max_pixels: u64) -> Result<Preprocessed> {
    preprocess_with(bytes, max_pixels, &PlanConfig::default())
}

/// `preprocess` under the server's grid settings (`WW_IMAGE_MAX_TOKENS`, `WW_IMAGE_MIN_PIXELS`).
pub fn preprocess_with(bytes: &[u8], max_pixels: u64, config: &PlanConfig) -> Result<Preprocessed> {
    let (w, h, rgb) = decode_rgb(bytes, max_pixels)?;
    let plan = plan_with(w, h, config)?;
    let padded = pad(&rgb, w as usize, h as usize, &plan)?;
    Ok(Preprocessed { plan, patches: patchify(&padded, &plan), digest: Sha256::digest(bytes).into() })
}

/// Steps 1–3: the oriented image as 8-bit RGB (width, height, `w × h × 3` bytes).
pub fn decode_rgb(bytes: &[u8], max_pixels: u64) -> Result<(u32, u32, Vec<u8>)> {
    let (decoder, _, orientation) = open(bytes, max_pixels)?;
    let mut img = DynamicImage::from_decoder(decoder).context("cannot decode the image")?;
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    let rgb = if img.color().has_alpha() {
        on_white(img.to_rgba8().as_raw())
    } else {
        img.into_rgb8().into_raw()
    };
    Ok((w, h, rgb))
}

/// RGBA composited on white with Pillow's `paste(image, mask=alpha)` arithmetic (`Paste.c`
/// `paste_mask_L`: `BLEND` with `DIV255`), as vLLM's `rgba_to_rgb` does.
fn on_white(rgba: &[u8]) -> Vec<u8> {
    let div255 = |v: u32| {
        let t = v + 128;
        ((t >> 8) + t) >> 8
    };
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.chunks_exact(4) {
        let a = u32::from(px[3]);
        for &c in &px[..3] {
            out.push(div255(255 * (255 - a) + u32::from(c) * a) as u8);
        }
    }
    out
}

/// `ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))` with the default BICUBIC method and
/// centring: the padded RGB image, `best_w × best_h × 3` bytes.
pub fn pad(rgb: &[u8], w: usize, h: usize, plan: &ImagePlan) -> Result<Vec<u8>> {
    let (bw, bh) = (plan.best_w, plan.best_h);
    // `contain`: the ratios compared as Python floats, the new side rounded half to even.
    let (im_ratio, dest_ratio) = (w as f64 / h as f64, bw as f64 / bh as f64);
    let (mut tw, mut th) = (bw, bh);
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            th = (h as f64 / w as f64 * bw as f64).round_ties_even() as usize;
        } else {
            tw = (w as f64 / h as f64 * bh as f64).round_ties_even() as usize;
        }
    }
    if tw == 0 || th == 0 {
        bail!("the image is too narrow to resize to {bw}x{bh} ({w}x{h})");
    }
    let resized = if (tw, th) == (w, h) { rgb.to_vec() } else { resize_bicubic(rgb, w, h, tw, th) };
    if (tw, th) == (bw, bh) {
        return Ok(resized);
    }
    // Centred: `round(gap * 0.5)`, Python's round (half to even).
    let centre = |gap: usize| (gap as f64 * 0.5).round_ties_even() as usize;
    let (x0, y0) = if tw != bw { (centre(bw - tw), 0) } else { (0, centre(bh - th)) };
    let mut out = vec![GREY; bw * bh * 3];
    for y in 0..th {
        let dst = ((y0 + y) * bw + x0) * 3;
        out[dst..dst + tw * 3].copy_from_slice(&resized[y * tw * 3..(y + 1) * tw * 3]);
    }
    Ok(out)
}

/// Pillow's `PRECISION_BITS` (`Resample.c`): 32 - 8 - 2.
const PRECISION_BITS: u32 = 22;

/// Pillow's bicubic kernel (`bicubic_filter`, a = -0.5).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Pillow's `precompute_coeffs` + `normalize_coeffs_8bpc` for a box `0..in_size` resampled to
/// `out_size`: per output pixel the first input pixel, the tap count, and `ksize` fixed-point taps.
fn coefficients(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    // `box` is a C float: (in1 - in0) is exact for every size the cap allows.
    let scale = (in_size as f32 - 0.0f32) as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C `(int)` truncates toward zero.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let mut ww = 0.0;
        for (x, kx) in k.iter_mut().enumerate().take(xmax) {
            let w = bicubic(((x + xmin) as f64 - center + 0.5) * ss);
            *kx = w;
            ww += w;
        }
        for (x, kx) in k.iter().enumerate().take(xmax) {
            let v = if ww != 0.0 { kx / ww } else { *kx };
            let scaled = v * f64::from(1u32 << PRECISION_BITS);
            kk[xx * ksize + x] = if v < 0.0 { (-0.5 + scaled) as i32 } else { (0.5 + scaled) as i32 };
        }
        bounds.push((xmin, xmax));
    }
    (ksize, bounds, kk)
}

/// Pillow's `clip8`: the accumulator shifted down (floor) and clamped to 0..=255.
fn clip8(ss: i64) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Pillow's `ImagingResample` with the BICUBIC filter on an 8-bit RGB image (`ImagingResampleInner`):
/// a horizontal pass over the input rows the vertical pass reads, then the vertical pass; a pass
/// whose size does not change is skipped.
pub fn resize_bicubic(rgb: &[u8], w: usize, h: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    let (ksize_h, bounds_h, kk_h) = coefficients(w, out_w);
    let (ksize_v, mut bounds_v, kk_v) = coefficients(h, out_h);
    let first = bounds_v[0].0;
    let last = bounds_v[out_h - 1].0 + bounds_v[out_h - 1].1;
    let half = 1i64 << (PRECISION_BITS - 1);
    let (src, src_w) = if out_w != w {
        for b in &mut bounds_v {
            b.0 -= first;
        }
        let rows = last - first;
        let mut tmp = vec![0u8; out_w * rows * 3];
        for y in 0..rows {
            let row = &rgb[(y + first) * w * 3..(y + first + 1) * w * 3];
            for (xx, &(xmin, xmax)) in bounds_h.iter().enumerate() {
                let k = &kk_h[xx * ksize_h..xx * ksize_h + xmax];
                let mut ss = [half; 3];
                for (x, &kx) in k.iter().enumerate() {
                    let px = &row[(x + xmin) * 3..(x + xmin) * 3 + 3];
                    for c in 0..3 {
                        ss[c] += i64::from(px[c]) * i64::from(kx);
                    }
                }
                let dst = (y * out_w + xx) * 3;
                for c in 0..3 {
                    tmp[dst + c] = clip8(ss[c]);
                }
            }
        }
        (tmp, out_w)
    } else {
        (rgb.to_vec(), w)
    };
    if out_h == h {
        // Only the horizontal pass (the rows are the input's).
        return src;
    }
    let mut out = vec![0u8; src_w * out_h * 3];
    for (yy, &(ymin, ymax)) in bounds_v.iter().enumerate() {
        let k = &kk_v[yy * ksize_v..yy * ksize_v + ymax];
        for xx in 0..src_w {
            let mut ss = [half; 3];
            for (y, &ky) in k.iter().enumerate() {
                let px = &src[((y + ymin) * src_w + xx) * 3..((y + ymin) * src_w + xx) * 3 + 3];
                for c in 0..3 {
                    ss[c] += i64::from(px[c]) * i64::from(ky);
                }
            }
            let dst = (yy * src_w + xx) * 3;
            for c in 0..3 {
                out[dst + c] = clip8(ss[c]);
            }
        }
    }
    out
}

/// BF16 bit patterns of `(x / 255 - 0.5) / 0.5` for every 8-bit value, computed as the reference
/// computes them (F32 division and subtraction, then round to nearest even).
pub fn normalised_bf16() -> &'static [u16; 256] {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0u16; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = half::bf16::from_f32(((i as f32 / 255.0) - 0.5) / 0.5).to_bits();
        }
        lut
    })
}

/// The padded RGB image (`best_w × best_h × 3`) as normalised BF16 patches: `plan.patches()` rows of
/// `PATCH_FEATURES`, patches in reading order, each `[c][dy][dx]` (the reference reshape).
pub fn patchify(padded: &[u8], plan: &ImagePlan) -> Vec<u16> {
    let lut = normalised_bf16();
    let bw = plan.best_w;
    let mut out = vec![0u16; plan.patches() * PATCH_FEATURES];
    for (i, patch) in out.chunks_exact_mut(PATCH_FEATURES).enumerate() {
        let (py, px) = (i / plan.n_vit_w, i % plan.n_vit_w);
        for dy in 0..PATCH {
            let row = ((py * PATCH + dy) * bw + px * PATCH) * 3;
            for dx in 0..PATCH {
                for c in 0..3 {
                    patch[c * PATCH * PATCH + dy * PATCH + dx] = lut[padded[row + dx * 3 + c] as usize];
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "decode_tests.rs"]
mod tests;
