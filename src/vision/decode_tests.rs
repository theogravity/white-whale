//! `decode` against the reference goldens (tests/fixtures/vision/patches.json, written by
//! tools/gen_vision_goldens.py from the vLLM stack's image load and the pack's `load_image`).

use super::*;
use crate::vision::plan::plan;
use serde_json::Value;

fn fixture(path: &str) -> Vec<u8> {
    let full = format!("{}/tests/fixtures/vision/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&full).unwrap_or_else(|e| panic!("{full}: {e}"))
}

fn golden() -> Value {
    serde_json::from_slice(&fixture("patches.json")).unwrap()
}

fn golden_plan(case: &Value) -> ImagePlan {
    let n = |k: &str| case["plan"][k].as_u64().unwrap() as usize;
    ImagePlan {
        best_w: n("best_w"),
        best_h: n("best_h"),
        n_vit_h: n("n_vit_h"),
        n_vit_w: n("n_vit_w"),
        n_llm_h: n("n_llm_h"),
        n_llm_w: n("n_llm_w"),
    }
}

/// The reference's padded 8-bit image (the golden PNG, decoded losslessly).
fn golden_pixels(case: &Value) -> Vec<u8> {
    let png = fixture(case["pixels"].as_str().unwrap());
    image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap().into_rgb8().into_raw()
}

fn sha256_le(bits: &[u16]) -> String {
    let mut h = Sha256::new();
    for b in bits {
        h.update(b.to_le_bytes());
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn the_bf16_table_is_the_references() {
    let want: Vec<u16> = serde_json::from_value(golden()["bf16_lut"].clone()).unwrap();
    assert_eq!(normalised_bf16().as_slice(), want.as_slice());
}

/// Normalise and patchify are bit-exact: the reference's padded image gives the reference's patch
/// tensor (its SHA-256), for every golden.
#[test]
fn patchify_reproduces_the_reference_patch_tensor() {
    for case in golden()["cases"].as_array().unwrap() {
        let plan = golden_plan(case);
        let pixels = golden_pixels(case);
        assert_eq!(pixels.len(), plan.best_w * plan.best_h * 3, "{}", case["name"]);
        assert_eq!(sha256_le(&patchify(&pixels, &plan)), case["patches_sha256"].as_str().unwrap(), "{}", case["name"]);
    }
}

/// Per-image agreement with the reference, in normalised units (`(x / 255 - 0.5) / 0.5`, so one
/// 8-bit level is 2/255): (max abs error, mean abs error, fraction within 2 levels).
fn errors(got: &[u8], want: &[u8]) -> (f64, f64, f64) {
    let lut = normalised_bf16();
    let value = |p: u8| f64::from(half::bf16::from_bits(lut[p as usize]).to_f32());
    let (mut max, mut sum, mut close) = (0f64, 0f64, 0usize);
    for (&g, &w) in got.iter().zip(want) {
        let e = (value(g) - value(w)).abs();
        max = max.max(e);
        sum += e;
        close += usize::from(g.abs_diff(w) <= 2);
    }
    (max, sum / got.len() as f64, close as f64 / got.len() as f64)
}

/// Measured on 2026-12-16 (image 0.25.10 with zune-jpeg 0.5.17 and image-webp 0.2.5; the goldens
/// from Pillow 12.3.0 in the vLLM image): every golden is bit-exact, max abs error 0, mean 0, all
/// elements within 2/255 levels, JPEG (`carrots`, `corn`, `exif_rotated_jpeg`) and lossy WebP
/// included. The resampler, the alpha composite, the pad and the normalisation are Pillow's integer
/// arithmetic, so lossless inputs must stay exact. The lossy decoders (IDCT, chroma upsampling) may
/// differ from libjpeg-turbo / libwebp on other files; their bound is two 8-bit levels at most and a
/// mean below 0.001, a margin over the measured 0.
fn tolerance(name: &str) -> (f64, f64) {
    match name {
        // (max abs, mean abs)
        "carrots" | "corn" | "exif_rotated_jpeg" | "lossy_webp" => (2.0 * 2.0 / 255.0, 1e-3),
        _ => (0.0, 0.0),
    }
}

#[test]
fn preprocessing_matches_the_reference_goldens() {
    let mut report = vec![];
    for case in golden()["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let bytes = fixture(case["input"].as_str().unwrap());
        let (w, h) = (case["width"].as_u64().unwrap() as u32, case["height"].as_u64().unwrap() as u32);
        assert_eq!(dimensions(&bytes, DEFAULT_MAX_PIXELS).unwrap(), (w, h), "{name}: header size");
        let out = preprocess(&bytes, DEFAULT_MAX_PIXELS).unwrap();
        let plan = golden_plan(case);
        assert_eq!(out.plan, plan, "{name}");
        assert_eq!(out.digest, <[u8; 32]>::from(Sha256::digest(&bytes)), "{name}");
        let (dw, dh, rgb) = decode_rgb(&bytes, DEFAULT_MAX_PIXELS).unwrap();
        assert_eq!((dw, dh), (w, h), "{name}");
        let mine = pad(&rgb, w as usize, h as usize, &plan).unwrap();
        assert_eq!(out.patches, patchify(&mine, &plan), "{name}");
        let (max, mean, close) = errors(&mine, &golden_pixels(case));
        report.push(format!("{name}: max {max:.5} mean {mean:.6} within-2-levels {close:.6}"));
        let (max_tol, mean_tol) = tolerance(name);
        assert!(max <= max_tol && mean <= mean_tol, "{name}: max {max} mean {mean} over ({max_tol}, {mean_tol})");
    }
    eprintln!("{}", report.join("\n"));
}

/// The 1×1 and solid-colour images resize and pad exactly: every pixel is the colour or the grey pad.
#[test]
fn one_pixel_and_solid_colour_are_exact() {
    for (name, colour) in [("one_pixel.png", [200u8, 30, 90]), ("solid.png", [12, 200, 99])] {
        let out = decode_rgb(&fixture(&format!("inputs/{name}")), DEFAULT_MAX_PIXELS).unwrap();
        let plan = plan(out.0, out.1).unwrap();
        let padded = pad(&out.2, out.0 as usize, out.1 as usize, &plan).unwrap();
        assert!(padded.chunks_exact(3).all(|p| p == colour || p == [GREY; 3]), "{name}");
        assert!(padded.chunks_exact(3).any(|p| p == colour), "{name}");
    }
}

#[test]
fn the_pixel_cap_applies_before_decoding() {
    let bytes = fixture("inputs/wide_10000x10.png");
    assert_eq!(dimensions(&bytes, 100_000).unwrap(), (10000, 10));
    let err = format!("{:#}", preprocess(&bytes, 99_999).err().unwrap());
    assert!(err.contains("100000 pixels") && err.contains("WW_IMAGE_MAX_PIXELS"), "{err}");
    let err = format!("{:#}", dimensions(&bytes, 99_999).err().unwrap());
    assert!(err.contains("WW_IMAGE_MAX_PIXELS"), "{err}");
}

#[test]
fn unknown_and_broken_bytes_are_refused() {
    let err = format!("{:#}", preprocess(b"not an image at all", DEFAULT_MAX_PIXELS).err().unwrap());
    assert!(err.contains("unrecognised image format"), "{err}");
    let mut png = fixture("inputs/rgba_partial.png");
    png.truncate(60);
    assert!(preprocess(&png, DEFAULT_MAX_PIXELS).is_err());
}

/// Pillow's `paste` with an alpha mask on white: opaque keeps the colour, clear gives white, and the
/// rounding of `DIV255` in between.
#[test]
fn alpha_composites_on_white_with_pillows_rounding() {
    assert_eq!(on_white(&[10, 20, 30, 255, 10, 20, 30, 0, 0, 100, 200, 128]), [10, 20, 30, 255, 255, 255, 127, 177, 227]);
}
