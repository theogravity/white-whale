//! Tests of the vision encoder. CPU: the weight layout and its checks, the rotary table, the unfold mapping, the merge
//! row arithmetic, the synthetic-input generator (against `tools/gen_vision_encoder_goldens.py`). GPU (`#[ignore]`,
//! `env -u SHELLOPTS bash tools/test_gpu.sh vision`): the encoder against the reference goldens, the scratch cap and
//! release, streaming determinism, and the merge round trip (no pack needed).
use super::*;
use crate::vision::plan::PATCH;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vision/encoder")
}

fn fake_pack() -> HashMap<String, (String, Vec<usize>)> {
    let mut map = HashMap::new();
    let mut add = |name: String, shape: Vec<usize>| {
        map.insert(name, ("BF16".to_owned(), shape));
    };
    head_tensors().into_iter().for_each(|(n, s)| add(n, s));
    for i in 0..VIT_LAYERS {
        block_tensors(i).into_iter().for_each(|(n, s)| add(n, s));
    }
    aligner_tensors().into_iter().for_each(|(n, s)| add(n, s));
    for name in DELIMITERS {
        add(name.to_owned(), vec![LLM_DIM]);
    }
    map
}

fn layout_of(map: &HashMap<String, (String, Vec<usize>)>) -> Result<Layout> {
    Layout::new(|name| map.get(name).cloned().with_context(|| format!("missing tensor {name}")))
}

#[test]
fn layout_places_every_tensor_and_checks_shapes() -> Result<()> {
    let map = fake_pack();
    // The pack's 266 vision, aligner and delimiter tensors (design note §1).
    assert_eq!(map.len(), 266);
    let l = layout_of(&map)?;
    assert_eq!(l.tensors.len(), 266);
    let data: usize = l.tensors.iter().map(|t| t.2).sum();
    // 926 MiB of BF16 (design note §1), plus at most one alignment gap per tensor.
    assert_eq!((data + (1 << 19)) >> 20, 926);
    assert!(l.total >= data && l.total < data + 266 * ALIGN);
    // Disjoint, in order, aligned.
    for pair in l.tensors.windows(2) {
        assert!(pair[0].1 + pair[0].2 <= pair[1].1);
    }
    assert!(l.tensors.iter().all(|t| t.1 % ALIGN == 0));
    // One contiguous copy per block at a fixed stride, regions covering their tensors.
    let by_name: HashMap<_, _> = l.tensors.iter().map(|(n, at, b)| (n.as_str(), (*at, *b))).collect();
    for i in 0..VIT_LAYERS {
        for (k, (name, _)) in block_tensors(i).iter().enumerate() {
            let (at, bytes) = by_name[name.as_str()];
            assert_eq!(at, l.blocks + i * l.block.bytes + l.block.at[k]);
            assert!(l.block.at[k] + bytes <= l.block.bytes);
        }
    }
    for (k, (name, _)) in head_tensors().iter().enumerate() {
        assert_eq!(by_name[name.as_str()].0, l.head.start + l.head.at[k]);
    }
    for (k, (name, _)) in aligner_tensors().iter().enumerate() {
        assert_eq!(by_name[name.as_str()].0, l.aligner.start + l.aligner.at[k]);
    }
    assert_eq!(l.delimiters[2] + 2 * LLM_DIM, l.total);
    // Two staged blocks stay near the design's 58 MiB.
    assert!(2 * l.block.bytes < 58 << 20);

    let mut wrong = map.clone();
    wrong.get_mut("vision.blocks.7.mlp.w2.weight").unwrap().1 = vec![2816, 1024];
    let error = format!("{:#}", layout_of(&wrong).unwrap_err());
    assert!(error.contains("vision.blocks.7.mlp.w2.weight") && error.contains("shape"), "{error}");
    let mut wrong = map.clone();
    wrong.get_mut("aligner.w1.bias").unwrap().0 = "F32".into();
    let error = format!("{:#}", layout_of(&wrong).unwrap_err());
    assert!(error.contains("aligner.w1.bias") && error.contains("dtype"), "{error}");
    let mut wrong = map;
    wrong.remove("image_newline");
    let error = format!("{:#}", layout_of(&wrong).unwrap_err());
    assert!(error.contains("image_newline"), "{error}");
    Ok(())
}

#[test]
fn rope_table_follows_the_formula_and_the_reference() -> Result<()> {
    let (n_h, n_w) = (11, 17);
    let table = rope_table(n_h, n_w);
    let n = n_h * n_w;
    assert_eq!(table.len(), 2 * n * 32);
    // The same F32 angles, cos and sin in F64.
    for p in 0..n {
        for j in 0..32 {
            let inv = 1.0f32 / 10000f32.powf((2 * (j % 16)) as f32 / 32.);
            let pos = if j < 16 { p / n_w } else { p % n_w } as f32;
            let angle = f64::from(pos * inv);
            assert!((f64::from(table[p * 32 + j]) - angle.cos()).abs() < 1e-6, "cos p={p} j={j}");
            assert!((f64::from(table[(n + p) * 32 + j]) - angle.sin()).abs() < 1e-6, "sin p={p} j={j}");
        }
    }
    // Values the reference `get_vision_cos_sin(11, 17, 32, 10000)` printed (tools/gen_vision_encoder_goldens.py).
    let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(fixtures().join("rope.json"))?)?;
    assert_eq!((reference["n_h"].as_u64(), reference["n_w"].as_u64()), (Some(11), Some(17)));
    let samples = reference["samples"].as_array().context("samples")?;
    assert!(samples.len() >= 40);
    for s in samples {
        let (p, j) = (s["pos"].as_u64().unwrap() as usize, s["j"].as_u64().unwrap() as usize);
        let (c, si) = (s["cos"].as_f64().unwrap(), s["sin"].as_f64().unwrap());
        assert!((f64::from(table[p * 32 + j]) - c).abs() < 1e-6, "cos p={p} j={j}: {} vs {c}", table[p * 32 + j]);
        assert!((f64::from(table[(n + p) * 32 + j]) - si).abs() < 1e-6, "sin p={p} j={j}");
    }
    Ok(())
}

#[test]
fn unfold_mapping_matches_a_padded_unfold() {
    for (n_h, n_w) in [(2usize, 3usize), (8, 8), (11, 17), (39, 39), (92, 91)] {
        let (llm_h, llm_w) = (n_h.div_ceil(3), n_w.div_ceil(3));
        // `F.unfold(pad(x), 3, stride=3)`: output column L = by * llm_w + bx, row c * 9 + ky * 3 + kx.
        let mut seen = vec![0u8; n_h * n_w * VIT_DIM];
        for by in 0..llm_h {
            for bx in 0..llm_w {
                let r = by * llm_w + bx;
                let mut f = 0;
                for c in 0..VIT_DIM {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (y, x) = (by * 3 + ky, bx * 3 + kx);
                            let expected = (y < n_h && x < n_w).then_some((y * n_w + x, c));
                            assert_eq!(unfold_source(r, f, n_h, n_w, llm_w), expected, "{n_h}x{n_w} r={r} f={f}");
                            if let Some((patch, c)) = expected {
                                seen[patch * VIT_DIM + c] += 1;
                            }
                            f += 1;
                        }
                    }
                }
                assert_eq!(f, 9 * VIT_DIM);
            }
        }
        assert!(seen.iter().all(|&s| s == 1), "{n_h}x{n_w}: every patch feature exactly once");
    }
}

fn plan_for(n_llm_h: usize, n_llm_w: usize) -> ImagePlan {
    ImagePlan {
        best_w: 3 * n_llm_w * PATCH,
        best_h: 3 * n_llm_h * PATCH,
        n_vit_h: 3 * n_llm_h,
        n_vit_w: 3 * n_llm_w,
        n_llm_h,
        n_llm_w,
    }
}

#[test]
fn overlap_covers_straddling_chunks() {
    assert_eq!(overlap(0, 16, 20, 5), None);
    assert_eq!(overlap(30, 16, 20, 5), None);
    assert_eq!(overlap(25, 16, 20, 5), None);
    assert_eq!(overlap(0, 16, 10, 17), Some(Overlap { chunk_row: 10, span_pos: 0, count: 6 }));
    assert_eq!(overlap(16, 16, 10, 17), Some(Overlap { chunk_row: 0, span_pos: 6, count: 11 }));
    assert_eq!(overlap(12, 4, 10, 17), Some(Overlap { chunk_row: 0, span_pos: 2, count: 4 }));
    assert_eq!(overlap(0, 100, 10, 17), Some(Overlap { chunk_row: 10, span_pos: 0, count: 17 }));
    assert_eq!(overlap(5, 0, 0, 17), None);
}

#[test]
fn merge_rows_follow_the_span_layout_across_chunks() {
    for (h, w) in [(1, 1), (3, 4), (13, 13), (31, 31), (1, 340)] {
        let plan = plan_for(h, w);
        let tokens = plan.tokens();
        let mut next_image = 0;
        for (i, expected) in (0..tokens).map(|i| (i, plan.slot(i))) {
            let (slot, row) = merge_source(&plan, i);
            assert_eq!(slot, expected, "{h}x{w} position {i}");
            if slot == SlotType::Image {
                assert_eq!(row, Some(next_image));
                next_image += 1;
            } else {
                assert_eq!(row, None);
            }
        }
        assert_eq!(next_image, plan.image_rows());
        // Every chunking of a prompt with the span at 37 visits each span position exactly once.
        for chunk in [1, 7, 64, 1000, 12288] {
            let mut visited = vec![0; tokens];
            let mut pos = 0;
            while pos < 37 + tokens + chunk {
                if let Some(o) = overlap(pos, chunk, 37, tokens) {
                    assert!(o.chunk_row + o.count <= chunk);
                    assert_eq!(pos + o.chunk_row, 37 + o.span_pos);
                    visited[o.span_pos..o.span_pos + o.count].iter_mut().for_each(|v| *v += 1);
                }
                pos += chunk;
            }
            assert!(visited.iter().all(|&v| v == 1), "{h}x{w} chunk {chunk}");
        }
    }
}

/// The goldens generator's synthetic pixels (`synthetic_pixels` in tools/gen_vision_encoder_goldens.py: integer
/// math only), normalised and cut into patches like the reference `load_image`: BF16 bits, rows in reading order,
/// each `[c][dy][dx]`.
pub(crate) fn synthetic_patches(n_vit_h: usize, n_vit_w: usize, seed: u64) -> Vec<u16> {
    let (h, w) = (n_vit_h * PATCH, n_vit_w * PATCH);
    let mut state = (seed.wrapping_mul(2654435761).wrapping_add(1) & 0xFFFF_FFFF) as u32;
    let mut pixels = vec![0u8; h * w * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let noise = (state >> 24) & 63;
                let board = if (x / 37 + y / 23) % 2 == 1 { 64 } else { 0 };
                pixels[(y * w + x) * 3 + c] = ((x * 3 + y * 5 + c * 85 + board + noise as usize) % 256) as u8;
            }
        }
    }
    let mut out = Vec::with_capacity(n_vit_h * n_vit_w * PATCH_FEATURES);
    for py in 0..n_vit_h {
        for px in 0..n_vit_w {
            for c in 0..3 {
                for dy in 0..PATCH {
                    for dx in 0..PATCH {
                        let p = pixels[((py * PATCH + dy) * w + px * PATCH + dx) * 3 + c];
                        let v = (f32::from(p) / 255. - 0.5) / 0.5;
                        out.push(half::bf16::from_f32(v).to_bits());
                    }
                }
            }
        }
    }
    out
}

fn le_bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn read_bf16(path: &std::path::Path) -> Result<Vec<u16>> {
    let bytes = std::fs::read(path).with_context(|| path.display().to_string())?;
    Ok(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
}

/// One golden case: its plan, its input patches and the reference outputs.
struct Golden {
    name: String,
    image: Preprocessed,
    /// Aligner rows as stored (every `stride`-th row).
    out: Vec<u16>,
    stride: usize,
    /// The reference's BF16-vs-F32 noise floor of the aligner output (all rows).
    out_noise: Noise,
    vit: Option<(Vec<u16>, Noise)>,
}

/// `noise` block of a golden: BF16 reference against the same modules in F32.
#[derive(Clone, Copy, Debug)]
struct Noise {
    mean_abs: f64,
    mean_cos: f64,
    min_cos: f64,
}

fn noise(block: &serde_json::Value) -> Result<Noise> {
    let f = |k: &str| block["noise"][k].as_f64().with_context(|| format!("noise.{k}"));
    Ok(Noise { mean_abs: f("mean_abs")?, mean_cos: f("mean_cos")?, min_cos: f("min_cos")? })
}

fn goldens() -> Result<Vec<Golden>> {
    let mut names: Vec<_> = std::fs::read_dir(fixtures())?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".json") && n != "rope.json")
        .collect();
    names.sort();
    let mut out = Vec::new();
    for file in names {
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(fixtures().join(&file))?)?;
        let u = |k: &str| meta[k].as_u64().map(|v| v as usize).with_context(|| format!("{file}: {k}"));
        let (n_vit_h, n_vit_w, n_llm_h, n_llm_w) = (u("n_vit_h")?, u("n_vit_w")?, u("n_llm_h")?, u("n_llm_w")?);
        let input = &meta["input"];
        let patches = match input["kind"].as_str() {
            Some("synthetic") => synthetic_patches(n_vit_h, n_vit_w, input["seed"].as_u64().context("seed")?),
            Some("stored") => read_bf16(&fixtures().join(input["file"].as_str().context("file")?))?,
            other => bail!("{file}: input kind {other:?}"),
        };
        ensure!(
            hex(&Sha256::digest(le_bytes(&patches))) == input["sha256"].as_str().unwrap_or_default(),
            "{file}: the input patches differ from the generator's"
        );
        let output = &meta["output"];
        let stride = output["row_stride"].as_u64().unwrap_or(1) as usize;
        let rows = output["rows"].as_u64().context("rows")? as usize;
        ensure!(rows == n_llm_h * n_llm_w);
        let out_bits = read_bf16(&fixtures().join(output["file"].as_str().context("output file")?))?;
        ensure!(out_bits.len() == rows.div_ceil(stride) * LLM_DIM, "{file}: output size");
        let vit = match meta["vit"]["file"].as_str() {
            Some(f) => Some((read_bf16(&fixtures().join(f))?, noise(&meta["vit"])?)),
            None => None,
        };
        let out_noise = noise(output)?;
        let plan = ImagePlan { best_w: n_vit_w * PATCH, best_h: n_vit_h * PATCH, n_vit_h, n_vit_w, n_llm_h, n_llm_w };
        out.push(Golden {
            name: meta["case"].as_str().unwrap_or(&file).to_owned(),
            image: Preprocessed { plan, patches, digest: [0; 32] },
            out: out_bits,
            stride,
            out_noise,
            vit,
        });
    }
    Ok(out)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn synthetic_inputs_match_the_goldens_generator() -> Result<()> {
    // `goldens` checks every case's input SHA-256 against the generator's (synthetic ones regenerated here).
    let cases = goldens()?;
    assert_eq!(cases.len(), 7);
    for g in &cases {
        validate(&g.image).with_context(|| g.name.clone())?;
    }
    Ok(())
}

#[test]
fn bf16_packing_round_trips() {
    let bits: Vec<u16> = (0..7).map(|i| 0x3f80 + i * 0x1111).collect();
    let packed = pack_bf16(&bits);
    assert_eq!(packed.len(), 4);
    assert_eq!(packed[0].to_bits(), 0x3f80 | (0x3f80 + 0x1111) << 16);
    assert_eq!(unpack_bf16(&packed, bits.len()), bits);
}

#[test]
fn validate_rejects_inconsistent_images() {
    let plan = plan_for(2, 2);
    let ok = Preprocessed { plan, patches: vec![0; 36 * PATCH_FEATURES], digest: [0; 32] };
    assert!(validate(&ok).is_ok());
    let short = Preprocessed { plan, patches: vec![0; 35 * PATCH_FEATURES], digest: [0; 32] };
    assert!(validate(&short).is_err());
    let mut bad = plan;
    bad.n_llm_w = 3;
    assert!(validate(&Preprocessed { plan: bad, patches: vec![0; 36 * PATCH_FEATURES], digest: [0; 32] }).is_err());
    // One row of 4094 aligner rows: 36,846 patches, past the 4096-token maximum (36,837).
    let big = plan_for(1, 4094);
    let err = validate(&Preprocessed { plan: big, patches: vec![0; big.patches() * PATCH_FEATURES], digest: [0; 32] });
    assert!(err.is_err());
}

// ---- GPU ----

fn bf16_value(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Per-row cosine and absolute errors of `actual` rows against `expected` rows (both BF16, `width` wide).
struct Errors {
    min_cosine: f64,
    mean_cosine: f64,
    max_abs: f32,
    mean_abs: f64,
}

fn compare(actual: &[u16], expected: &[u16], width: usize) -> Errors {
    assert_eq!(actual.len(), expected.len());
    let mut e = Errors { min_cosine: 1.0, mean_cosine: 0.0, max_abs: 0.0, mean_abs: 0.0 };
    for (a, b) in actual.chunks(width).zip(expected.chunks(width)) {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (bf16_value(x), bf16_value(y));
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
            e.max_abs = e.max_abs.max((x - y).abs());
            e.mean_abs += f64::from((x - y).abs());
        }
        let cosine = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        e.min_cosine = e.min_cosine.min(cosine);
        e.mean_cosine += cosine;
    }
    e.mean_cosine /= (actual.len() / width) as f64;
    e.mean_abs /= actual.len() as f64;
    e
}

fn open_runtime() -> Result<(Runtime, Encoder)> {
    let pack = PathBuf::from(crate::env::var("WW_TEST_PACK")?);
    let mut rt = Runtime::open(&pack, [0, 1])?;
    rt.layer(0)?;
    let encoder = Encoder::pin(&rt.weights)?;
    Ok((rt, encoder))
}

fn read_rows(rt: &Runtime, dev: &Dev, elements: usize) -> Result<Vec<u16>> {
    Ok(unpack_bf16(&rt.to_host(dev)?, elements))
}

/// Bounds scaled by each case's own noise floor (the BF16 reference against F32, stored by the generator): a
/// 32-block BF16 tower cannot reach a fixed per-row cosine such as 0.999, and low-norm ViT rows of random-pixel
/// inputs make the per-row cosine of the ViT output meaningless (the reference itself drops to 0.25 there).
fn within_noise(e: &Errors, n: &Noise) -> bool {
    e.mean_abs <= 1.5 * n.mean_abs && e.mean_cosine >= n.mean_cos - 0.002
}
/// Sanity floor of the per-row cosine of the aligner output (not applied to the ViT output, see above).
const OUT_MIN_COSINE: f64 = 0.85;

/// The encoder against the reference goldens. First GPU run (2026-12-16, kernels of d4cea022; min cosine, max abs,
/// mean abs against the BF16 reference; aligner output unless "ViT"): corn_544 0.992034 / 0.01465 / 0.000454 (103 ms);
/// grid_11x17 0.989148 / 0.02930 / 0.001248, ViT 0.471146 / 0.03906 / 0.000570; grid_2x3 0.999913 / 0.00391 /
/// 0.000755, ViT 0.999872 / - / 0.000318; grid_39x39 0.981789 / 0.02661 / 0.000809; grid_73x72 0.898021 / 0.05652 /
/// 0.001638; grid_8x8 0.998358 / 0.00977 / 0.001136, ViT 0.986265 / - / 0.000723; grid_92x91 0.995572 / 0.00903 /
/// 0.000459 (211 ms). The reference's own BF16 noise (vs F32) was as large or larger on every case.
#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_encoder_matches_goldens() -> Result<()> {
    let (mut rt, encoder) = open_runtime()?;
    for g in goldens()? {
        let plan = &g.image.plan;
        let started = std::time::Instant::now();
        let out = encoder.encode(&mut rt, &g.image)?;
        let all = read_rows(&rt, &out, plan.image_rows() * LLM_DIM)?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        assert_eq!(encoder.scratch_peak_bytes(), scratch_estimate(plan), "{}: scratch estimate", g.name);
        let sampled: Vec<u16> = all.chunks(LLM_DIM).step_by(g.stride).flatten().copied().collect();
        let e = compare(&sampled, &g.out, LLM_DIM);
        let n = g.out_noise;
        println!(
            "{}: {}x{} patches, {} rows: min cosine {:.6}, mean cosine {:.6}, max abs {:.5}, mean abs {:.6} \
             (reference noise: min cosine {:.6}, mean cosine {:.6}, mean abs {:.6}), scratch peak {:.1} MiB, {ms:.1} ms (with read-back)",
            g.name,
            plan.n_vit_h,
            plan.n_vit_w,
            plan.image_rows(),
            e.min_cosine,
            e.mean_cosine,
            e.max_abs,
            e.mean_abs,
            n.min_cos,
            n.mean_cos,
            n.mean_abs,
            encoder.scratch_peak_bytes() as f64 / (1 << 20) as f64,
        );
        assert!(within_noise(&e, &n), "{}: errors above the reference's noise floor", g.name);
        assert!(e.min_cosine >= OUT_MIN_COSINE, "{}: min cosine {}", g.name, e.min_cosine);
        if let Some((vit, n)) = &g.vit {
            let vit_dev = encoder.encode_vit(&mut rt, &g.image)?;
            let got = read_rows(&rt, &vit_dev, plan.patches() * VIT_DIM)?;
            let e = compare(&got, vit, VIT_DIM);
            println!(
                "{} ViT: min cosine {:.6}, mean cosine {:.6}, max abs {:.5}, mean abs {:.6} (reference noise: min \
                 cosine {:.6}, mean cosine {:.6}, mean abs {:.6})",
                g.name, e.min_cosine, e.mean_cosine, e.max_abs, e.mean_abs, n.min_cos, n.mean_cos, n.mean_abs
            );
            assert!(within_noise(&e, n), "{} ViT: errors above the reference's noise floor", g.name);
        }
    }
    Ok(())
}

fn device_free(device: i32) -> Result<usize> {
    unsafe extern "C" {
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        fn cudaDeviceSynchronize() -> i32;
    }
    let (mut free, mut total) = (0, 0);
    ensure!(unsafe { cudaSetDevice(device) == 0 && cudaDeviceSynchronize() == 0 });
    ensure!(unsafe { cudaMemGetInfo(&mut free, &mut total) } == 0);
    Ok(free)
}

#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_encoder_scratch_stays_under_the_cap_and_is_released() -> Result<()> {
    let (mut rt, encoder) = open_runtime()?;
    let cases = goldens()?;
    let largest = cases.iter().max_by_key(|g| g.image.plan.patches()).unwrap();
    assert!(largest.image.plan.patches() > 8000);
    // Warm once (cuBLAS heuristics, kernel modules), then measure from an empty pool.
    drop(encoder.encode(&mut rt, &largest.image)?);
    rt.trim_pools();
    let before = device_free(rt.device)?;
    let out = encoder.encode(&mut rt, &largest.image)?;
    let peak = encoder.scratch_peak_bytes();
    let held = before.saturating_sub(device_free(rt.device)?);
    drop(out);
    rt.trim_pools();
    let after = device_free(rt.device)?;
    println!(
        "{}: tracked peak {:.1} MiB, pool + output after the encode {:.1} MiB, retained after trim {:.1} MiB",
        largest.name,
        peak as f64 / (1 << 20) as f64,
        held as f64 / (1 << 20) as f64,
        before.saturating_sub(after) as f64 / (1 << 20) as f64
    );
    assert_eq!(peak, scratch_estimate(&largest.image.plan));
    assert!(peak < SCRATCH_TARGET, "scratch peak {peak} bytes");
    // Everything the encode allocated sits in the pool (or is the output) until trimmed: the pool can only hold
    // what was allocated, so `held` bounds the device memory one encode needs.
    assert!(held < 512 << 20, "device memory held after the encode: {held} bytes");
    // Nothing stays allocated outside the runtime's pool (2 MiB pages of slack).
    assert!(before.saturating_sub(after) <= 4 << 20, "retained {} bytes", before - after);
    Ok(())
}

#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_encoder_streaming_is_deterministic_and_isolated() -> Result<()> {
    let (mut rt, encoder) = open_runtime()?;
    let cases = goldens()?;
    let pick = |name: &str| cases.iter().find(|g| g.name == name).unwrap();
    let (a, b) = (pick("grid_39x39"), pick("corn_544"));
    let read = |rt: &mut Runtime, g: &Golden| -> Result<Vec<u16>> {
        let out = encoder.encode(rt, &g.image)?;
        read_rows(rt, &out, g.image.plan.image_rows() * LLM_DIM)
    };
    let a1 = read(&mut rt, a)?;
    let a2 = read(&mut rt, a)?;
    assert!(a1 == a2, "the same image encoded twice differs");
    let b1 = read(&mut rt, b)?;
    assert!(a1 != b1);
    // Back to back without a read-back in between: the staging slots of one encode must not leak into the next.
    let a_dev = encoder.encode(&mut rt, &a.image)?;
    let b_dev = encoder.encode(&mut rt, &b.image)?;
    let small = pick("grid_11x17");
    let s_dev = encoder.encode(&mut rt, &small.image)?;
    assert!(read_rows(&rt, &a_dev, a1.len())? == a1, "first of three back-to-back encodes differs");
    assert!(read_rows(&rt, &b_dev, b1.len())? == b1, "second of three back-to-back encodes differs");
    let s1 = read_rows(&rt, &s_dev, small.image.plan.image_rows() * LLM_DIM)?;
    assert!(read(&mut rt, small)? == s1, "a small image after two large ones differs");
    Ok(())
}

/// Raw device memory without a `Runtime` (the merge test needs no pack).
mod raw {
    use super::*;
    unsafe extern "C" {
        fn ds_alloc_f32(dev: c_int, out: *mut *mut f32, len: usize) -> c_int;
        fn ds_copy_f32(dev: c_int, dst: *mut f32, src: *const f32, len: usize, to_host: c_int) -> c_int;
        fn ds_free(device: c_int, ptr: *mut c_void);
    }
    pub(super) struct Buffer {
        pub device: i32,
        pub ptr: *mut f32,
        pub len: usize,
    }
    impl Buffer {
        pub fn upload(device: i32, data: &[f32]) -> Result<Self> {
            let mut ptr = std::ptr::null_mut();
            ensure!(unsafe { ds_alloc_f32(device, &mut ptr, data.len()) } == 0, "allocation");
            let b = Buffer { device, ptr, len: data.len() };
            ensure!(unsafe { ds_copy_f32(device, ptr, data.as_ptr(), data.len(), 0) } == 0, "upload");
            Ok(b)
        }
        pub fn read(&self) -> Result<Vec<f32>> {
            let mut out = vec![0f32; self.len];
            ensure!(unsafe { ds_copy_f32(self.device, out.as_mut_ptr(), self.ptr, self.len, 1) } == 0, "read-back");
            Ok(out)
        }
    }
    impl Drop for Buffer {
        fn drop(&mut self) {
            unsafe { ds_free(self.device, self.ptr.cast()) };
        }
    }
}

#[test]
#[ignore = "requires WW_TEST_DEVICE (one inference GPU; no pack)"]
fn cuda_vision_merge_round_trips_rows_and_delimiters() -> Result<()> {
    let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
    let delimiters = read_bf16(&fixtures().join("delimiters.bin"))?;
    ensure!(delimiters.len() == 3 * LLM_DIM);
    let plan = plan_for(3, 4);
    let tokens = plan.tokens();
    // Distinct BF16-exact aligner values per (row, feature).
    let aligner: Vec<u16> = (0..plan.image_rows() * LLM_DIM)
        .map(|i| half::bf16::from_f32(((i % 509) as f32 - 254.) / 64. + (i / LLM_DIM) as f32).to_bits())
        .collect();
    let aligner_dev = raw::Buffer::upload(device, &pack_bf16(&aligner))?;
    let delim_dev = raw::Buffer::upload(device, &pack_bf16(&delimiters))?;
    let delim_ptrs: [*const c_void; 3] =
        [0, 1, 2].map(|k| unsafe { delim_dev.ptr.cast::<u16>().add(k * LLM_DIM) }.cast_const().cast());
    let (span_start, chunk_rows) = (10, 16);
    for h_bf16 in [false, true] {
        let mut merged = 0;
        for chunk_pos in [0, 16, 32] {
            // Sentinel streams: every (row, copy, feature) a distinct BF16-exact value.
            let sentinel: Vec<f32> =
                (0..chunk_rows * 4 * LLM_DIM).map(|i| -1000. - (i % 4093) as f32 - (i / 4093) as f32 * 0.5).collect();
            let host: Vec<f32> = if h_bf16 {
                pack_bf16(&sentinel.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect::<Vec<_>>())
            } else {
                sentinel.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect()
            };
            let h = raw::Buffer::upload(device, &host)?;
            let o = merge_raw(device, h.ptr.cast(), h_bf16, chunk_pos, chunk_rows, span_start, &plan,
                              aligner_dev.ptr.cast_const().cast(), delim_ptrs)?;
            let back = h.read()?;
            let values: Vec<f32> = if h_bf16 {
                unpack_bf16(&back, chunk_rows * 4 * LLM_DIM).into_iter().map(bf16_value).collect()
            } else {
                back
            };
            for t in 0..chunk_rows {
                let i = (chunk_pos + t).checked_sub(span_start).filter(|&i| i < tokens);
                for c in 0..4 {
                    for d in 0..LLM_DIM {
                        let at = (t * 4 + c) * LLM_DIM + d;
                        let expected = match i.map(|i| plan.slot(i)) {
                            None => half::bf16::from_f32(sentinel[at]).to_f32(),
                            Some(SlotType::Start) => bf16_value(delimiters[d]),
                            Some(SlotType::End) => bf16_value(delimiters[LLM_DIM + d]),
                            Some(SlotType::NewLine) => bf16_value(delimiters[2 * LLM_DIM + d]),
                            Some(SlotType::Image) => {
                                let k = i.unwrap() - 1;
                                let row = k / (plan.n_llm_w + 1) * plan.n_llm_w + k % (plan.n_llm_w + 1);
                                bf16_value(aligner[row * LLM_DIM + d])
                            }
                        };
                        assert_eq!(values[at], expected, "bf16={h_bf16} chunk {chunk_pos} row {t} copy {c} d {d}");
                    }
                }
            }
            merged += o.map_or(0, |o| o.count);
            // A chunk wholly past the span is untouched (checked above) and reports no overlap.
            assert_eq!(o.is_none(), chunk_pos >= span_start + tokens || chunk_pos + chunk_rows <= span_start);
        }
        assert_eq!(merged, tokens, "the two straddled chunks together carry the whole span");
    }
    Ok(())
}

#[test]
fn scratch_estimate_matches_the_measured_peaks() {
    const MIB: f64 = (1 << 20) as f64;
    let l = Layout::reference();
    // The tracked peaks of the first GPU run (2026-12-16, d4cea022). That encode held one more [n, 1024] BF16 buffer
    // through the blocks (`xn`, since replaced by reusing `qkv` and `att`): its peak was today's + 2048 n bytes.
    for ((h, w), measured) in [((2, 3), 190.4), ((11, 17), 195.4), ((39, 39), 232.9), ((73, 72), 286.1), ((92, 91), 323.3)] {
        let plan = ImagePlan {
            best_w: w * PATCH,
            best_h: h * PATCH,
            n_vit_h: h,
            n_vit_w: w,
            n_llm_h: usize::div_ceil(h, 3),
            n_llm_w: usize::div_ceil(w, 3),
        };
        let n = plan.patches();
        let estimate = scratch_estimate(&plan);
        assert!(l.early_aligner(n), "{h}x{w}: the aligner overlaps the last blocks at 1024 tokens");
        assert_eq!(estimate, l.vit_scratch(n) + l.aligner.bytes, "{h}x{w}: the blocks phase is the peak");
        let then = (estimate + 2048 * n) as f64 / MIB;
        assert!((then - measured).abs() < 0.05, "{h}x{w}: {then:.2} MiB vs {measured} MiB measured");
    }
    // The largest grids at the 4096-token budget: the aligner is staged after the ViT, and every peak stays under
    // the 1024-token target.
    for (llm_h, llm_w, expected_mib) in [(1, 4093, 451.9), (2047, 1, 407.6), (63, 63, 440.7)] {
        let plan = plan_for(llm_h, llm_w);
        let estimate = scratch_estimate(&plan);
        assert!(estimate < SCRATCH_TARGET);
        assert!((estimate as f64 / MIB - expected_mib).abs() < 0.05, "{llm_h}x{llm_w}: {}", estimate as f64 / MIB);
    }
    assert!(!l.early_aligner(36_837) && l.early_aligner(18_423));
}

/// Encode a synthetic image of the largest 4096-token grids (no goldens): it completes, two runs are bit-identical,
/// the tracked peak equals [`scratch_estimate`], and the output is finite. Prints the peak and the time.
#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_encoder_large_grids_smoke() -> Result<()> {
    let (mut rt, encoder) = open_runtime()?;
    for (llm_h, llm_w, seed) in [(1, 4093, 11), (63, 63, 12)] {
        let plan = plan_for(llm_h, llm_w);
        let image = Preprocessed { plan, patches: synthetic_patches(plan.n_vit_h, plan.n_vit_w, seed), digest: [0; 32] };
        let mut runs = Vec::new();
        for _ in 0..2 {
            let started = std::time::Instant::now();
            let out = encoder.encode(&mut rt, &image)?;
            let bits = read_rows(&rt, &out, plan.image_rows() * LLM_DIM)?;
            println!(
                "{}x{} patches ({} aligner rows): scratch peak {:.1} MiB (estimate {:.1}), {:.0} ms (with read-back)",
                plan.n_vit_h,
                plan.n_vit_w,
                plan.image_rows(),
                encoder.scratch_peak_bytes() as f64 / (1 << 20) as f64,
                scratch_estimate(&plan) as f64 / (1 << 20) as f64,
                started.elapsed().as_secs_f64() * 1e3
            );
            assert_eq!(encoder.scratch_peak_bytes(), scratch_estimate(&plan));
            assert!(bits.iter().all(|&b| bf16_value(b).is_finite()), "non-finite output");
            runs.push(bits);
        }
        assert!(runs[0] == runs[1], "{}x{}: two encodes differ", plan.n_vit_h, plan.n_vit_w);
    }
    Ok(())
}
