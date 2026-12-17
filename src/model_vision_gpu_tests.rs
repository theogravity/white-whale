//! GPU tests of the image model path (docs/notes/vision-design-2026-12-16.md §8, phase V3). All need the model pack
//! and both inference GPUs:
//!
//! ```sh
//! env -u SHELLOPTS bash tools/test_gpu.sh vision -- --nocapture
//! ```
//!
//! `tools/test_gpu.sh`'s environment routes prompt chunks on the host router (512-row chunks, no TP2). The GPU router
//! and TP2 paths: export the production flags first (the chunk then stays 512 rows, the test opens it so):
//!
//! ```sh
//! set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
//! env -u SHELLOPTS bash tools/test_gpu.sh cuda_vision_ -- --nocapture
//! ```
use super::super::{residual, Model};
use crate::{
    prefix::PrefixCache,
    runtime::Dev,
    vision::{
        intake::{self, stats, ImageSpan, Policy},
        plan::IMAGE_TOKEN_ID,
        session::SessionImages,
    },
};
use anyhow::{ensure, Context, Result};
use base64::Engine as _;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// Prompt chunk rows: 512 is the largest every configuration opens (larger needs TP2 dense); the two-image prompt
/// then spans several chunks and both images straddle chunk boundaries.
const CHUNK: usize = 512;
const CONTEXT: usize = 8192;

fn pack() -> Result<PathBuf> {
    Ok(PathBuf::from(crate::env::var("WW_TEST_PACK").context("set WW_TEST_PACK")?))
}

fn open() -> Result<(Model, Tokenizer, PathBuf)> {
    let pack = pack()?;
    let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    let model = Model::open(&pack, &tok, [0, 1], CONTEXT, CHUNK)?;
    ensure!(model.vision.is_some(), "the vision encoder is not pinned (unset WW_VISION or set it to 1)");
    Ok((model, tok, pack))
}

/// A fresh RAM prefix tier: the next admission restores nothing an earlier test stored.
fn fresh_prefix(model: &mut Model, pack: &Path) -> Result<()> {
    let fresh = PrefixCache::new(pack, CHUNK, CONTEXT)?;
    drop(std::mem::replace(&mut model.prefix, fresh));
    Ok(())
}

/// The pack's two-image prompt (`encoding/tests/test_input_5.json`: carrots, then corn, Chinese text around them),
/// its images inline as data URLs, plus `tail` as a last text block. Rendered, intaken and expanded as `prepare`
/// does: the ids with each image's span, and the spans.
fn two_image_prompt(pack: &Path, tok: &Tokenizer, tail: &str) -> Result<(Vec<u32>, Vec<ImageSpan>)> {
    let mut req: Value =
        serde_json::from_str(&std::fs::read_to_string(pack.join("encoding/tests/test_input_5.json"))?)?;
    let content = req["messages"][1]["content"].as_array_mut().context("the fixture's user content")?;
    for block in content.iter_mut().filter(|b| b["type"] == "image_url") {
        let rel = block["image_url"]["url"].as_str().context("image url")?.to_owned();
        let bytes = std::fs::read(pack.join("inference").join(&rel))?;
        block["image_url"]["url"] =
            json!(format!("data:image/jpeg;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)));
    }
    if !tail.is_empty() {
        content.push(json!({"type": "text", "text": tail}));
    }
    let (prompt, ..) = crate::chat::render_seeded(
        &req,
        crate::chat::ThinkingDefault::On,
        crate::think_style::Style::None,
        true,
    )?;
    let intaken = intake::intake(prompt.images(), prompt.image_paths(), &Policy::default(), false, "messages")?
        .into_iter()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut plain = tok.clone();
    plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
    let ids = prompt.encode_with(tok, &plain, None, crate::chat::TextEncoder::Hf)?;
    let (ids, spans) = intake::expand(ids, &intaken)?;
    ensure!(spans.len() == 2, "expected two image spans");
    Ok((ids, spans))
}

/// Run one request to its end; returns the generated tokens and the session's position after the prompt's
/// admission (the rows the prefix restore covered).
fn run(model: &mut Model, ids: Vec<u32>, spans: Vec<ImageSpan>, limit: usize) -> Result<(Vec<u32>, usize)> {
    let mut session = model.start_request_images(ids, spans, limit, 0., None)?;
    let restored = session.pos;
    let mut tokens = Vec::new();
    while !session.finished {
        let was_prefill = session.is_prefill();
        tokens.extend(model.step_batch(&mut [&mut session]).pop().context("a step result")??.tokens);
        if was_prefill && !session.is_prefill() {
            crate::moe::route_capture::arm(None);
        }
    }
    Ok((tokens, restored))
}

/// The captured layer's routes against the host router on the same logits, with `bias_vl` on the image rows
/// (`ids` are the prompt rows the calls covered, in order). Returns (rows, rows whose expert set differs from the
/// reference, image rows whose plain-bias expert set differs from the captured one).
fn check_routes(model: &Model, layer: usize, ids: &[u32]) -> Result<(usize, usize, usize)> {
    let calls = crate::moe::route_capture::take();
    let rows: usize = calls.iter().map(|c| c.batch).sum();
    ensure!(rows == ids.len(), "captured {rows} rows of layer {layer} for a prompt of {}", ids.len());
    let base = format!("layers.{layer}.ffn.gate");
    let bias = model.rt.weights.vector(&format!("{base}.bias"))?;
    let bias_vl = model.rt.weights.vector(&format!("{base}.bias_vl"))?;
    let sets = |routes: &[(usize, usize, f32)], batch: usize| {
        let mut out = vec![Vec::new(); batch];
        for &(t, e, _) in routes {
            out[t].push(e);
        }
        out.iter_mut().for_each(|s| s.sort_unstable());
        out
    };
    let (mut differ, mut vl_effect, mut at) = (0, 0, 0);
    for call in &calls {
        let rows = &ids[at..at + call.batch];
        let mask: Vec<u8> = rows.iter().map(|&t| u8::from(t == IMAGE_TOKEN_ID)).collect();
        let got = sets(&call.routes, call.batch);
        let want = sets(&crate::moe::host_routes(&call.logits, &bias, Some((&bias_vl, &mask)), call.batch)?, call.batch);
        let plain = sets(&crate::moe::host_routes(&call.logits, &bias, None, call.batch)?, call.batch);
        for r in 0..call.batch {
            differ += usize::from(got[r] != want[r]);
            vl_effect += usize::from(mask[r] == 1 && plain[r] != got[r]);
            if mask[r] == 0 {
                ensure!(plain[r] == want[r], "row {}: a text row's reference changed with the mask", at + r);
            }
        }
        at += call.batch;
    }
    Ok((rows, differ, vl_effect))
}

/// The pack's two-image prompt end to end: it finishes, the answer names carrots and corn (loose: Chinese or
/// English), each image is encoded once although both straddle chunk boundaries, and layer 3 routes the image rows
/// with `bias_vl`: the captured routes equal the host reference with `bias_vl` (the GPU router may differ on float
/// ties: at most 0.5 % of rows), and differ from the plain-bias routes on image rows.
#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_two_image_prompt_end_to_end() -> Result<()> {
    let (mut model, tok, pack) = open()?;
    fresh_prefix(&mut model, &pack)?;
    let (ids, spans) = two_image_prompt(&pack, &tok, "")?;
    let image_rows = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    eprintln!(
        "two-image prompt: {} tokens, spans {:?}",
        ids.len(),
        spans.iter().map(|s| (s.start, s.len, s.plan.n_llm_h, s.plan.n_llm_w)).collect::<Vec<_>>()
    );
    let before = stats::stats(true, false);
    crate::moe::route_capture::arm(Some(3));
    let started = std::time::Instant::now();
    let (tokens, restored) = run(&mut model, ids.clone(), spans, 768)?;
    crate::moe::route_capture::arm(None);
    ensure!(restored == 0, "the prompt restored {restored} rows from a prefix tier");
    let after = stats::stats(true, false);
    let text = tok.decode(&tokens, false).map_err(|e| anyhow::anyhow!("{e}"))?;
    eprintln!(
        "{} tokens in {:.1} s, encodes {} ({:.1} ms, {} rows):\n{text}",
        tokens.len(),
        started.elapsed().as_secs_f64(),
        after.encodes - before.encodes,
        after.encode_ms_total - before.encode_ms_total,
        after.encode_rows - before.encode_rows
    );
    ensure!(after.encodes - before.encodes == 2, "each image is encoded exactly once");
    let lower = text.to_lowercase();
    ensure!(lower.contains("胡萝卜") || lower.contains("carrot"), "the answer does not mention carrots");
    ensure!(lower.contains("玉米") || lower.contains("corn"), "the answer does not mention corn");
    let (rows, differ, vl_effect) = check_routes(&model, 3, &ids)?;
    eprintln!("layer 3: {rows} rows, {differ} differ from the bias_vl reference, {vl_effect} of {image_rows} image rows route differently with bias");
    ensure!(differ * 200 <= rows, "{differ} of {rows} rows differ from the bias_vl reference");
    ensure!(vl_effect > 0, "bias_vl changed no image row's experts");
    Ok(())
}

/// An image span cut by chunk boundaries merges exactly as in one piece: the residual streams after the embedding
/// and merge of the whole prompt equal those of the prompt cut into pieces at boundaries inside both spans (at a
/// START, inside the IMAGE rows, at a NEWLINE and right before the END). The real prefill at 512-row chunks (both
/// spans straddle) encodes each image once.
#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_straddling_span_merges_like_one_chunk() -> Result<()> {
    let (mut model, tok, pack) = open()?;
    fresh_prefix(&mut model, &pack)?;
    let (ids, spans) = two_image_prompt(&pack, &tok, "")?;
    let straddles = spans.iter().filter(|s| s.start / CHUNK != (s.start + s.len - 1) / CHUNK).count();
    let before = stats::stats(true, false).encodes;
    run(&mut model, ids.clone(), spans.clone(), 2)?;
    ensure!(stats::stats(true, false).encodes - before == 2, "each image is encoded exactly once");
    eprintln!("{straddles} of 2 spans straddle a {CHUNK}-row chunk boundary in the prefill");

    let encoder = model.vision.clone().context("encoder")?;
    model.rt.target_prefill = true;
    model.rt.layer(0)?;
    let mut images: SessionImages<Dev> = SessionImages::new(spans.clone(), 0);
    for (i, span) in spans.iter().enumerate() {
        let rows = encoder.encode(&mut model.rt, span.source.preprocessed()?)?;
        images.set_encoded(i, rows);
    }
    let embed = |model: &mut Model, from: usize, to: usize| -> Result<Vec<f32>> {
        let mut h = residual::embed(&mut model.rt, &ids[from..to])?;
        if let Some(chunk) = images.chunk(from, to - from) {
            model.merge_chunk_images(&mut h, from, to - from, &chunk)?;
        }
        model.rt.to_host(&h)
    };
    let whole = embed(&mut model, 0, ids.len())?;
    let (a, b) = (&spans[0], &spans[1]);
    let w = a.plan.n_llm_w;
    let mut cuts = vec![a.start + 1, a.start + 1 + w / 2, a.start + 1 + w, b.start, b.start + b.len - 1];
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces = Vec::new();
    let mut from = 0;
    for to in cuts.into_iter().chain([ids.len()]) {
        pieces.extend(embed(&mut model, from, to)?);
        from = to;
    }
    let bare = residual::embed(&mut model.rt, &ids)?;
    let bare = model.rt.to_host(&bare)?;
    model.rt.target_prefill = false;
    ensure!(whole.len() == pieces.len(), "stream sizes differ");
    ensure!(whole != bare, "the merge changed no row");
    let row = whole.len() / ids.len();
    let differ: Vec<usize> = (0..ids.len()).filter(|&r| whole[r * row..(r + 1) * row] != pieces[r * row..(r + 1) * row]).collect();
    ensure!(differ.is_empty(), "rows differ between one piece and the cut prompt: {:?}", &differ[..differ.len().min(16)]);
    Ok(())
}

/// A second identical request restores the image rows from the prefix tier: no pixel decode, no encode, both spans
/// counted as restored. A long text after the images puts a store point past the last span.
#[test]
#[ignore = "requires WW_TEST_PACK, a RAM prefix tier (tools/test_gpu.sh: WW_PREFIX_RAM_MIB=1024) and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_restored_spans_need_no_encode() -> Result<()> {
    let (mut model, tok, pack) = open()?;
    fresh_prefix(&mut model, &pack)?;
    ensure!(model.prefix.enabled(), "the prefix tier is off (set WW_PREFIX_RAM_MIB)");
    let tail = "请用三句话回答，并说明理由。".repeat(60);
    let (ids, spans) = two_image_prompt(&pack, &tok, &tail)?;
    let end = spans[1].start + spans[1].len;
    run(&mut model, ids.clone(), spans, 2)?;
    let before = stats::stats(true, false);
    let (ids2, spans2) = two_image_prompt(&pack, &tok, &tail)?;
    ensure!(ids2 == ids, "the prompt renders differently the second time");
    let sources: Vec<_> = spans2.iter().map(|s| s.source.clone()).collect();
    let (_, restored) = run(&mut model, ids2, spans2, 2)?;
    let after = stats::stats(true, false);
    eprintln!("second request restored {restored} of {} rows (last image ends at {end})", ids.len());
    ensure!(restored >= end, "the restore ({restored}) does not cover the last image (ends at {end})");
    ensure!(after.encodes == before.encodes, "a restored image was encoded");
    ensure!(after.restored_spans - before.restored_spans == 2, "both spans count as restored");
    ensure!(sources.iter().all(|s| !s.decoded()), "a restored image was decoded");
    Ok(())
}

/// The bytes two KV snapshots differ in (a length difference counts every missing byte) and the largest difference
/// of one byte.
fn snapshot_diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    let (mut bytes, mut max) = (a.len().abs_diff(b.len()), 0);
    for (x, y) in a.iter().zip(b) {
        if x != y {
            bytes += 1;
            max = max.max(x.abs_diff(*y));
        }
    }
    (bytes, max)
}

/// Text-only prompts take today's path: with the encoder pinned or not, the same tokens, no encode, layer 3's routes
/// equal to the host router with the plain bias (within the GPU router's tie tolerance), and a KV snapshot no further
/// from the bare run's than two bare runs are from each other. A throwaway prompt warms the kernels first; the
/// production prompt path takes other kernel families on a cold and a warm prompt, so two runs in one process are
/// not always bit-identical (session of 2026-12-17: the control decides; exact equality is required when the control
/// is exact, as on `tools/test_gpu.sh`'s environment). The text-only prefix keys are covered by
/// `prefix::tests::image_spans_mix_their_digest_into_the_keys_and_text_keys_stay_the_same` (CPU) and the existing
/// GPU determinism tests (`cuda_first_forward_matches_the_warm_forward`, `cuda_prompt_lanes_matches_serial`).
#[test]
#[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
fn cuda_vision_text_prompt_is_unchanged() -> Result<()> {
    let (mut model, tok, pack) = open()?;
    let encode = |seed: u32| -> Result<Vec<u32>> {
        let text: String = (0..150)
            .map(|i| format!("fn step_{seed}_{i}(x: u32) -> u32 {{ x.rotate_left({}) ^ {i} }}\n", (i + seed) % 31))
            .collect();
        Ok(tok.encode(text, false).map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec())
    };
    let (warm_ids, ids) = (encode(7)?, encode(0)?);
    let before = stats::stats(true, false).encodes;
    let arm = |model: &mut Model, ids: &[u32]| -> Result<(Vec<u32>, Vec<u8>)> {
        fresh_prefix(model, &pack)?;
        crate::moe::route_capture::arm(Some(3));
        let mut session = model.start_request_images(ids.to_vec(), Vec::new(), 4, 0., None)?;
        ensure!(session.pos == 0, "restored from a prefix tier");
        let mut tokens = Vec::new();
        while !session.finished {
            ensure!(model.rt.image_rows.is_none(), "a text prompt set an image mask");
            tokens.extend(model.step_batch(&mut [&mut session]).pop().context("a step result")??.tokens);
            if !session.is_prefill() {
                crate::moe::route_capture::arm(None);
            }
        }
        Ok((tokens, session.cache.encode_snapshot(session.pos)?))
    };
    // Warm-up (discarded), then bare, pinned, bare: the control is the two bare runs.
    arm(&mut model, &warm_ids)?;
    crate::moe::route_capture::take();
    let encoder = model.vision.take();
    let bare = arm(&mut model, &ids)?;
    crate::moe::route_capture::take();
    model.vision = encoder;
    let pinned = arm(&mut model, &ids)?;
    let (rows, differ, _) = check_routes(&model, 3, &ids)?;
    let encoder = model.vision.take();
    let bare2 = arm(&mut model, &ids)?;
    crate::moe::route_capture::take();
    model.vision = encoder;
    let control = snapshot_diff(&bare.1, &bare2.1);
    let measured = snapshot_diff(&pinned.1, &bare.1);
    eprintln!(
        "text prompt: layer-3 rows {rows}, {differ} off the host router; KV bytes differing (count, max): bare vs bare \
         {control:?}, pinned vs bare {measured:?}, pinned vs second bare {:?} of {} bytes",
        snapshot_diff(&pinned.1, &bare2.1),
        bare.1.len()
    );
    // Exact on the host router; the GPU router (production flags) may differ on float ties.
    ensure!(differ * 200 <= rows, "{differ} of {rows} text rows route differently from the plain host router");
    ensure!(pinned.0 == bare.0 && bare.0 == bare2.0, "tokens differ: {:?} / {:?} / {:?}", bare.0, pinned.0, bare2.0);
    if control.0 == 0 {
        ensure!(measured.0 == 0, "the KV snapshot differs with the encoder pinned (the control is exact)");
    } else {
        ensure!(measured.0 <= control.0, "pinned vs bare differ in more KV bytes ({}) than bare vs bare ({})", measured.0, control.0);
    }
    ensure!(stats::stats(true, false).encodes == before, "a text prompt ran the encoder");
    Ok(())
}
