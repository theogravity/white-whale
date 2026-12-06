// Chunked index selection (`DS4_INDEX_CHUNK`). The CPU tests model
// `ds4_attn_index_select_chunked` step by step (attention_index.cuh) and
// compare it with a direct exact top-512. The ignored CUDA test compares the
// native chunked and full scans on random inputs.

const SORT_TILE: usize = 4096;

/// `index_order` in attention_index.cuh: descending `f32::total_cmp`, then
/// the earliest position. Zero is reserved for masked positions.
fn chunk_model_key(score: f32, id: usize) -> u64 {
    let mut bits = score.to_bits();
    bits ^= if bits >> 31 != 0 { 0xffff_ffff } else { 0x8000_0000 };
    (u64::from(bits) << 32) | u64::from(!(id as u32))
}

/// `chunk_span` in attention_index.cuh.
fn chunk_model_span(width: usize, chunk: usize) -> usize {
    let chunks = width.div_ceil(chunk);
    width.div_ceil(chunks).next_multiple_of(BLOCK)
}

/// The best `TOP` keys of `keys`, descending, padded with masked keys.
fn chunk_model_best(keys: &[u64]) -> Vec<u64> {
    let mut v = keys.to_vec();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.resize(TOP, 0);
    v.truncate(TOP);
    v
}

/// `chronological_ids<TOP>`.
fn chunk_model_ids(keys: &[u64]) -> Vec<i32> {
    let mut ids: Vec<u32> = keys
        .iter()
        .map(|&k| if k == 0 { u32::MAX } else { !(k as u32) })
        .collect();
    ids.sort_unstable();
    ids.into_iter().map(|v| v as i32).collect()
}

/// `chunk_compact<Gated>`: returns the new threshold if the row was compacted.
fn chunk_model_compact(list: &mut Vec<u64>, gated: bool) -> Option<u64> {
    if gated && list.len() <= SORT_TILE {
        return None;
    }
    loop {
        let slices = list.len().div_ceil(SORT_TILE).max(1);
        let mut next = Vec::with_capacity(slices * TOP);
        for s in 0..slices {
            let end = ((s + 1) * SORT_TILE).min(list.len());
            next.extend(chunk_model_best(&list[(s * SORT_TILE).min(end)..end]));
        }
        *list = next;
        if slices == 1 {
            return Some(list[TOP - 1]);
        }
    }
}

struct ChunkModel {
    picks: Vec<i32>,
    peak_list: usize,
    compactions: usize,
}

/// One row of `ds4_attn_index_select_chunked`, newest chunk first.
fn chunk_model_select(
    width: usize,
    chunk: usize,
    visible: usize,
    score: &dyn Fn(usize) -> f32,
) -> ChunkModel {
    let span = chunk_model_span(width, chunk);
    let capacity = span + SORT_TILE;
    let chunks = width.div_ceil(span);
    let key = |id: usize| {
        if id < visible {
            chunk_model_key(score(id), id)
        } else {
            0
        }
    };
    let (mut list, mut threshold) = (Vec::new(), 0u64);
    let (mut peak_list, mut compactions) = (0, 0);
    for c in (0..chunks).rev() {
        let offset = c * span;
        let count = span.min(width - offset);
        assert!(count > 0, "empty chunk width={width} chunk={chunk}");
        if c == chunks - 1 {
            // chunk_seed: the best 512 of every 4096-key tile, then compact.
            for tile in (0..count).step_by(SORT_TILE) {
                let keys: Vec<u64> = (tile..(tile + SORT_TILE).min(count))
                    .map(|i| key(offset + i))
                    .collect();
                list.extend(chunk_model_best(&keys));
            }
            assert!(list.len() <= capacity);
            peak_list = peak_list.max(list.len());
            threshold = chunk_model_compact(&mut list, false).unwrap();
        } else {
            if let Some(t) = chunk_model_compact(&mut list, true) {
                threshold = t;
                compactions += 1;
            }
            // chunk_collect
            list.extend((0..count).map(|i| key(offset + i)).filter(|&k| k > threshold));
            assert!(
                list.len() <= capacity,
                "list overflow width={width} chunk={chunk}: {} > {capacity}",
                list.len()
            );
            peak_list = peak_list.max(list.len());
        }
    }
    chunk_model_compact(&mut list, false);
    ChunkModel {
        picks: chunk_model_ids(&list[..TOP]),
        peak_list,
        compactions,
    }
}

/// Direct exact selection: every visible key, one sort.
fn chunk_model_reference(width: usize, visible: usize, score: &dyn Fn(usize) -> f32) -> Vec<i32> {
    let keys: Vec<u64> = (0..width)
        .map(|id| {
            if id < visible {
                chunk_model_key(score(id), id)
            } else {
                0
            }
        })
        .collect();
    chunk_model_ids(&chunk_model_best(&keys))
}

/// Scores drawn from a few values so that ties decide many winners.
fn chunk_model_scores(seed: u64, width: usize, style: usize) -> Vec<f32> {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let levels = [2, 3, 17, 1000, 1 << 20][style % 5];
    // Styles 5 and 6 put the 512th winner among equal low scores, so it is
    // decided by position alone across chunks: an off-by-one threshold or
    // tie break changes the result.
    let high = match style {
        5 => 511,
        6 => rng.gen_range(400..700),
        _ => 0,
    };
    let mut scores: Vec<f32> = (0..width)
        .map(|i| match style {
            // Ties and the signed-zero order.
            0 | 4 => match rng.gen_range(0..8) {
                0 => -0.0,
                1 => 0.0,
                _ => rng.gen_range(0..levels) as f32,
            },
            // Rising with position: the newest chunk seeds a high threshold.
            1 => (i / 64) as f32 + rng.gen_range(0..levels) as f32 * 0.25,
            // Falling with position: every chunk beats the previous threshold.
            2 => -((i / 64) as f32) + rng.gen_range(0..levels) as f32 * 0.25,
            // Rare non-finite values between ties.
            3 => match rng.gen_range(0..64) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => rng.gen_range(0..levels) as f32 - (levels / 2) as f32,
            },
            _ => 1.0,
        })
        .collect();
    for k in 0..high.min(width) {
        let at = if style == 5 { width - 1 - k } else { rng.gen_range(0..width) };
        scores[at] = 2.0 + rng.gen_range(0..3) as f32;
    }
    scores
}

#[test]
fn index_chunk_model_matches_exact_selection() {
    // Widths from 1 to 600k, causal tails and short rows padded with -1.
    let widths = [
        1, 2, 7, 511, 512, 513, 1000, 4095, 4096, 4097, 8191, 8193, 16_383, 16_385, 32_768,
        32_777, 65_535, 65_537, 101_007, 202_001, 404_010, 600_000,
    ];
    let chunks = [4096, 8192, 12_288, 16_384, 32_768, 65_536];
    let mut cases = 0;
    let mut compacted = 0;
    for (wi, &width) in widths.iter().enumerate() {
        let seeds: u64 = if width > 100_000 { 2 } else { 6 };
        for seed in 0..seeds {
            for style in 0..7 {
                let scores = chunk_model_scores(seed * 1009 + wi as u64 * 31 + style as u64, width, style);
                let score = |id: usize| scores[id];
                for visible in [width, width.saturating_sub(5), width / 2, 300.min(width)] {
                    let reference = chunk_model_reference(width, visible, &score);
                    let mut legacy: Vec<i32> =
                        best(&scores[..visible], TOP).into_iter().map(|v| v as i32).collect();
                    legacy.resize(TOP, -1);
                    assert_eq!(reference, legacy, "reference width={width} visible={visible}");
                    for &chunk in &chunks {
                        let span = chunk_model_span(width, chunk);
                        assert!(span <= chunk && span % BLOCK == 0);
                        let got = chunk_model_select(width, chunk, visible, &score);
                        assert!(got.peak_list <= span + SORT_TILE);
                        compacted += got.compactions;
                        assert_eq!(
                            got.picks, reference,
                            "width={width} visible={visible} chunk={chunk} seed={seed} style={style}"
                        );
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 4000, "{cases} cases");
    // The falling-score rows must exercise the gated in-place compaction.
    assert!(compacted > 0);
}

#[test]
fn index_chunk_spans_cover_rows_in_whole_blocks() {
    for width in (1..70_000).step_by(997).chain([404_010, 600_000, MAX_POS]) {
        for chunk in [4096, 4104, 16_384, 32_768, 65_536] {
            let span = chunk_model_span(width, chunk);
            let chunks = width.div_ceil(span);
            assert!(span % BLOCK == 0 && span <= chunk.next_multiple_of(BLOCK));
            assert!((chunks - 1) * span < width && chunks <= width.div_ceil(chunk));
        }
    }
}

/// `chunk_rank_blocks` over every chunk writes the ranks `rank_blocks` writes
/// for the whole row, including the causal boundary block.
#[test]
fn index_chunk_block_ranks_match_full_row() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x51ab);
    for &(width, chunk) in &[(4097usize, 4096usize), (20_001, 4096), (70_003, 16_384), (131_075, 32_768)] {
        let scores: Vec<f32> = (0..width).map(|_| rng.gen_range(0..50) as f32).collect();
        let stride = width.div_ceil(BLOCK);
        for visible in [width, width - 1, width - 8, width / 3 + 5] {
            let rank = |id: usize, peak_of: &dyn Fn(usize) -> f32| -> u64 {
                let first = id * BLOCK;
                if first >= visible {
                    return 0;
                }
                let mut peak = f32::NEG_INFINITY;
                for j in first..(first + BLOCK).min(visible) {
                    peak = peak.max(peak_of(j));
                }
                if first + BLOCK >= visible {
                    peak = f32::INFINITY;
                }
                chunk_model_key(peak, id)
            };
            let full: Vec<u64> = (0..stride).map(|id| rank(id, &|j| scores[j])).collect();
            let span = chunk_model_span(width, chunk);
            let mut chunked = vec![u64::MAX; stride];
            for offset in (0..width).step_by(span) {
                let count = span.min(width - offset);
                let local = &scores[offset..offset + count];
                for b in 0..count.div_ceil(BLOCK) {
                    let id = offset / BLOCK + b;
                    // The kernel reads only its own chunk's scores.
                    chunked[id] = rank(id, &|j| local[j - offset]);
                }
            }
            assert_eq!(chunked, full, "width={width} chunk={chunk} visible={visible}");
        }
    }
}

#[test]
fn index_chunk_option_and_scope() {
    assert_eq!(normalize_index_chunk(0), 0);
    assert_eq!(normalize_index_chunk(1), 4096);
    assert_eq!(normalize_index_chunk(16_384), 16_384);
    assert_eq!(normalize_index_chunk(16_385), 16_392);
    assert_eq!(normalize_index_chunk(usize::MAX), 1 << 24);
    // Decode dense rows wider than the chunk, scorer modes 0-2 only.
    assert!(chunked_index_scan(16_384, false, 0, false, 202_001, 2));
    assert!(!chunked_index_scan(0, false, 0, false, 202_001, 2));
    assert!(!chunked_index_scan(16_384, true, 0, false, 202_001, 2));
    assert!(!chunked_index_scan(16_384, false, 7, false, 202_001, 2));
    assert!(!chunked_index_scan(16_384, false, 0, true, 202_001, 2));
    assert!(!chunked_index_scan(16_384, false, 0, false, 16_384, 2));
    assert!(!chunked_index_scan(16_384, false, 0, false, 202_001, 3));
}

/// Host-only sizing (no candidate blocks, so no CUB size query). The full scan
/// holds IDs, scores, ranks and sorted ranks: 24 bytes per position and row.
#[test]
fn index_chunk_workspace_is_bounded_by_the_chunk() {
    for (width, rows, chunk) in [(202_001usize, 10usize, 16_384usize), (404_010, 5, 32_768), (600_000, 3, 4096)] {
        let mut bytes = 0;
        let rc = unsafe { ds4_attn_chunk_bytes(width as i32, rows as i32, chunk as i32, 0, &mut bytes) };
        assert_eq!(rc, 0);
        let span = chunk_model_span(width, chunk);
        let per_row = span * 4 + (span + SORT_TILE) * 8 + 12;
        assert!(bytes >= rows * per_row && bytes <= rows * per_row + 6 * 256, "{bytes}");
        assert!(bytes * 4 < 24 * rows * width, "width={width}: {bytes}");
    }
    let mut bytes = 0;
    assert_ne!(unsafe { ds4_attn_chunk_bytes(10_000, 4, 4095, 0, &mut bytes) }, 0);
}

/// Model-free: random keys with many exact duplicates (tied scores), every
/// scorer used by decode, candidate blocks, causal tails and short rows.
#[test]
#[ignore = "requires DS4_TEST_DEVICE on an RTX PRO 6000"]
fn cuda_index_chunked_matches_full_scan() -> Result<()> {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let device: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
    let mut rng = StdRng::seed_from_u64(0xc4a1);
    let max_width = 404_010;
    let mut rows_f32 = Vec::with_capacity(max_width * INDEX_DIM);
    let shared: Vec<[f32; INDEX_DIM]> = (0..5)
        .map(|_| std::array::from_fn(|_| rng.gen_range(-1.0..1.0)))
        .collect();
    for i in 0..max_width {
        if i % 3 == 0 {
            // Duplicate keys score identically: the position breaks the tie.
            rows_f32.extend_from_slice(&shared[rng.gen_range(0..shared.len())]);
        } else if i % 11 == 0 {
            rows_f32.extend_from_slice(&[0.0; INDEX_DIM]);
        } else {
            let gain = 2f32.powi(rng.gen_range(-3..3));
            rows_f32.extend((0..INDEX_DIM).map(|_| rng.gen_range(-gain..gain)));
        }
    }
    let mut packed = Vec::new();
    pack_index_keys(&rows_f32, &mut packed);
    drop(rows_f32);
    let keys = upload(device, &packed)?;
    let max_rows = 10;
    let mut q: Vec<f32> = (0..max_rows * INDEX_HEADS * INDEX_DIM)
        .map(|_| rng.gen_range(-2.0..2.0))
        .collect();
    fp8_qdq(&mut q, INDEX_DIM);
    let q = upload(device, &q)?;
    let w: Vec<f32> = (0..max_rows * INDEX_HEADS)
        .map(|_| rng.gen_range(-3.0..3.0))
        .collect();
    let w = upload(device, &w)?;
    let mut checked = 0;
    // (width, rows, ratio): decode shapes at 404k (ratio 2 and 1), smaller
    // contexts, single rows, and widths just above a chunk.
    for (width, rows, ratio) in [
        (4_097, 3, 1),
        (9_001, 7, 2),
        (16_390, 1, 1),
        (33_000, 5, 2),
        (70_001, 7, 1),
        (101_003, 10, 2),
        (202_001, 10, 2),
        (202_001, 1, 2),
        (404_010, 5, 1),
        // Chunked decode scans every dense row of a session in one call.
        (404_010, 7, 1),
        (404_010, 2, 1),
    ] {
        // The last row sees the whole width. Earlier rows have masked tails.
        let pos = width * ratio - rows;
        let blocks = width > TOP_BLOCKS * BLOCK;
        for mode in [0, 1, 2] {
            let run = |chunk: usize| -> Result<(Vec<i32>, Vec<i32>)> {
                let mut bytes = 0;
                cuda_ok(
                    unsafe {
                        if chunk == 0 {
                            ds4_attn_index_bytes(width as i32, rows as i32, &mut bytes)
                        } else {
                            ds4_attn_chunk_bytes(
                                width as i32,
                                rows as i32,
                                chunk as i32,
                                i32::from(blocks),
                                &mut bytes,
                            )
                        }
                    },
                    "sizing chunked index fixture",
                )?;
                // Stale bytes must not leak into the result.
                let work = upload(device, &vec![0xa5u8; bytes])?;
                let picks = upload(device, &vec![-7i32; rows * TOP])?;
                let out = upload(device, &vec![-7i32; rows * TOP_BLOCKS])?;
                let out_ptr = if blocks { out.data() } else { ptr::null_mut() };
                cuda_ok(
                    unsafe {
                        if chunk == 0 {
                            ds4_attn_index_select(
                                device,
                                work.data(),
                                keys.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                ptr::null(),
                                width as i32,
                                pos as i32,
                                ratio as i32,
                                rows as i32,
                                picks.data(),
                                out_ptr,
                                mode,
                            )
                        } else {
                            ds4_attn_index_select_chunked(
                                device,
                                work.data(),
                                keys.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                width as i32,
                                pos as i32,
                                ratio as i32,
                                rows as i32,
                                picks.data(),
                                out_ptr,
                                mode,
                                chunk as i32,
                            )
                        }
                    },
                    "chunked index fixture",
                )?;
                let mut p = vec![0i32; rows * TOP];
                read(&picks, &mut p)?;
                let mut b = vec![0i32; rows * TOP_BLOCKS];
                read(&out, &mut b)?;
                Ok((p, b))
            };
            let full = run(0)?;
            for chunk in [4096, 16_384, 32_768] {
                if width <= chunk {
                    continue;
                }
                let got = run(chunk)?;
                assert_eq!(got.0, full.0, "picks width={width} rows={rows} mode={mode} chunk={chunk}");
                assert_eq!(got.1, full.1, "blocks width={width} rows={rows} mode={mode} chunk={chunk}");
                checked += 1;
            }
        }
    }
    eprintln!("chunked index scans identical to the full scan: {checked} cases");
    Ok(())
}
