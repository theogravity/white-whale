//! Text n-gram hashing and row-wise int4 lookup for the two Engram layers.
use crate::{
    model::DIM,
    runtime::{Dev, Runtime},
    vision::plan::IMAGE_TOKEN_ID,
    weights::Weights,
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use tokenizers::{normalizers::NormalizerWrapper, NormalizedString, Normalizer, Tokenizer};

// PCG64(10007 * layer).integers(0, floor(i64::MAX / 99092 / 2), size=4) * 2 + 1.
const MULT: [[u64; 4]; 2] = [
    [
        76632096046245,
        4839876093313,
        35959672319349,
        73987337458391,
    ],
    [
        67716810739261,
        51510806800915,
        30921347202721,
        82619226485591,
    ],
];
const HEADS: usize = 24;
pub(crate) const EMBED_DIM: usize = 256;
pub(crate) const ROW_BYTES: usize = EMBED_DIM / 2 + 8 * 2;
type PackedRow = [u8; ROW_BYTES];

unsafe extern "C" {
    fn ds_engram_unpack(
        device: i32,
        host: *const u8,
        packed: *mut u8,
        out: *mut f32,
        rows: i32,
    ) -> i32;
    fn ds_engram_unpack_staged(
        device: i32,
        host: *const u8,
        packed: *mut u8,
        out: *mut f32,
        rows: i32,
    ) -> i32;
    fn ds_engram_apply_b(
        device: i32,
        h: *mut std::ffi::c_void,
        kv: *const f32,
        q: *const f32,
        k: *const f32,
        batch: i32,
    ) -> i32;
    fn ds_engram_apply(
        device: i32,
        h: *mut f32,
        kv: *const f32,
        q: *const f32,
        k: *const f32,
        batch: i32,
    ) -> i32;
    // `ds_engram_apply` / `_b` with a per-row skip mask (vision: image rows keep `h`).
    fn ds_engram_apply_masked(
        device: i32,
        h: *mut std::ffi::c_void,
        h_is_bf16: i32,
        kv: *const f32,
        q: *const f32,
        k: *const f32,
        skip: *const u8,
        batch: i32,
    ) -> i32;
}

pub struct EngramRows {
    prefix: String,
    records: Vec<[PackedRow; HEADS]>,
    /// One byte per row, 1 where the row's own id is the image token (design note §3 "Engram": its gate is 0, the
    /// row passes through untouched). `None` when no row is one: today's kernels.
    dead: Option<Vec<u8>>,
}

/// Source IDs and immutable mmap data determine both gathers. CUDA work stays
/// on the caller's thread. Join the worker even if the forward exits early.
pub(crate) fn with_prefetched_engrams<T>(
    mut gather: impl FnMut(usize) -> Result<EngramRows> + Send,
    forward: impl FnOnce(std::sync::mpsc::Receiver<Result<EngramRows>>) -> Result<T>,
) -> Result<T> {
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(2);
        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
            for layer in [1, 14] {
                let rows = gather(layer);
                let failed = rows.is_err();
                if send.send(rows).is_err() || failed {
                    break;
                }
            }
        })?;
        let result = forward(receive);
        let joined = worker
            .join()
            .map_err(|_| anyhow::anyhow!("prefill Engram worker panicked"));
        let output = result?;
        joined?;
        Ok(output)
    })
}

impl EngramRows {
    /// Split the rows of a gathered range into the first `n` tokens and the rest.
    pub(crate) fn split_at(mut self, n: usize) -> (Self, Self) {
        let n = n.min(self.records.len());
        let rest = self.records.split_off(n);
        let (head, tail) = match self.dead.take() {
            Some(mut dead) => {
                let tail = dead.split_off(n);
                (some_dead(dead), some_dead(tail))
            }
            None => (None, None),
        };
        self.dead = head;
        let tail = Self {
            prefix: self.prefix.clone(),
            records: rest,
            dead: tail,
        };
        (self, tail)
    }

    pub(crate) fn append(&mut self, mut other: Self) {
        debug_assert_eq!(self.prefix, other.prefix);
        if self.dead.is_some() || other.dead.is_some() {
            let mut dead = self.dead.take().unwrap_or_else(|| vec![0; self.records.len()]);
            dead.extend(other.dead.take().unwrap_or_else(|| vec![0; other.records.len()]));
            self.dead = Some(dead);
        }
        self.records.append(&mut other.records);
    }

    /// The image-row mask the update applies: prompt chunks only (decode treats a sampled image id as text, design
    /// note §3), uploaded to the current device. `None`: today's kernels.
    fn dead_rows(&self, rt: &mut Runtime) -> Result<Option<crate::runtime::Dev>> {
        match &self.dead {
            Some(dead) if rt.target_prefill => Ok(Some(crate::vision::route::upload(rt, dead)?)),
            _ => Ok(None),
        }
    }

    pub fn apply(&self, rt: &mut Runtime, h: &mut Dev) -> Result<()> {
        let batch = self.records.len();
        // BF16 residual streams (`WW_H_BF16`) occupy half the f32 slots.
        let bf16_h = h.len() * 2 == batch * 4 * DIM;
        ensure!(
            h.len() == batch * 4 * DIM || bf16_h,
            "invalid Engram hidden size"
        );
        let rows = batch * HEADS;
        let mut packed = rt.buffer(rows * ROW_BYTES / 4)?;
        let mut embeddings = rt.buffer(rows * EMBED_DIM)?;
        // `WW_PROMPT_SYNC_DIET=1` (src/sync_diet.rs): the records go through
        // a pinned staging slot on the legacy stream, read only by the unpack
        // kernel that follows there (`ds_engram_unpack_staged`).
        // A synchronous pageable copy of the gathered rows inside.
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::EngramUnpack)?;
        let rows_i32: i32 = rows.try_into()?;
        let status = unsafe {
            if !rt.sync_diet {
                ds_engram_unpack(rt.device, self.records.as_ptr().cast(), packed.as_mut_ptr().cast(), embeddings.as_mut_ptr(), rows_i32)
            } else {
                ds_engram_unpack_staged(
                    rt.device,
                    self.records.as_ptr().cast(),
                    packed.as_mut_ptr().cast(),
                    embeddings.as_mut_ptr(),
                    rows_i32,
                )
            }
        };
        if status == -2 {
            let text = unsafe { std::ffi::CStr::from_ptr(crate::runtime::dense_error()) }.to_string_lossy().into_owned();
            anyhow::bail!("staged Engram upload: {text}");
        }
        ensure!(status == 0, "CUDA Engram unpack failed ({status})");
        drop(packed);
        // `WW_ENGRAM_RETURN_SLICED=1`: the peer's half of the projection
        // comes back in token slices and each slice's rows are applied as
        // soon as they landed. `apply` is row-local (one block per token and
        // stream), so a launch over rows [t0, t1) computes exactly those rows
        // of the full launch. Flag off: the calls below, in today's order.
        let dead = self.dead_rows(rt)?;
        if crate::prompt_rebalance::engram_sliced()
            && self.apply_sliced(rt, h, &embeddings, batch, bf16_h, dead.as_ref())?
        {
            return Ok(());
        }
        let kv = rt.linear_dev(
            &format!("{}.wkv.weight", self.prefix),
            &embeddings,
            batch,
            1,
        )?;
        ensure!(kv.len() == batch * 5 * DIM, "Engram projection mismatch");
        let q = rt.vector_ptr(&format!("{}.q_weight", self.prefix), 4 * DIM)?;
        let k = rt.vector_ptr(&format!("{}.k_weight", self.prefix), 4 * DIM)?;
        let status = unsafe {
            if let Some(dead) = &dead {
                ds_engram_apply_masked(
                    rt.device,
                    h.as_mut_ptr().cast(),
                    bf16_h.into(),
                    kv.as_ptr(),
                    q,
                    k,
                    dead.as_ptr().cast(),
                    batch.try_into()?,
                )
            } else if bf16_h {
                ds_engram_apply_b(
                    rt.device,
                    h.as_mut_ptr().cast(),
                    kv.as_ptr(),
                    q,
                    k,
                    batch.try_into()?,
                )
            } else {
                ds_engram_apply(
                    rt.device,
                    h.as_mut_ptr(),
                    kv.as_ptr(),
                    q,
                    k,
                    batch.try_into()?,
                )
            }
        };
        ensure!(status == 0, "CUDA Engram update failed ({status})");
        Ok(())
    }

    /// `WW_ENGRAM_EARLY` (src/engram_early.rs): the projection's name prefix, tokens, packed rows and their host
    /// address (`HEADS` rows of `ROW_BYTES` per token).
    pub(crate) fn prefix(&self) -> &str {
        &self.prefix
    }
    pub(crate) fn batch(&self) -> usize {
        self.records.len()
    }
    pub(crate) fn record_rows(&self) -> usize {
        self.records.len() * HEADS
    }
    pub(crate) fn records_ptr(&self) -> *const u8 {
        self.records.as_ptr().cast()
    }

    /// `WW_ENGRAM_EARLY`, layer L: the projection issued at layer L-1 lands slice by slice and each slice's rows
    /// get the update `apply_sliced` gives them (the same kernels on the same rows).
    pub(crate) fn finish_early(
        rt: &mut Runtime,
        h: &mut Dev,
        mut early: crate::runtime::engram_early::EarlyEngram,
    ) -> Result<()> {
        let batch = early.rows.records.len();
        let bf16_h = h.len() * 2 == batch * 4 * DIM;
        ensure!(h.len() == batch * 4 * DIM || bf16_h, "invalid Engram hidden size");
        let dead = early.rows.dead_rows(rt)?;
        let dead_ptr = dead.as_ref().map(|d| d.as_ptr().cast::<u8>());
        let prefix = early.rows.prefix.clone();
        let q = rt.vector_ptr(&format!("{prefix}.q_weight"), 4 * DIM)?;
        let k = rt.vector_ptr(&format!("{prefix}.k_weight"), 4 * DIM)?;
        let device = rt.device;
        let h_ptr = h.as_mut_ptr();
        let kv = rt.engram_early_finish(&mut early, |kv, t0, t1| {
            apply_rows(device, h_ptr, bf16_h, kv, q, k, dead_ptr, t0, t1)
        })?;
        // The projection output and the early buffers drop here, after every slice's update was queued.
        drop(kv);
        drop(dead);
        Ok(())
    }

    /// The sliced form of the projection + update (`apply`). `Ok(false)`
    /// with nothing launched when the call is not eligible.
    fn apply_sliced(
        &self,
        rt: &mut Runtime,
        h: &mut Dev,
        embeddings: &Dev,
        batch: usize,
        bf16_h: bool,
        dead: Option<&Dev>,
    ) -> Result<bool> {
        let dead = dead.map(|d| d.as_ptr().cast::<u8>());
        let q = rt.vector_ptr(&format!("{}.q_weight", self.prefix), 4 * DIM)?;
        let k = rt.vector_ptr(&format!("{}.k_weight", self.prefix), 4 * DIM)?;
        let device = rt.device;
        let h_ptr = h.as_mut_ptr();
        let kv = rt.linear_dev_tp_sliced(
            &format!("{}.wkv.weight", self.prefix),
            embeddings,
            batch,
            5 * DIM,
            crate::prompt_rebalance::engram_slices(),
            |kv, t0, t1| apply_rows(device, h_ptr, bf16_h, kv, q, k, dead, t0, t1),
        )?;
        // The projection output drops here, after every slice's update was
        // queued (its pool return is fenced behind them).
        Ok(kv.is_some())
    }
}

/// The Engram update of rows [t0, t1) from the full projection output `kv` (row-local: the same values a launch
/// over all rows writes for them).
#[allow(clippy::too_many_arguments)]
fn apply_rows(
    device: i32,
    h_ptr: *mut f32,
    bf16_h: bool,
    kv: *mut f32,
    q: *const f32,
    k: *const f32,
    dead: Option<*const u8>,
    t0: usize,
    t1: usize,
) -> Result<()> {
    let rows: i32 = (t1 - t0).try_into()?;
    let kv = unsafe { kv.add(t0 * 5 * DIM) }.cast_const();
    let status = unsafe {
        if let Some(dead) = dead {
            let hs = if bf16_h {
                h_ptr.cast::<u16>().add(t0 * 4 * DIM).cast::<std::ffi::c_void>()
            } else {
                h_ptr.add(t0 * 4 * DIM).cast()
            };
            ds_engram_apply_masked(device, hs, bf16_h.into(), kv, q, k, dead.add(t0), rows)
        } else if bf16_h {
            // BF16 streams: 4 * DIM halves per token.
            let hb = h_ptr.cast::<u16>().add(t0 * 4 * DIM);
            ds_engram_apply_b(device, hb.cast(), kv, q, k, rows)
        } else {
            ds_engram_apply(device, h_ptr.add(t0 * 4 * DIM), kv, q, k, rows)
        }
    };
    ensure!(status == 0, "CUDA Engram update failed ({status})");
    Ok(())
}

pub struct Engram {
    map: Vec<u32>,
    primes: [[usize; 24]; 2],
}
impl Engram {
    pub fn new(tok: &Tokenizer) -> Result<Self> {
        let normalizer: NormalizerWrapper =
            serde_json::from_value(serde_json::json!({"type":"Sequence","normalizers":[
          {"type":"NFKC"},{"type":"NFD"},{"type":"StripAccents"},{"type":"Lowercase"},
          {"type":"Replace","pattern":{"Regex":"[ \\t\\r\\n]+"},"content":" "},
          {"type":"Replace","pattern":{"Regex":"^ $"},"content":"\u{e000}"},
          {"type":"Strip","strip_left":true,"strip_right":true},
          {"type":"Replace","pattern":{"String":"\u{e000}"},"content":" "}] }))?;
        ensure!(
            tok.get_vocab_size(true) == 129280,
            "unexpected checkpoint tokenizer size"
        );
        let mut ids = HashMap::new();
        let mut map = Vec::new();
        for i in 0..tok.get_vocab_size(true) as u32 {
            ensure!(tok.id_to_token(i).is_some(), "missing token ID {i}");
            let s = tok
                .decode(&[i], false)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let key = if s.contains('\u{fffd}') {
                tok.id_to_token(i).context("missing byte token")?
            } else {
                let mut n = NormalizedString::from(s.as_str());
                normalizer
                    .normalize(&mut n)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                if n.get().is_empty() {
                    s
                } else {
                    n.get().to_owned()
                }
            };
            let next = ids.len() as u32;
            map.push(*ids.entry(key).or_insert(next));
        }
        ensure!(
            ids.len() == 99092,
            "Engram tokenizer normalization has {} entries, expected 99092",
            ids.len()
        );
        let primes = bucket_primes();
        ensure!(
            primes[0].iter().sum::<usize>() == 384006168
                && primes[1].iter().sum::<usize>() == 384016682,
            "Engram bucket mismatch"
        );
        Ok(Self { map, primes })
    }
    pub fn gather(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
    ) -> Result<EngramRows> {
        self.gather_at(weights, layer, history, pos, batch, |i, back| (pos + i).checked_sub(back))
    }

    /// `WW_TREE_LOWCONF`: `gather` for a tree verification block, whose
    /// `history[pos + r]` is row r's token in physical order. Each row's
    /// n-gram is its own path: tokens at levels above the anchor come from
    /// the row's branch (`Layout::ancestor`), the anchor and earlier ones from
    /// the committed history. `None` = `gather`.
    pub(crate) fn gather_tree(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
        tree: Option<&crate::model::spec_tree::Layout>,
    ) -> Result<EngramRows> {
        let Some(tree) = tree else {
            return self.gather(weights, layer, history, pos, batch);
        };
        ensure!(tree.rows() == batch, "Engram tree block size mismatch");
        self.gather_at(weights, layer, history, pos, batch, |i, back| {
            let level = tree.level_of(i);
            if back <= level {
                Some(pos + tree.ancestor(i, level - back))
            } else {
                (pos + level).checked_sub(back)
            }
        })
    }

    /// One row's 24 table rows (`emit(head, row)`, heads in order) for Engram layer index `li`: the n-gram hashes of
    /// `NgramHashState.forward`. `at(back)` is the history index of the token `back` positions before the row's own
    /// (`None` = before the sequence). The look-back stops at the sequence start and at an image token (DEAD), and
    /// every later look-back of the row is padded too (the reference's sticky `blocked`). `at` is monotone (once
    /// before the start, always before it), so for text this is the plain padding before position 0.
    #[inline(always)]
    fn hash_row(
        &self,
        li: usize,
        history: &[u32],
        at: impl Fn(usize) -> Option<usize>,
        mut emit: impl FnMut(usize, usize),
    ) {
        let mut rolling = 0;
        let mut offset = 0;
        let mut blocked = false;
        for (shift, &multiplier) in MULT[li].iter().enumerate() {
            let id = match at(shift).map(|at| history[at]) {
                Some(id) if !blocked && id != IMAGE_TOKEN_ID => id,
                _ => {
                    blocked = true;
                    PAD_ID
                }
            };
            rolling ^= self.map[id as usize] as u64 * multiplier;
            if shift == 0 {
                continue;
            }
            let first = (shift - 1) * 8;
            for j in 0..8 {
                let prime = self.primes[li][first + j];
                emit(first + j, offset + (rolling % prime as u64) as usize);
                offset += prime;
            }
        }
    }

    /// The gather over `at(row, back)`: the history index of the token `back`
    /// positions before row `row`'s own (`None` = before the sequence).
    fn gather_at(
        &self,
        weights: &Weights,
        layer: usize,
        history: &[u32],
        pos: usize,
        batch: usize,
        at: impl Fn(usize, usize) -> Option<usize> + Sync,
    ) -> Result<EngramRows> {
        ensure!(
            [1, 14].contains(&layer)
                && batch > 0
                && pos
                    .checked_add(batch)
                    .is_some_and(|end| end <= history.len()),
            "invalid Engram positions"
        );
        ensure!(
            history[pos.saturating_sub(3)..pos + batch]
                .iter()
                .all(|&id| (id as usize) < self.map.len()),
            "invalid Engram token id"
        );
        let li = usize::from(layer == 14);
        let prefix = format!("layers.{layer}.engram");
        let packed = weights.tensor(&format!("{prefix}.embed.weight"))?;
        let scales = weights.tensor(&format!("{prefix}.embed.scale"))?;
        let rows = self.primes[li].iter().sum::<usize>();
        ensure!(
            packed.dtype == "U8"
                && scales.dtype == "F16"
                && packed.shape == [rows, 128]
                && scales.shape == [rows, 8],
            "Engram layout mismatch"
        );
        let mut records = vec![[[0; ROW_BYTES]; HEADS]; batch];
        records.par_iter_mut().enumerate().for_each(|(i, out)| {
            self.hash_row(li, history, |back| at(i, back), |head, row| {
                let record = &mut out[head];
                record[..128].copy_from_slice(&packed.data[row * 128..(row + 1) * 128]);
                record[128..].copy_from_slice(&scales.data[row * 16..(row + 1) * 16]);
            });
        });
        // Image rows of a prompt chunk (rows in physical order: the row's own id at `pos + i`).
        let own = &history[pos..pos + batch];
        let dead = own.contains(&IMAGE_TOKEN_ID).then(|| own.iter().map(|&t| u8::from(t == IMAGE_TOKEN_ID)).collect());
        Ok(EngramRows { prefix, records, dead })
    }
}

/// The bucket sizes of the two Engram layers: the 48 odd primes after 15,999,999, 24 per layer.
fn bucket_primes() -> [[usize; 24]; 2] {
    let mut primes = [[0; 24]; 2];
    let mut n: usize = 15999999;
    for p in primes.iter_mut().flatten() {
        loop {
            n += 1;
            if n % 2 == 1 && (3..=n.isqrt()).step_by(2).all(|d| !n.is_multiple_of(d)) {
                break;
            }
        }
        *p = n;
    }
    primes
}

/// `engram_pad_token_id` (the pack's `config.json`): the id of every padded look-back.
const PAD_ID: u32 = 2;

fn some_dead(dead: Vec<u8>) -> Option<Vec<u8>> {
    dead.contains(&1).then_some(dead)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bf;
    use std::ffi::c_void;

    unsafe extern "C" {
        fn ds_alloc_f32(dev: i32, out: *mut *mut f32, n: usize) -> i32;
        fn ds_copy_f32(dev: i32, dst: *mut f32, src: *const f32, n: usize, kind: i32) -> i32;
        fn ds_free(dev: i32, p: *mut c_void);
    }

    #[test]
    fn overlapping_engram_gathers_preserve_order_and_join_on_failures() -> Result<()> {
        let gather = |layer: usize| {
            Ok(EngramRows {
                prefix: layer.to_string(),
                records: vec![],
                dead: None,
            })
        };
        with_prefetched_engrams(gather, |source| {
            assert_eq!(source.recv()??.prefix, "1");
            assert_eq!(source.recv()??.prefix, "14");
            Ok(())
        })?;
        let error: Result<()> = with_prefetched_engrams(
            |_| panic!("injected gather failure"),
            |_source| anyhow::bail!("injected forward failure"),
        );
        assert_eq!(error.unwrap_err().to_string(), "injected forward failure");
        let error = with_prefetched_engrams(|_| panic!("injected gather failure"), |_| Ok(()));
        assert_eq!(
            error.unwrap_err().to_string(),
            "prefill Engram worker panicked"
        );
        let error = with_prefetched_engrams(
            |_| anyhow::bail!("bad gather"),
            |source| {
                source.recv()??;
                Ok(())
            },
        );
        assert_eq!(error.unwrap_err().to_string(), "bad gather");
        Ok(())
    }

    /// `NgramHashState.forward` (the pack's `inference/engram.py`) transliterated for one sequence: compressed ids
    /// in a cache where image tokens are DEAD, the sticky `blocked` per position, the XOR of the multiplied ids one
    /// look-back at a time, each hash in its prime bucket plus the bucket's offset.
    fn reference_hashes(map: &[u32], li: usize, ids: &[u32]) -> Vec<[usize; HEADS]> {
        const DEAD: i64 = -1;
        let primes = bucket_primes()[li];
        let offsets: Vec<usize> = (0..HEADS).map(|k| primes[..k].iter().sum()).collect();
        let pad = map[PAD_ID as usize] as i64;
        let cache: Vec<i64> =
            ids.iter().map(|&t| if t == IMAGE_TOKEN_ID { DEAD } else { i64::from(map[t as usize]) }).collect();
        (0..ids.len())
            .map(|p| {
                let mut blocked = false;
                let tokens: Vec<i64> = (0..4)
                    .map(|shift| {
                        let source = cache[p.saturating_sub(shift)];
                        blocked = blocked || p < shift || source == DEAD;
                        if blocked { pad } else { source }
                    })
                    .collect();
                let products: Vec<i64> = tokens.iter().zip(MULT[li]).map(|(&t, m)| t * m as i64).collect();
                let mut rolling = products[0];
                let mut out = [0; HEADS];
                for i in 1..4 {
                    rolling ^= products[i];
                    for j in 0..8 {
                        let k = (i - 1) * 8 + j;
                        out[k] = (rolling % primes[k] as i64) as usize + offsets[k];
                    }
                }
                out
            })
            .collect()
    }

    /// A synthetic compressed vocabulary (the real one needs the pack's tokenizer); the hashing does not depend on
    /// which ids share an entry.
    fn synthetic() -> Engram {
        let map = (0..129280u32).map(|i| (i.wrapping_mul(7919) ^ (i >> 3)) % 99092).collect();
        Engram { map, primes: bucket_primes() }
    }

    fn hashes(e: &Engram, li: usize, ids: &[u32]) -> Vec<[usize; HEADS]> {
        (0..ids.len())
            .map(|p| {
                let mut out = [usize::MAX; HEADS];
                let mut next = 0;
                e.hash_row(li, ids, |back| p.checked_sub(back), |head, row| {
                    assert_eq!(head, next, "heads in order");
                    next += 1;
                    out[head] = row;
                });
                assert_eq!(next, HEADS);
                out
            })
            .collect()
    }

    /// Image tokens are DEAD in the n-gram hash (design note §3 "Engram"): a look-back that reaches one is padded
    /// from there on, a row that is one hashes as all padding, and text far from an image hashes as before.
    #[test]
    fn engram_hashes_pad_from_the_first_image_token_like_the_reference() {
        let e = synthetic();
        let img = IMAGE_TOKEN_ID;
        let sequences: [&[u32]; 4] = [
            &[5, 17, img, img, img, 23, 41, 42, img, 9, 10, 11, 12],
            &[img, 3, 4, 5, 6, 7],
            &[1, 2, 3, img],
            &[100, 200, 300, 400, 500, 600],
        ];
        for ids in sequences {
            for li in 0..2 {
                assert_eq!(hashes(&e, li, ids), reference_hashes(&e.map, li, ids), "{ids:?} layer {li}");
            }
        }
        // The text-only hash is the padded-before-start hash of the old code: rows 3.. of a text sequence do not
        // depend on anything before their window, rows 0..3 pad.
        let text = [100, 200, 300, 400, 500, 600];
        let shifted = [9, 9, 9, 400, 500, 600];
        let (a, b) = (hashes(&e, 0, &text), hashes(&e, 0, &shifted));
        assert_ne!(a[3], b[3]);
        assert_eq!(a[5][..8], b[5][..8], "bigrams of rows 5 see only rows 4..5");
        // Row 5 of [.., img, 23, 41] (index 6 of the first sequence) pads from back 2: its trigram equals the one
        // of a sequence that starts at 23.
        let first = hashes(&e, 1, sequences[0]);
        let fresh = hashes(&e, 1, &[23, 41]);
        assert_eq!(first[6], fresh[1]);
        // An image row hashes as all padding wherever it is.
        assert_eq!(first[2], first[4]);
    }

    #[test]
    fn image_row_masks_split_and_append_with_their_rows() {
        let rows = |n: usize, dead: Option<Vec<u8>>| EngramRows {
            prefix: "p".into(),
            records: vec![[[0; ROW_BYTES]; HEADS]; n],
            dead,
        };
        let (a, b) = rows(5, Some(vec![0, 1, 1, 0, 0])).split_at(3);
        assert_eq!((a.records.len(), a.dead.clone()), (3, Some(vec![0, 1, 1])));
        assert_eq!((b.records.len(), b.dead.clone()), (2, None), "a part without image rows has no mask");
        let mut c = rows(2, None);
        c.append(rows(2, Some(vec![1, 0])));
        assert_eq!(c.dead, Some(vec![0, 0, 1, 0]));
        let mut d = rows(2, None);
        d.append(rows(1, None));
        assert_eq!(d.dead, None);
    }

    struct Fixture {
        device: i32,
        ptr: *mut f32,
    }

    impl Fixture {
        fn upload(device: i32, x: &[f32]) -> Self {
            let mut ptr = std::ptr::null_mut();
            assert_eq!(unsafe { ds_alloc_f32(device, &mut ptr, x.len()) }, 0);
            let b = Self { device, ptr };
            assert_eq!(
                unsafe { ds_copy_f32(device, b.ptr, x.as_ptr(), x.len(), 0) },
                0
            );
            b
        }
        fn read(&self, n: usize) -> Vec<f32> {
            let mut x = vec![0.; n];
            assert_eq!(
                unsafe { ds_copy_f32(self.device, x.as_mut_ptr(), self.ptr, n, 1) },
                0
            );
            x
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            unsafe { ds_free(self.device, self.ptr.cast()) };
        }
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to an inference GPU ordinal"]
    fn cuda_engram_matches_signed_nibbles_scales_and_scalar_update() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let batch = 3;
        let records = batch * HEADS;
        let mut bytes = vec![[0u8; ROW_BYTES]; records];
        let mut expected = Vec::new();
        for (i, row) in bytes.iter_mut().enumerate() {
            for (d, b) in row[..128].iter_mut().enumerate() {
                *b = (i * 7 + d * 31) as u8;
            }
            for g in 0..8 {
                let scale = half::f16::from_f32((i as f32 - 17.) / (3. + g as f32));
                row[128 + 2 * g..130 + 2 * g].copy_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let byte = row[g * 16 + j / 2];
                    let nibble = ((byte >> ((j % 2) * 4)) & 15) as i32;
                    expected.push(bf((nibble - 8) as f32 * scale.to_f32()));
                }
            }
        }
        let packed = Fixture::upload(device, &vec![0.; records * ROW_BYTES / 4]);
        let out = Fixture::upload(device, &vec![0.; records * EMBED_DIM]);
        assert_eq!(
            unsafe {
                ds_engram_unpack(
                    device,
                    bytes.as_ptr().cast(),
                    packed.ptr.cast(),
                    out.ptr,
                    records as i32,
                )
            },
            0
        );
        assert_eq!(out.read(expected.len()), expected);
        let values = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| bf(((i * seed % 3931) as f32 - 1701.) / 917.))
                .collect()
        };
        let mut hidden = values(batch * 4 * DIM, 193);
        let kv = values(batch * 5 * DIM, 231);
        let mut q = values(4 * DIM, 511);
        q[..DIM].fill(0.);
        let k = values(4 * DIM, 643);
        let h_dev = Fixture::upload(device, &hidden);
        let kv_dev = Fixture::upload(device, &kv);
        let q_dev = Fixture::upload(device, &q);
        let k_dev = Fixture::upload(device, &k);
        assert_eq!(
            unsafe {
                ds_engram_apply(
                    device,
                    h_dev.ptr,
                    kv_dev.ptr,
                    q_dev.ptr,
                    k_dev.ptr,
                    batch as i32,
                )
            },
            0
        );
        for (h, kv) in hidden
            .as_chunks_mut::<{ 4 * DIM }>()
            .0
            .iter_mut()
            .zip(kv.as_chunks::<{ 5 * DIM }>().0)
        {
            for c in 0..4 {
                let start = c * DIM;
                let (mut hh, mut kk, mut dot) = (0., 0., 0.);
                for j in start..start + DIM {
                    hh += h[j] * h[j];
                    kk += kv[j] * kv[j];
                    dot += h[j] * (q[j] * k[j]) * kv[j];
                }
                dot /= ((hh / DIM as f32 + 1e-20) * (kk / DIM as f32 + 1e-20) * DIM as f32).sqrt();
                let gate = 1. / (1. + (-dot.abs().max(1e-6).sqrt().copysign(dot)).exp());
                for d in 0..DIM {
                    h[start + d] = bf(h[start + d] + gate * kv[4 * DIM + d]);
                }
            }
        }
        assert_eq!(h_dev.read(hidden.len()), hidden);
        Ok(())
    }
}
