//! The vision encoder: the pack's 32-block ViT and the aligner on one GPU, and the merge of an image span's rows into
//! a prompt chunk's residual streams (docs/notes/vision-design-2026-12-16.md §2-§4, §6).
//!
//! - Weights: every encoder tensor is copied once into one pinned host region ([`Encoder::pin`], about 926 MiB);
//!   nothing stays in VRAM. An encode streams the blocks to two device staging buffers (block i + 2 copies while
//!   block i + 1 computes), plus one buffer for the patch embedding and final norm and one for the aligner.
//! - Scratch: every device buffer comes from the runtime's pool ([`Runtime::buffer`]) and is dropped when the encode
//!   returns, except the output. [`Encoder::scratch_peak_bytes`] reports the most bytes held at once by the last
//!   encode (tracked per allocation); [`scratch_estimate`] computes the same number from a plan. The design target
//!   is 512 MiB at 1024 tokens ([`SCRATCH_TARGET`]); the largest 4096-token grids stay under it too (about 452 MiB at
//!   3 x 12279 patches), because the aligner weights are then staged after the ViT instead of during its last
//!   blocks.
//! - Arithmetic: `native/vision.cu`; BF16 tensors between operations exactly where the reference stores them.
//!
//! The model pins it at boot (`WW_VISION=1`) and runs it from `src/model_vision.rs`: one encode per image span, at the
//! first prompt chunk that computes a row of the span, and one merge per chunk and span.
#![allow(dead_code)] // `encode_vit`, `scratch_peak_bytes` and the layout helpers serve the GPU tests

use super::plan::{
    ImagePlan, Preprocessed, SlotType, DOWNSAMPLE, LLM_DIM, PATCH_FEATURES, VIT_DIM, VIT_HEADS, VIT_INTER, VIT_LAYERS,
    VIT_ROPE_DIM, VIT_ROPE_THETA,
};
use crate::runtime::{Dev, Runtime};
use crate::weights::Weights;
use anyhow::{bail, ensure, Context, Result};
use std::{
    cell::Cell,
    ffi::{c_int, c_void, CStr},
    sync::atomic::{AtomicUsize, Ordering},
};

unsafe extern "C" {
    fn ds_vision_error() -> *const std::ffi::c_char;
    fn ds_vision_pin(bytes: usize, out: *mut *mut c_void) -> c_int;
    fn ds_vision_unpin(host: *mut c_void) -> c_int;
    fn ds_vision_stage(device: c_int, slot: c_int, dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn ds_vision_acquire(device: c_int, slot: c_int) -> c_int;
    fn ds_vision_end(device: c_int) -> c_int;
    fn ds_vision_gemm(
        ctx: *mut c_void,
        device: c_int,
        x: *const c_void,
        ldx: c_int,
        w: *const c_void,
        bias: *const c_void,
        y: *mut c_void,
        ldy: c_int,
        rows: c_int,
        input: c_int,
        output: c_int,
    ) -> c_int;
    fn ds_vision_rms_norm(device: c_int, x: *const c_void, weight: *const c_void, out: *mut c_void, rows: c_int)
        -> c_int;
    fn ds_vision_rope(device: c_int, qkv: *mut c_void, table: *const f32, n: c_int) -> c_int;
    fn ds_vision_attention(device: c_int, qkv: *const c_void, out: *mut c_void, n: c_int) -> c_int;
    fn ds_vision_swiglu(device: c_int, hidden: *const c_void, out: *mut c_void, rows: c_int, inter: c_int) -> c_int;
    fn ds_vision_gelu(device: c_int, x: *mut c_void, total: usize) -> c_int;
    fn ds_vision_add(device: c_int, x: *mut c_void, t: *const c_void, total: usize) -> c_int;
    fn ds_vision_unfold(
        device: c_int,
        vit: *const c_void,
        out: *mut c_void,
        n_h: c_int,
        n_w: c_int,
        llm_h: c_int,
        llm_w: c_int,
    ) -> c_int;
    fn ds_vision_merge(
        device: c_int,
        h: *mut c_void,
        h_is_bf16: c_int,
        chunk_row: c_int,
        span_pos: c_int,
        count: c_int,
        llm_h: c_int,
        llm_w: c_int,
        aligner: *const c_void,
        start: *const c_void,
        end: *const c_void,
        newline: *const c_void,
    ) -> c_int;
}

pub(super) fn checked(code: c_int, op: &str) -> Result<()> {
    if code != 0 {
        let message = unsafe { CStr::from_ptr(ds_vision_error()) }.to_string_lossy();
        bail!("{op}: {message}");
    }
    Ok(())
}

/// Most ViT patches one image may have: at the largest token budget (`WW_IMAGE_MAX_TOKENS` 4096) a span holds at
/// most 4093 aligner rows (one grid row of 4093 plus its newline and the two delimiters), each 3 x 3 patches.
pub const MAX_PATCHES: usize = DOWNSAMPLE * DOWNSAMPLE * 4093;
/// The design's scratch target (design note §6, at 1024 tokens). The aligner weights are staged during the last
/// ViT blocks only while that keeps the peak under it; otherwise after the ViT, when its buffers are gone.
pub const SCRATCH_TARGET: usize = 512 << 20;
/// Rows of one MLP pass: the 5632-wide hidden state is computed in row chunks to bound the scratch.
const MLP_ROWS: usize = 2048;
/// RMSNorm epsilon of the ViT (`vision.py`).
pub const VIT_NORM_EPS: f32 = 1e-6;
/// Tensors start on this boundary in the pinned region and in the staging buffers.
const ALIGN: usize = 256;
/// Staging slots (`native/vision.cu`): blocks alternate between 0 and 1.
const SLOT_HEAD: c_int = 2;
const SLOT_ALIGNER: c_int = 3;

/// Where each encoder tensor sits in the pinned region (byte offsets). The 32 blocks share one internal layout
/// (`block`), so one block is one contiguous copy into a staging buffer.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    /// Patch embedding, its bias and the final norm: one region (offsets relative to `head.start`).
    pub head: Region<3>,
    /// Block 0 starts here; block i at `blocks + i * block.bytes`.
    pub blocks: usize,
    /// norm1, wqkv, wqkv bias, wo, wo bias, norm2, w1, w2 (relative to the block start).
    pub block: Region<8>,
    /// aligner w1, w1 bias, w2, w2 bias (relative to `aligner.start`).
    pub aligner: Region<4>,
    /// `image_start`, `image_end`, `image_newline` (absolute).
    pub delimiters: [usize; 3],
    /// Every tensor's name, absolute offset and bytes, in copy order.
    pub tensors: Vec<(String, usize, usize)>,
    pub total: usize,
}

/// A run of tensors copied together: start, aligned bytes, and each tensor's offset from the start.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Region<const N: usize> {
    pub start: usize,
    pub bytes: usize,
    pub at: [usize; N],
}

/// The tensors of one block with their shapes (`vision.py` `Block`).
fn block_tensors(i: usize) -> [(String, Vec<usize>); 8] {
    let p = format!("vision.blocks.{i}");
    [
        (format!("{p}.norm1.weight"), vec![VIT_DIM]),
        (format!("{p}.attn.wqkv.weight"), vec![3 * VIT_DIM, VIT_DIM]),
        (format!("{p}.attn.wqkv.bias"), vec![3 * VIT_DIM]),
        (format!("{p}.attn.wo.weight"), vec![VIT_DIM, VIT_DIM]),
        (format!("{p}.attn.wo.bias"), vec![VIT_DIM]),
        (format!("{p}.norm2.weight"), vec![VIT_DIM]),
        (format!("{p}.mlp.w1.weight"), vec![2 * VIT_INTER, VIT_DIM]),
        (format!("{p}.mlp.w2.weight"), vec![VIT_DIM, VIT_INTER]),
    ]
}

fn head_tensors() -> [(String, Vec<usize>); 3] {
    [
        ("vision.patch_embed.proj.weight".into(), vec![VIT_DIM, PATCH_FEATURES]),
        ("vision.patch_embed.proj.bias".into(), vec![VIT_DIM]),
        ("vision.norm.weight".into(), vec![VIT_DIM]),
    ]
}

fn aligner_tensors() -> [(String, Vec<usize>); 4] {
    let unfolded = DOWNSAMPLE * DOWNSAMPLE * VIT_DIM;
    [
        ("aligner.w1.weight".into(), vec![LLM_DIM, unfolded]),
        ("aligner.w1.bias".into(), vec![LLM_DIM]),
        ("aligner.w2.weight".into(), vec![LLM_DIM, LLM_DIM]),
        ("aligner.w2.bias".into(), vec![LLM_DIM]),
    ]
}

const DELIMITERS: [&str; 3] = ["image_start", "image_end", "image_newline"];

/// Places tensors one after another, each on an [`ALIGN`] boundary, checking dtype and shape.
struct Builder<F> {
    lookup: F,
    cursor: usize,
    tensors: Vec<(String, usize, usize)>,
}

impl<F: Fn(&str) -> Result<(String, Vec<usize>)>> Builder<F> {
    fn place(&mut self, name: &str, shape: &[usize]) -> Result<usize> {
        let (dtype, actual) = (self.lookup)(name).with_context(|| format!("vision encoder tensor {name}"))?;
        ensure!(dtype == "BF16", "vision encoder tensor {name}: dtype {dtype}, expected BF16");
        ensure!(actual == shape, "vision encoder tensor {name}: shape {actual:?}, expected {shape:?}");
        let bytes = 2 * shape.iter().product::<usize>();
        let at = self.cursor;
        self.tensors.push((name.to_owned(), at, bytes));
        self.cursor = (at + bytes).next_multiple_of(ALIGN);
        Ok(at)
    }
    fn region<const N: usize>(&mut self, list: [(String, Vec<usize>); N]) -> Result<Region<N>> {
        let start = self.cursor;
        let mut at = [0; N];
        for (slot, (name, shape)) in at.iter_mut().zip(&list) {
            *slot = self.place(name, shape)? - start;
        }
        Ok(Region { start, bytes: self.cursor - start, at })
    }
}

/// The reference shape of every encoder tensor, by name.
pub(crate) fn reference_shapes() -> std::collections::HashMap<String, Vec<usize>> {
    let mut map: std::collections::HashMap<String, Vec<usize>> = head_tensors().into_iter().collect();
    for i in 0..VIT_LAYERS {
        map.extend(block_tensors(i));
    }
    map.extend(aligner_tensors());
    map.extend(DELIMITERS.map(|n| (n.to_owned(), vec![LLM_DIM])));
    map
}

impl Layout {
    /// The layout of a pack with the reference shapes ([`Encoder::pin`] refuses any other).
    pub(crate) fn reference() -> &'static Layout {
        static LAYOUT: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
        LAYOUT.get_or_init(|| {
            let shapes = reference_shapes();
            Layout::new(|name| Ok(("BF16".to_owned(), shapes.get(name).context("unknown tensor")?.clone())))
                .expect("reference vision layout")
        })
    }

    /// Bytes [`Encoder::encode`] requests while the ViT blocks run on `n` patches (staging, residual, rotary table,
    /// qkv, attention output, one MLP row chunk), without the aligner weights.
    pub(crate) fn vit_scratch(&self, n: usize) -> usize {
        self.head.bytes + 2 * self.block.bytes + n * (2 * VIT_DIM + 2 * VIT_ROPE_DIM * 4 + 6 * VIT_DIM + 2 * VIT_DIM)
            + n.min(MLP_ROWS) * (2 * 2 * VIT_INTER + 2 * VIT_INTER)
    }

    /// Whether the aligner weights are staged during the ViT (overlapped) for `n` patches.
    pub(crate) fn early_aligner(&self, n: usize) -> bool {
        self.vit_scratch(n) + self.aligner.bytes <= SCRATCH_TARGET
    }

    /// The peak of the bytes an encode requests (what [`Encoder::scratch_peak_bytes`] reports) for `plan`.
    pub(crate) fn scratch(&self, plan: &ImagePlan, with_aligner: bool) -> usize {
        let (n, rows) = (plan.patches(), plan.image_rows());
        let embed = self.head.bytes + 2 * self.block.bytes + n * 2 * VIT_DIM + n * 2 * PATCH_FEATURES;
        let vit = self.vit_scratch(n);
        if !with_aligner {
            return embed.max(vit);
        }
        let blocks = if self.early_aligner(n) { vit + self.aligner.bytes } else { vit };
        // After the ViT: the aligner weights, the ViT output, then unfold -> w1 -> w2 (each input dropped after use).
        let unfolded = rows * 2 * DOWNSAMPLE * DOWNSAMPLE * VIT_DIM;
        let wide = rows * 2 * LLM_DIM;
        let aligner = self.aligner.bytes + (n * 2 * VIT_DIM + unfolded).max(unfolded + wide).max(2 * wide);
        embed.max(blocks).max(aligner)
    }

    /// The layout for a pack whose tensors `lookup` describes (`(dtype, shape)` by name). Every tensor must be BF16
    /// with the reference shape.
    pub(crate) fn new(lookup: impl Fn(&str) -> Result<(String, Vec<usize>)>) -> Result<Self> {
        let mut b = Builder { lookup, cursor: 0, tensors: Vec::new() };
        let head = b.region(head_tensors())?;
        let block = b.region(block_tensors(0))?;
        let blocks = block.start;
        for i in 1..VIT_LAYERS {
            // Identical shapes give identical internal offsets: one copy per block, at a fixed stride.
            let next = b.region(block_tensors(i))?;
            ensure!(next.at == block.at && next.start == blocks + i * block.bytes, "vision block {i}: layout differs");
        }
        let aligner = b.region(aligner_tensors())?;
        let mut delimiters = [0; 3];
        for (slot, name) in delimiters.iter_mut().zip(DELIMITERS) {
            *slot = b.place(name, &[LLM_DIM])?;
        }
        Ok(Self { head, blocks, block, aligner, delimiters, total: b.cursor, tensors: b.tensors })
    }
}

/// The 2-D rotary table of a `n_h x n_w` patch grid: `[2][n][32]` F32, cos then sin (`get_vision_cos_sin`).
/// Position p = (row, col) in reading order; index j < 16 rotates with `row * inv_freq[j]`, j >= 16 with
/// `col * inv_freq[j - 16]`; `inv_freq[k] = 1 / theta^(2k / 32)`, all in F32 like the reference.
pub(crate) fn rope_table(n_h: usize, n_w: usize) -> Vec<f32> {
    let half = VIT_ROPE_DIM / 2;
    let inv_freq: Vec<f32> =
        (0..half).map(|k| 1.0f32 / VIT_ROPE_THETA.powf((2 * k) as f32 / VIT_ROPE_DIM as f32)).collect();
    let n = n_h * n_w;
    let mut table = vec![0f32; 2 * n * VIT_ROPE_DIM];
    for p in 0..n {
        let (row, col) = ((p / n_w) as f32, (p % n_w) as f32);
        for j in 0..VIT_ROPE_DIM {
            let freq = if j < half { row * inv_freq[j] } else { col * inv_freq[j - half] };
            table[p * VIT_ROPE_DIM + j] = freq.cos();
            table[(n + p) * VIT_ROPE_DIM + j] = freq.sin();
        }
    }
    table
}

/// The ViT patch (flat index) behind feature `f` of aligner input row `r` (`F.unfold` order: `f = c * 9 + ky * 3 +
/// kx`), with its channel; `None` in the zero padding. Mirrors `unfold3` in `native/vision.cu`.
pub(crate) fn unfold_source(r: usize, f: usize, n_h: usize, n_w: usize, llm_w: usize) -> Option<(usize, usize)> {
    let (by, bx) = (r / llm_w, r % llm_w);
    let (c, k) = (f / 9, f % 9);
    let (y, x) = (by * 3 + k / 3, bx * 3 + k % 3);
    (y < n_h && x < n_w).then_some((y * n_w + x, c))
}

/// The part of an image span inside a prompt chunk: chunk rows `[chunk_row, chunk_row + count)` hold span positions
/// `[span_pos, span_pos + count)`. `None` when they do not meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Overlap {
    pub chunk_row: usize,
    pub span_pos: usize,
    pub count: usize,
}

pub fn overlap(chunk_pos: usize, chunk_rows: usize, span_start: usize, span_len: usize) -> Option<Overlap> {
    let first = chunk_pos.max(span_start);
    let end = (chunk_pos + chunk_rows).min(span_start + span_len);
    (first < end).then(|| Overlap { chunk_row: first - chunk_pos, span_pos: first - span_start, count: end - first })
}

/// What the merge kernel writes at span position `i`: the slot type and, for IMAGE, the aligner row. The same
/// arithmetic as `merge` in `native/vision.cu` (the CPU tests check it against [`ImagePlan::slot`]).
pub(crate) fn merge_source(plan: &ImagePlan, i: usize) -> (SlotType, Option<usize>) {
    let w = plan.n_llm_w;
    if i == 0 {
        (SlotType::Start, None)
    } else if i + 1 == plan.tokens() {
        (SlotType::End, None)
    } else {
        let (r, c) = ((i - 1) / (w + 1), (i - 1) % (w + 1));
        if c == w { (SlotType::NewLine, None) } else { (SlotType::Image, Some(r * w + c)) }
    }
}

/// Scatter the part of one image span that lies in a prompt chunk into the chunk's residual streams `h`
/// (`chunk_rows` rows of 4 x 5120, F32 or BF16 as `h_bf16` says), on `device`'s stream: IMAGE positions take
/// `aligner` rows (BF16, `plan.image_rows()` x 5120, device memory), the delimiters the three BF16 vectors
/// (device-readable: device memory or the encoder's mapped pinned region). Returns the merged overlap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_raw(
    device: i32,
    h: *mut c_void,
    h_bf16: bool,
    chunk_pos: usize,
    chunk_rows: usize,
    span_start: usize,
    plan: &ImagePlan,
    aligner: *const c_void,
    delimiters: [*const c_void; 3],
) -> Result<Option<Overlap>> {
    let Some(o) = overlap(chunk_pos, chunk_rows, span_start, plan.tokens()) else {
        return Ok(None);
    };
    // One grid row of blocks per merged row (CUDA's grid y limit).
    ensure!(o.count <= 65535, "merge of {} rows in one call", o.count);
    checked(
        unsafe {
            ds_vision_merge(
                device,
                h,
                h_bf16.into(),
                o.chunk_row.try_into()?,
                o.span_pos.try_into()?,
                o.count.try_into()?,
                plan.n_llm_h.try_into()?,
                plan.n_llm_w.try_into()?,
                aligner,
                delimiters[0],
                delimiters[1],
                delimiters[2],
            )
        },
        "merge image rows",
    )?;
    Ok(Some(o))
}

/// The peak device bytes [`Encoder::encode`] requests for an image of this plan (the accounting of
/// [`Encoder::scratch_peak_bytes`]; the pool's size classes may round each buffer up by at most 19 %).
pub fn scratch_estimate(plan: &ImagePlan) -> usize {
    Layout::reference().scratch(plan, true)
}

/// Check that a plan's grids agree with each other and with the patch data.
pub(crate) fn validate(image: &Preprocessed) -> Result<()> {
    let p = &image.plan;
    ensure!(p.n_vit_h > 0 && p.n_vit_w > 0, "empty image grid");
    ensure!(
        p.n_llm_h == p.n_vit_h.div_ceil(DOWNSAMPLE) && p.n_llm_w == p.n_vit_w.div_ceil(DOWNSAMPLE),
        "image plan: LLM grid {}x{} does not match the ViT grid {}x{}",
        p.n_llm_h,
        p.n_llm_w,
        p.n_vit_h,
        p.n_vit_w
    );
    ensure!(p.patches() <= MAX_PATCHES, "image of {} patches over the limit {MAX_PATCHES}", p.patches());
    ensure!(
        image.patches.len() == p.patches() * PATCH_FEATURES,
        "image patches: {} values for a {}x{} grid",
        image.patches.len(),
        p.n_vit_h,
        p.n_vit_w
    );
    Ok(())
}

/// Live and peak scratch bytes of one encode.
#[derive(Default)]
struct Scratch {
    live: Cell<usize>,
    peak: Cell<usize>,
}

/// A pooled device buffer counted in [`Scratch`] until it is dropped (or handed out with [`Buf::into_dev`]).
struct Buf<'s> {
    dev: Option<Dev>,
    ptr: *mut c_void,
    bytes: usize,
    scratch: &'s Scratch,
}

impl Buf<'_> {
    fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    fn into_dev(mut self) -> Dev {
        self.dev.take().unwrap()
    }
}

impl Drop for Buf<'_> {
    fn drop(&mut self) {
        self.scratch.live.set(self.scratch.live.get() - self.bytes);
    }
}

impl Scratch {
    /// A buffer of `bytes` (rounded up to whole F32 slots).
    fn alloc(&self, rt: &mut Runtime, bytes: usize) -> Result<Buf<'_>> {
        let mut dev = rt.buffer(bytes.div_ceil(4))?;
        let bytes = dev.len() * 4;
        let ptr = dev.as_mut_ptr().cast();
        self.live.set(self.live.get() + bytes);
        self.peak.set(self.peak.get().max(self.live.get()));
        Ok(Buf { dev: Some(dev), ptr, bytes, scratch: self })
    }
    /// A buffer holding `data` (uploaded through the runtime's F32 path).
    fn upload(&self, rt: &mut Runtime, data: &[f32]) -> Result<Buf<'_>> {
        let mut dev = rt.to_device(data)?;
        let bytes = dev.len() * 4;
        let ptr = dev.as_mut_ptr().cast();
        self.live.set(self.live.get() + bytes);
        self.peak.set(self.peak.get().max(self.live.get()));
        Ok(Buf { dev: Some(dev), ptr, bytes, scratch: self })
    }
}

/// BF16 bit patterns packed two per F32 slot (little-endian: element 2k in the low half), for the F32 upload path.
pub(crate) fn pack_bf16(bits: &[u16]) -> Vec<f32> {
    bits.chunks(2)
        .map(|p| f32::from_bits(u32::from(p[0]) | u32::from(*p.get(1).unwrap_or(&0)) << 16))
        .collect()
}

/// The inverse of [`pack_bf16`]: `n` BF16 bit patterns from F32 slots read back from the device.
pub(crate) fn unpack_bf16(slots: &[f32], n: usize) -> Vec<u16> {
    let mut out: Vec<u16> =
        slots.iter().flat_map(|v| [(v.to_bits() & 0xffff) as u16, (v.to_bits() >> 16) as u16]).collect();
    out.truncate(n);
    out
}

/// Waits the compute stream on every issued staging copy when dropped (`ds_vision_end`), so the staging buffers,
/// dropped after it, return to the pool in stream order on the error paths too.
struct EndGuard(i32);
impl Drop for EndGuard {
    fn drop(&mut self) {
        if let Err(error) = checked(unsafe { ds_vision_end(self.0) }, "vision encoder: join the staging copies") {
            eprintln!("{error:#}");
        }
    }
}

/// The pinned encoder weights; see the module documentation.
pub struct Encoder {
    /// Base of the pinned region (host pointer; the device pointer under UVA).
    host: *mut u8,
    layout: Layout,
    last_peak: AtomicUsize,
}

// The pinned region is written once in `pin` and only read afterwards (by copies and kernels).
unsafe impl Send for Encoder {}
unsafe impl Sync for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        let _ = checked(unsafe { ds_vision_unpin(self.host.cast()) }, "unpin vision encoder");
    }
}

impl Encoder {
    /// Copy every ViT, aligner and delimiter tensor of the pack into one pinned host region (shapes and dtypes
    /// checked against the reference).
    pub fn pin(weights: &Weights) -> Result<Encoder> {
        let layout = Layout::new(|name| {
            let t = weights.tensor(name)?;
            Ok((t.dtype.to_owned(), t.shape.to_vec()))
        })?;
        let started = std::time::Instant::now();
        let mut host = std::ptr::null_mut();
        checked(unsafe { ds_vision_pin(layout.total, &mut host) }, "pin vision encoder weights")?;
        let encoder = Encoder { host: host.cast(), layout, last_peak: AtomicUsize::new(0) };
        for (name, offset, bytes) in &encoder.layout.tensors {
            let t = weights.tensor(name)?;
            ensure!(t.data.len() == *bytes, "vision encoder tensor {name}: {} bytes", t.data.len());
            // SAFETY: the region holds `layout.total` bytes; the layout keeps tensors inside it and disjoint.
            unsafe { std::ptr::copy_nonoverlapping(t.data.as_ptr(), encoder.host.add(*offset), *bytes) };
        }
        eprintln!(
            "vision encoder weights pinned: {:.0} MiB ({} tensors) in {:.1} s",
            encoder.layout.total as f64 / (1u64 << 20) as f64,
            encoder.layout.tensors.len(),
            started.elapsed().as_secs_f64()
        );
        Ok(encoder)
    }

    /// Bytes of the pinned region.
    pub fn pinned_bytes(&self) -> usize {
        self.layout.total
    }

    /// The most device bytes the last [`Encoder::encode`] held at once: the sum of the live pooled buffers it
    /// requested (the output included), at their requested sizes. The pool's size classes (`WW_POOL_CLASSES=1`)
    /// may round each up by at most 19 %; the GPU test also samples `cudaMemGetInfo`.
    pub fn scratch_peak_bytes(&self) -> usize {
        self.last_peak.load(Ordering::Relaxed)
    }

    /// The three delimiter vectors as device-readable pointers (mapped pinned memory).
    pub(crate) fn delimiters(&self) -> [*const c_void; 3] {
        self.layout.delimiters.map(|at| unsafe { self.host.add(at) }.cast_const().cast())
    }

    fn at(&self, offset: usize) -> *const c_void {
        unsafe { self.host.add(offset) }.cast_const().cast()
    }

    /// Encode one image on the runtime's current device: `plan.image_rows()` aligner rows x 5120, BF16 (a `Dev` of
    /// `image_rows * 2560` F32 slots).
    pub fn encode(&self, rt: &mut Runtime, image: &Preprocessed) -> Result<Dev> {
        self.run(rt, image, true)
    }

    /// The final-normed ViT output only (`n_vit_h * n_vit_w` rows x 1024, BF16): a debugging and test stage.
    pub(crate) fn encode_vit(&self, rt: &mut Runtime, image: &Preprocessed) -> Result<Dev> {
        self.run(rt, image, false)
    }

    fn run(&self, rt: &mut Runtime, image: &Preprocessed, aligner: bool) -> Result<Dev> {
        validate(image)?;
        ensure!(!crate::decode_graph::capturing(), "vision encode inside a decode graph recording");
        let _caller = crate::scratch_recovery::caller("vision-encode");
        let scratch = Scratch::default();
        let out = self.run_with(rt, image, aligner, &scratch);
        self.last_peak.store(scratch.peak.get(), Ordering::Relaxed);
        out
    }

    fn run_with(&self, rt: &mut Runtime, image: &Preprocessed, with_aligner: bool, scratch: &Scratch) -> Result<Dev> {
        let plan = &image.plan;
        let n = plan.patches();
        let device = rt.device;
        let ctx = rt.dense_context();
        let ni: c_int = n.try_into()?;
        let l = &self.layout;
        let early_aligner = with_aligner && l.early_aligner(n);
        // Copy destinations are declared before `_end` so that, also on an error path, they drop after it has
        // queued the join of the copies. Dropped earlier on purpose only after an `acquire` of their last copy.
        let head = scratch.alloc(rt, l.head.bytes)?;
        let slots = [scratch.alloc(rt, l.block.bytes)?, scratch.alloc(rt, l.block.bytes)?];
        let mut aligner_stage: Option<Buf> = None;
        let _end = EndGuard(device);
        let stage = |slot: c_int, dst: *mut c_void, offset: usize, bytes: usize| -> Result<()> {
            checked(unsafe { ds_vision_stage(device, slot, dst, self.at(offset), bytes) }, "stage vision weights")
        };
        let acquire = |slot: c_int| checked(unsafe { ds_vision_acquire(device, slot) }, "wait for vision weights");
        let block_offset = |i: usize| l.blocks + i * l.block.bytes;
        stage(SLOT_HEAD, head.ptr(), l.head.start, l.head.bytes)?;
        for (i, slot) in slots.iter().enumerate() {
            stage(i as c_int, slot.ptr(), block_offset(i), l.block.bytes)?;
        }
        let gemm = |x: *const c_void,
                    ldx: usize,
                    w: *const c_void,
                    bias: *const c_void,
                    y: *mut c_void,
                    ldy: usize,
                    rows: usize,
                    input: usize,
                    output: usize|
         -> Result<()> {
            checked(
                unsafe {
                    ds_vision_gemm(
                        ctx,
                        device,
                        x,
                        ldx.try_into()?,
                        w,
                        bias,
                        y,
                        ldy.try_into()?,
                        rows.try_into()?,
                        input.try_into()?,
                        output.try_into()?,
                    )
                },
                "vision GEMM",
            )
        };
        let in_slot = |buf: &Buf, at: usize| -> *const c_void { unsafe { buf.ptr().cast::<u8>().add(at) }.cast_const().cast() };
        let row_ptr = |buf: &Buf, row: usize, width: usize| unsafe { buf.ptr().cast::<u8>().add(row * width * 2) }.cast::<c_void>();

        // Patch embedding: the patches ([n, 588] BF16, `[c][dy][dx]` per row) are the GEMM input as they are.
        let x = scratch.alloc(rt, n * VIT_DIM * 2)?;
        {
            let patches = scratch.upload(rt, &pack_bf16(&image.patches))?;
            acquire(SLOT_HEAD)?;
            gemm(
                patches.ptr(),
                PATCH_FEATURES,
                in_slot(&head, l.head.at[0]),
                in_slot(&head, l.head.at[1]),
                x.ptr(),
                VIT_DIM,
                n,
                PATCH_FEATURES,
                VIT_DIM,
            )?;
        }
        // Per block, three [n]-row buffers besides `x`: `qkv` (3072 wide; its first n x 1024 elements also take the
        // wo and w2 outputs once attention has read it) and `att` (norm outputs and the attention output).
        let rope = scratch.upload(rt, &rope_table(plan.n_vit_h, plan.n_vit_w))?;
        let qkv = scratch.alloc(rt, n * 3 * VIT_DIM * 2)?;
        let att = scratch.alloc(rt, n * VIT_DIM * 2)?;
        let mlp_rows = n.min(MLP_ROWS);
        let hidden = scratch.alloc(rt, mlp_rows * 2 * VIT_INTER * 2)?;
        let gated = scratch.alloc(rt, mlp_rows * VIT_INTER * 2)?;
        let elements = n * VIT_DIM;
        for i in 0..VIT_LAYERS {
            let w = &slots[i % 2];
            let at = |k: usize| in_slot(w, l.block.at[k]);
            acquire((i % 2) as c_int)?;
            // x = x + wo(attention(rope(wqkv(norm1(x)))))
            checked(unsafe { ds_vision_rms_norm(device, x.ptr(), at(0), att.ptr(), ni) }, "vision norm1")?;
            gemm(att.ptr(), VIT_DIM, at(1), at(2), qkv.ptr(), 3 * VIT_DIM, n, VIT_DIM, 3 * VIT_DIM)?;
            checked(unsafe { ds_vision_rope(device, qkv.ptr(), rope.ptr().cast(), ni) }, "vision rotary")?;
            checked(unsafe { ds_vision_attention(device, qkv.ptr(), att.ptr(), ni) }, "vision attention")?;
            gemm(att.ptr(), VIT_DIM, at(3), at(4), qkv.ptr(), VIT_DIM, n, VIT_DIM, VIT_DIM)?;
            checked(unsafe { ds_vision_add(device, x.ptr(), qkv.ptr(), elements) }, "vision residual")?;
            // x = x + w2(silu(gate) * up), gate | up = w1(norm2(x)), in row chunks
            checked(unsafe { ds_vision_rms_norm(device, x.ptr(), at(5), att.ptr(), ni) }, "vision norm2")?;
            for r0 in (0..n).step_by(MLP_ROWS) {
                let rows = (n - r0).min(MLP_ROWS);
                gemm(row_ptr(&att, r0, VIT_DIM), VIT_DIM, at(6), std::ptr::null(), hidden.ptr(), 2 * VIT_INTER, rows,
                     VIT_DIM, 2 * VIT_INTER)?;
                checked(
                    unsafe { ds_vision_swiglu(device, hidden.ptr(), gated.ptr(), rows.try_into()?, VIT_INTER as c_int) },
                    "vision SwiGLU",
                )?;
                gemm(gated.ptr(), VIT_INTER, at(7), std::ptr::null(), row_ptr(&qkv, r0, VIT_DIM), VIT_DIM, rows,
                     VIT_INTER, VIT_DIM)?;
            }
            checked(unsafe { ds_vision_add(device, x.ptr(), qkv.ptr(), elements) }, "vision residual")?;
            // Block i + 2 into the slot block i just used: the copy waits for the kernels queued above.
            if i + 2 < VIT_LAYERS {
                stage((i % 2) as c_int, w.ptr(), block_offset(i + 2), l.block.bytes)?;
            }
            if early_aligner && i + 2 == VIT_LAYERS - 1 {
                let buf = scratch.alloc(rt, l.aligner.bytes)?;
                stage(SLOT_ALIGNER, buf.ptr(), l.aligner.start, l.aligner.bytes)?;
                aligner_stage = Some(buf);
            }
        }
        // Every block copy has been acquired: the slots may go back to the pool in stream order.
        drop((slots, hidden, gated, qkv, rope));
        checked(unsafe { ds_vision_rms_norm(device, x.ptr(), in_slot(&head, l.head.at[2]), att.ptr(), ni) }, "vision norm")?;
        drop((x, head));
        let vit = att;
        if !with_aligner {
            return Ok(vit.into_dev());
        }
        if !early_aligner {
            let buf = scratch.alloc(rt, l.aligner.bytes)?;
            stage(SLOT_ALIGNER, buf.ptr(), l.aligner.start, l.aligner.bytes)?;
            aligner_stage = Some(buf);
        }

        // Aligner: unfold 3 x 3 (zero padded), w1 + bias, GELU, w2 + bias.
        let rows = plan.image_rows();
        let unfolded_dim = DOWNSAMPLE * DOWNSAMPLE * VIT_DIM;
        let unfolded = scratch.alloc(rt, rows * unfolded_dim * 2)?;
        checked(
            unsafe {
                ds_vision_unfold(
                    device,
                    vit.ptr(),
                    unfolded.ptr(),
                    plan.n_vit_h.try_into()?,
                    plan.n_vit_w.try_into()?,
                    plan.n_llm_h.try_into()?,
                    plan.n_llm_w.try_into()?,
                )
            },
            "vision unfold",
        )?;
        drop(vit);
        let a = aligner_stage.as_ref().context("aligner weights not staged")?;
        let at = |k: usize| in_slot(a, l.aligner.at[k]);
        acquire(SLOT_ALIGNER)?;
        let mid = scratch.alloc(rt, rows * LLM_DIM * 2)?;
        gemm(unfolded.ptr(), unfolded_dim, at(0), at(1), mid.ptr(), LLM_DIM, rows, unfolded_dim, LLM_DIM)?;
        drop(unfolded);
        checked(unsafe { ds_vision_gelu(device, mid.ptr(), rows * LLM_DIM) }, "vision GELU")?;
        let out = scratch.alloc(rt, rows * LLM_DIM * 2)?;
        gemm(mid.ptr(), LLM_DIM, at(2), at(3), out.ptr(), LLM_DIM, rows, LLM_DIM, LLM_DIM)?;
        Ok(out.into_dev())
    }

    /// Merge the part of an image span that lies in a prompt chunk into the chunk's residual streams `h`
    /// (`chunk_rows` rows from prompt position `chunk_pos`; F32 or BF16 streams, told apart by `h`'s size). The
    /// span starts at prompt position `span_start` and follows `plan`; `aligner_rows` is this image's
    /// [`Encoder::encode`] output on the same device. A chunk that does not meet the span is left alone.
    #[allow(clippy::too_many_arguments)]
    pub fn merge(
        &self,
        rt: &mut Runtime,
        h: &mut Dev,
        chunk_pos: usize,
        chunk_rows: usize,
        span_start: usize,
        plan: &ImagePlan,
        aligner_rows: &Dev,
    ) -> Result<()> {
        let h_bf16 = match h.len() {
            len if len == chunk_rows * 4 * LLM_DIM => false,
            len if len == chunk_rows * 2 * LLM_DIM => true,
            len => bail!("merge: {len} stream slots for {chunk_rows} rows"),
        };
        ensure!(aligner_rows.len() * 2 == plan.image_rows() * LLM_DIM, "merge: aligner rows do not match the plan");
        ensure!(
            h.device() == rt.device && aligner_rows.device() == rt.device,
            "merge: streams and aligner rows must be on the current device"
        );
        merge_raw(
            rt.device,
            h.as_mut_ptr().cast(),
            h_bf16,
            chunk_pos,
            chunk_rows,
            span_start,
            plan,
            aligner_rows.as_ptr().cast(),
            self.delimiters(),
        )?;
        Ok(())
    }
}

// `native/vision.cu` hard-codes the ViT geometry: 16 heads of 64, a rotary half of 32 (one rotary thread per head
// and pair: 512 per row).
const _: () = assert!(VIT_HEADS * VIT_ROPE_DIM == 512 && VIT_ROPE_DIM == 32 && VIT_DIM == 1024);

#[cfg(test)]
#[path = "encoder_tests.rs"]
mod tests;
