//! Private diagnostics for the serial 1648/1839-token checkpoint parity replay.
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

mod gemm;
mod rows;
pub(crate) use gemm::DenseDispatch;
use rows::Row;
pub(crate) use rows::RowSpan;

const PRODUCER: usize = 1648;
const CONSUMER: usize = 1839;
const LONGER_CONSUMER: usize = 2576;
pub(crate) const PREFIX_ROWS: usize = 128;
const VOCAB: usize = 129280;

pub(crate) fn trace(prompt: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    matches!(prompt, PRODUCER | CONSUMER)
        && *ON.get_or_init(|| std::env::var("DS4_PARITY_TRACE").as_deref() == Ok("1"))
}

/// Independent of the Round 55 trace, which can log numeric values and IDs.
pub(crate) fn row_trace(prompt: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    matches!(prompt, PRODUCER | CONSUMER | LONGER_CONSUMER)
        && *ON.get_or_init(|| std::env::var("DS4_PARITY_ROW_TRACE").as_deref() == Ok("1"))
}

#[derive(Clone, Copy)]
pub(crate) struct Step {
    pub(crate) prompt: usize,
    pub(crate) pos: usize,
    pub(crate) mapped_rows: bool,
}

pub(crate) fn row_projection_range(
    name: &str,
) -> Option<(usize, &'static str, &'static std::ffi::CStr)> {
    Some(match name {
        "layers.1.attn.wkv.weight" => (1, "window_wkv", c"parity_layer1_window_wkv"),
        "layers.2.attn.compressor.wkv.weight" => {
            (2, "compressor_wkv", c"parity_layer2_compressor_wkv")
        }
        "layers.2.attn.compressor.wgate.weight" => {
            (2, "compressor_wgate", c"parity_layer2_compressor_wgate")
        }
        _ => return None,
    })
}

const COMPRESSOR_ROWS: usize = 1792;

fn compressor_name(name: &str) -> bool {
    matches!(
        name,
        "layers.2.attn.compressor.wkv.weight" | "layers.2.attn.compressor.wgate.weight"
    )
}

pub(crate) fn projection_name(name: &str) -> bool {
    compressor_name(name) || name == "layers.2.attn.indexer.wk.weight"
}

pub(crate) fn pad_config(packed: bool) -> Result<bool> {
    let value = std::env::var_os("DS4_PARITY_COMPRESSOR_PAD_ROWS");
    validate_pad_config(
        value.as_deref(),
        packed,
        std::env::var("DS4_PREFILL_BLAS").as_deref() == Ok("1"),
        std::env::var("DS4_PARITY_STABLE_COMPRESSOR").as_deref() == Ok("1"),
    )
}

fn validate_pad_config(
    value: Option<&std::ffi::OsStr>,
    packed: bool,
    blas: bool,
    stable: bool,
) -> Result<bool> {
    let Some(value) = value else { return Ok(false) };
    ensure!(
        value == "1792",
        "DS4_PARITY_COMPRESSOR_PAD_ROWS expects 1792 (unset to disable)"
    );
    ensure!(
        packed && blas,
        "DS4_PARITY_COMPRESSOR_PAD_ROWS requires packed dense weights and DS4_PREFILL_BLAS=1"
    );
    ensure!(
        !stable,
        "DS4_PARITY_COMPRESSOR_PAD_ROWS conflicts with DS4_PARITY_STABLE_COMPRESSOR=1"
    );
    Ok(true)
}

/// Physical (row count, row offset) in the frozen cold consumer's first
/// projection. All other prompts/chunks keep their ordinary geometry.
pub(crate) fn projection_geometry(
    pad: bool,
    name: &str,
    step: Option<(usize, usize)>,
    target_prefill: bool,
    rows: usize,
    mode: i32,
) -> (usize, usize) {
    if pad && target_prefill && mode == 6 && compressor_name(name) {
        if let Some((prompt, pos)) = step {
            let selected = matches!(
                (prompt, pos, rows),
                (PRODUCER | CONSUMER, 0, 1600) | (CONSUMER, 1600, 192)
            );
            if selected
                && pos
                    .checked_add(rows)
                    .is_some_and(|end| end <= COMPRESSOR_ROWS)
            {
                return (COMPRESSOR_ROWS, pos);
            }
        }
    }
    (rows, 0)
}

pub(crate) fn layer2_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_PARITY_LAYER2").as_deref() == Ok("1"))
}

/// Affects only the existing packed BF16 stable-dot executor on wide target
/// prefill calls. The native growth estimator and launch must see the same flag.
pub(crate) fn stable_projection(name: &str, target_prefill: bool, batch: usize, mode: i32) -> bool {
    if !target_prefill || batch <= 128 || mode != 6 {
        return false;
    }
    static COMPRESSOR: OnceLock<bool> = OnceLock::new();
    static INDEX: OnceLock<bool> = OnceLock::new();
    match name {
        "layers.2.attn.compressor.wkv.weight" | "layers.2.attn.compressor.wgate.weight" => {
            *COMPRESSOR
                .get_or_init(|| std::env::var("DS4_PARITY_STABLE_COMPRESSOR").as_deref() == Ok("1"))
        }
        "layers.2.attn.indexer.wk.weight" => {
            *INDEX.get_or_init(|| std::env::var("DS4_PARITY_STABLE_INDEX").as_deref() == Ok("1"))
        }
        _ => false,
    }
}

pub(crate) fn split_config() -> Result<Option<(usize, usize)>> {
    let Some(value) = std::env::var_os("DS4_PARITY_SPLIT") else {
        return Ok(None);
    };
    let (len, pos) = value
        .to_str()
        .and_then(|v| v.split_once(':'))
        .context("DS4_PARITY_SPLIT expects prompt_length:position")?;
    let (len, pos) = (len.parse()?, pos.parse()?);
    ensure!(
        pos > 0 && pos < len,
        "DS4_PARITY_SPLIT must be strictly inside the prompt"
    );
    Ok(Some((len, pos)))
}

/// The synthetic horizon controls chunking and drafter observation only. The
/// session's canonical lookup/store schedule is intentionally a separate input.
pub(crate) fn horizon(
    split: Option<(usize, usize)>,
    prompt: usize,
    pos: usize,
    canonical: usize,
) -> usize {
    match split {
        Some((len, point)) if len == prompt && point > pos => point.min(canonical),
        _ => canonical,
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Format {
    F32,
    Bf16,
    Byte,
    Routes,
}
impl Format {
    pub(crate) fn floats(packed: bool) -> Self {
        if packed {
            Self::Bf16
        } else {
            Self::F32
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::Byte => "raw_u8",
            Self::Routes => "u32_id,f32_weight",
        }
    }
    fn bytes(self) -> usize {
        if self == Self::Byte {
            1
        } else if self == Self::Bf16 {
            2
        } else {
            4
        }
    }
    fn value(self, bits: &[u8], index: usize) -> (u32, f32) {
        if self == Self::Byte {
            return (bits[0].into(), bits[0].into());
        }
        if self == Self::Bf16 {
            let raw = u16::from_le_bytes(bits.try_into().unwrap());
            return (raw.into(), half::bf16::from_bits(raw).to_f32());
        }
        let raw = u32::from_le_bytes(bits.try_into().unwrap());
        (
            raw,
            if self == Self::Routes && index % 2 == 0 {
                raw as f32
            } else {
                f32::from_bits(raw)
            },
        )
    }
}

struct Sample {
    format: Format,
    columns: usize,
    bytes: Vec<u8>,
}
thread_local! {
    // The engine owns a synchronous model worker. Keep only the first 128
    // rows of each sampled producer stage for a same-boot numerical comparison.
    static PRODUCER_STAGES: RefCell<HashMap<String, Sample>> = RefCell::default();
}

pub(crate) fn start_chunk(prompt: usize, pos: usize) -> Option<usize> {
    if pos != 0 || !trace(prompt) {
        return None;
    }
    if prompt == PRODUCER {
        PRODUCER_STAGES.with_borrow_mut(|s| s.clear());
    }
    Some(prompt)
}

pub(crate) fn record(value: Value) {
    eprintln!("parity {value}");
}

pub(crate) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The first 128 queries of the position-zero stride-two chunk can each see
/// at most 64 source rows, below the 512-entry top-k limit. Record the actual
/// valid chronological IDs and verify their placement and mask independently.
pub(crate) fn selection(
    ids: &[i32],
    rows: usize,
    width: usize,
    pos: usize,
    ratio: usize,
) -> (Vec<usize>, Vec<String>, Vec<usize>) {
    let mut counts = Vec::with_capacity(rows);
    let mut hashes = Vec::with_capacity(rows);
    let mut unexpected = Vec::new();
    for row in 0..rows {
        let slots = &ids[row * width..(row + 1) * width];
        let visible = (pos + row + 1) / ratio;
        let valid: Vec<_> = slots.iter().copied().filter(|&v| v >= 0).collect();
        let layout = (0..visible as i32).chain(std::iter::repeat(-1)).take(width);
        if valid.len() != visible || slots.iter().copied().ne(layout) {
            unexpected.push(row);
        }
        counts.push(valid.len());
        let bytes: Vec<_> = valid.into_iter().flat_map(i32::to_le_bytes).collect();
        hashes.push(digest(&bytes));
    }
    (counts, hashes, unexpected)
}

fn difference(a: &Sample, b: &Sample) -> Value {
    if a.format != b.format || a.columns != b.columns || a.bytes.len() != b.bytes.len() {
        return json!({"shape_mismatch": true});
    }
    let size = a.format.bytes();
    let mut first = None;
    let mut count = 0;
    let mut max_abs = 0.0_f64;
    for (i, (x, y)) in a
        .bytes
        .chunks_exact(size)
        .zip(b.bytes.chunks_exact(size))
        .enumerate()
    {
        if x == y {
            continue;
        }
        let (xb, xv) = a.format.value(x, i);
        let (yb, yv) = b.format.value(y, i);
        first.get_or_insert_with(|| {
            json!({
                "row": i / a.columns, "column": i % a.columns,
                "producer_bits": xb, "consumer_bits": yb, "producer_value": xv, "consumer_value": yv
            })
        });
        count += 1;
        max_abs = max_abs.max((f64::from(xv) - f64::from(yv)).abs());
    }
    json!({"different_elements": count, "first": first, "max_abs": max_abs})
}

impl Runtime {
    pub(crate) fn parity_row_step(&self) -> Option<(usize, usize)> {
        self.parity_step
            .filter(|step| self.target_prefill && !self.verification && step.mapped_rows)
            .map(|step| (step.prompt, step.pos))
    }

    pub(crate) fn parity_row_stage(
        &self,
        layer: usize,
        stage: &str,
        tensor: &Dev,
        span: RowSpan,
        format: Format,
    ) -> Result<()> {
        let Some((prompt, chunk_pos)) = self.parity_row_step() else {
            return Ok(());
        };
        let mut selected = span.selected().peekable();
        if selected.peek().is_none() {
            return Ok(());
        }
        let slots = span
            .row_width(tensor.len())
            .with_context(|| format!("invalid row trace shape at layer {layer} {stage}"))?;
        // The peer may have written the owner allocation from a transfer stream.
        self.debug_sync_force(stage)?;
        for row in selected {
            let storage = row.storage(slots);
            let bytes: Vec<_> = self
                .to_host_range(tensor, storage.start, storage.len())?
                .into_iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect();
            record_row(
                prompt,
                chunk_pos,
                layer,
                stage,
                tensor.device(),
                span,
                &row,
                format,
                &bytes,
            );
        }
        Ok(())
    }

    pub(crate) fn parity_layer2(&self) -> bool {
        self.parity_prompt.is_some() && layer2_enabled()
    }

    pub(crate) fn parity_attention_stage(
        &self,
        layer: usize,
        stage: &str,
        tensor: &Dev,
        rows: usize,
        format: Format,
    ) -> Result<()> {
        if layer == 2 {
            self.parity_stage(&format!("layer2_{stage}"), tensor, rows, format)
        } else {
            self.parity_stage(stage, tensor, rows, format)
        }
    }

    pub(crate) fn parity_stage(
        &self,
        stage: &str,
        tensor: &Dev,
        rows: usize,
        format: Format,
    ) -> Result<()> {
        self.parity_strided_stage(stage, tensor, rows, format, 1)
    }

    pub(crate) fn parity_strided_stage(
        &self,
        stage: &str,
        tensor: &Dev,
        rows: usize,
        format: Format,
        input_stride: usize,
    ) -> Result<()> {
        if self.parity_prompt.is_none() {
            return Ok(());
        }
        ensure!(
            rows > 0 && tensor.len().is_multiple_of(rows),
            "parity stage {stage} has invalid row shape"
        );
        // The peer may have written the owner allocation from a transfer stream.
        self.debug_sync_force(stage)?;
        let count = rows.min(PREFIX_ROWS / input_stride);
        let slots = tensor.len() / rows;
        let bytes = self
            .to_host_range(tensor, 0, count * slots)?
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        self.parity_bytes(
            stage,
            tensor.device(),
            rows,
            format,
            input_stride,
            slots * 4,
            bytes,
        )
    }

    pub(crate) fn parity_bytes(
        &self,
        stage: &str,
        device: i32,
        rows: usize,
        format: Format,
        input_stride: usize,
        row_bytes: usize,
        bytes: Vec<u8>,
    ) -> Result<()> {
        let Some(prompt) = self.parity_prompt else {
            return Ok(());
        };
        let count = rows.min(PREFIX_ROWS / input_stride);
        ensure!(
            row_bytes > 0
                && row_bytes.is_multiple_of(format.bytes())
                && bytes.len() == count * row_bytes,
            "invalid parity sample {stage}"
        );
        let sample = Sample {
            format,
            columns: row_bytes / format.bytes(),
            bytes,
        };
        let comparison =
            PRODUCER_STAGES.with_borrow(|s| s.get(stage).map(|p| difference(p, &sample)));
        record(json!({
            "kind":"stage", "prompt":prompt, "stage":stage, "physical_rows":rows,
            "device":device, "input_stride":input_stride, "first_row":0, "rows":count, "columns":sample.columns,
            "dtype":format.name(), "sha256":digest(&sample.bytes),
            "row_sha256":sample.bytes.chunks_exact(row_bytes).map(digest).collect::<Vec<_>>(),
            "vs_producer":comparison
        }));
        if prompt == PRODUCER {
            PRODUCER_STAGES.with_borrow_mut(|s| s.insert(stage.to_owned(), sample));
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_row(
    prompt: usize,
    chunk_pos: usize,
    layer: usize,
    stage: &str,
    device: i32,
    span: RowSpan,
    row: &Row,
    format: Format,
    bytes: &[u8],
) {
    record(json!({
        "kind":"mapped_row", "prompt":prompt, "chunk_pos":chunk_pos, "layer":layer,
        "stage":stage, "device":device, "span_pos":span.pos, "tensor_rows":span.rows,
        "record":row.record, "local_row":row.local,
        "input_start":row.inputs.start, "input_end":row.inputs.end,
        "dtype":format.name(), "columns":bytes.len()/format.bytes(), "sha256":digest(bytes)
    }));
}

/// Read just one vocabulary row at a time. Include all committed consumer
/// scores up to token 255 (the frozen replies finish at 104/110 tokens).
pub(crate) fn logits(
    rt: &Runtime,
    prompt: usize,
    start: usize,
    count: usize,
    logits: &Dev,
) -> Result<()> {
    if !trace(prompt) || start >= 256 || (prompt == PRODUCER && start > 0) {
        return Ok(());
    }
    rt.debug_sync_force("parity logits")?;
    for row in 0..count.min(256 - start) {
        let scores = rt.to_host_range(logits, row * VOCAB, VOCAB)?;
        let mut hash = Sha256::new();
        let mut top = [(usize::MAX, f32::NEG_INFINITY); 2];
        for (id, score) in scores.into_iter().enumerate() {
            hash.update(score.to_bits().to_le_bytes());
            if score > top[0].1 {
                top = [(id, score), top[0]];
            } else if score > top[1].1 {
                top[1] = (id, score);
            }
        }
        record(
            json!({"kind":"logits", "prompt":prompt, "output_index":start+row,
            "verify_row":row, "vocab":VOCAB, "dtype":"f32", "sha256":format!("{:x}", hash.finalize()),
            "top":top, "margin":top[0].1-top[1].1}),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_confines_cublas_to_the_bounded_named_wide_calls() {
        let kv = "layers.2.attn.compressor.wkv.weight";
        let configured = Some(std::ffi::OsStr::new("1792"));
        assert!(!validate_pad_config(None, false, false, true).unwrap());
        assert!(validate_pad_config(configured, true, true, false).unwrap());
        for (packed, blas, stable) in [
            (false, true, false),
            (true, false, false),
            (true, true, true),
        ] {
            assert!(validate_pad_config(configured, packed, blas, stable).is_err());
        }
        for value in ["", "0", "1793", "1048576"] {
            assert!(
                validate_pad_config(Some(std::ffi::OsStr::new(value)), true, true, false).is_err()
            );
        }
        let case = |name, prompt, pos, rows| {
            projection_geometry(true, name, Some((prompt, pos)), true, rows, 6)
        };
        let gate = "layers.2.attn.compressor.wgate.weight";
        for name in [kv, gate] {
            assert_eq!(case(name, 1648, 0, 1600), (1792, 0));
            assert_eq!(case(name, 1839, 0, 1600), (1792, 0));
            assert_eq!(case(name, 1839, 1600, 192), (1792, 1600));
            for (prompt, pos, rows) in [
                (1648, 1600, 48),
                (1839, 1792, 47),
                (1839, 0, 1792),
                (1800, 0, 1600),
                (LONGER_CONSUMER, 0, 1600),
                (LONGER_CONSUMER, 1600, 192),
                (1648, 1600, 192),
                (1839, 0, 192),
                (1839, usize::MAX, 192),
                (1839, 1, 1600),
                (1839, 0, 128),
                (1839, 0, 1793),
            ] {
                assert_eq!(case(name, prompt, pos, rows), (rows, 0));
            }
        }
        for (pad, enabled, mode) in [(false, true, 6), (true, false, 6), (true, true, 4)] {
            assert_eq!(
                projection_geometry(pad, kv, Some((1648, 0)), enabled, 1600, mode),
                (1600, 0)
            );
        }
        assert_eq!(
            projection_geometry(true, kv, None, true, 1600, 6),
            (1600, 0)
        );
        for name in [
            "layers.2.attn.indexer.wk.weight",
            "layers.8.attn.compressor.wkv.weight",
        ] {
            assert_eq!(case(name, 1648, 0, 1600), (1600, 0));
        }
    }

    #[test]
    fn intervention_only_selects_the_named_wide_bf16_target_projections() {
        let c = std::env::var("DS4_PARITY_STABLE_COMPRESSOR").as_deref() == Ok("1");
        let i = std::env::var("DS4_PARITY_STABLE_INDEX").as_deref() == Ok("1");
        let kv = "layers.2.attn.compressor.wkv.weight";
        assert_eq!(stable_projection(kv, true, 1600, 6), c);
        assert_eq!(
            stable_projection("layers.2.attn.compressor.wgate.weight", true, 1792, 6),
            c
        );
        assert_eq!(
            stable_projection("layers.2.attn.indexer.wk.weight", true, 800, 6),
            i
        );
        assert!(!stable_projection(kv, false, 1600, 6));
        assert!(!stable_projection(kv, true, 128, 6));
        assert!(!stable_projection(kv, true, 1600, 4));
        assert!(!stable_projection(
            "layers.8.attn.compressor.wkv.weight",
            true,
            1600,
            6
        ));
    }

    #[test]
    fn compares_causal_selection_independently_of_padding_width() {
        let short = selection(&[-1, -1, 0, -1, 0, -1, 0, 1], 4, 2, 0, 2);
        let wide = selection(&[-1, -1, -1, 0, -1, -1, 0, -1, -1, 0, 1, -1], 4, 3, 0, 2);
        assert_eq!(short, wide);
        assert_eq!(short.0, [0, 1, 1, 2]);
        assert!(short.2.is_empty());
        assert_eq!(
            selection(&[-1, -1, -1, 0, 2, -1, 1, 0], 4, 2, 0, 2).2,
            [1, 2, 3]
        );
    }

    #[test]
    fn synthetic_boundary_expires_after_one_split_and_preserves_earlier_checkpoints() {
        let s = Some((1839, 1600));
        assert_eq!(horizon(s, 1839, 0, 1792), 1600);
        assert_eq!(horizon(s, 1839, 0, 512), 512);
        assert_eq!(horizon(s, 1839, 1600, 1792), 1792);
        assert_eq!(horizon(s, 1648, 0, 1648), 1648);
        assert_eq!(horizon(None, 1839, 0, 1792), 1792);
    }

    #[test]
    fn compares_bf16_lanes_by_absolute_row_and_column() {
        let sample = |bits: [u16; 4]| Sample {
            columns: 2,
            format: Format::Bf16,
            bytes: bits.into_iter().flat_map(u16::to_le_bytes).collect(),
        };
        let delta = difference(&sample([1, 2, 3, 0xbce9]), &sample([1, 2, 3, 0xbcea]));
        assert_eq!(delta["different_elements"], 1);
        assert_eq!(delta["first"]["row"], 1);
        assert_eq!(delta["first"]["column"], 1);
        assert_eq!(delta["first"]["producer_bits"], 0xbce9);
    }
}
