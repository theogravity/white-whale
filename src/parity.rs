//! Private diagnostics for the serial 1648/1839-token checkpoint parity replay.
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::HashMap, sync::OnceLock};

const PRODUCER: usize = 1648;
const CONSUMER: usize = 1839;
const PREFIX_ROWS: usize = 128;
const VOCAB: usize = 129280;

pub(crate) fn trace(prompt: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    matches!(prompt, PRODUCER | CONSUMER)
        && *ON.get_or_init(|| std::env::var("DS4_PARITY_TRACE").as_deref() == Ok("1"))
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
            Self::Routes => "u32_id,f32_weight",
        }
    }
    fn bytes(self) -> usize {
        if self == Self::Bf16 {
            2
        } else {
            4
        }
    }
    fn value(self, bits: &[u8], index: usize) -> (u32, f32) {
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
    static PRODUCER_STAGES: RefCell<HashMap<&'static str, Sample>> = RefCell::default();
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

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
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
    pub(crate) fn parity_stage(
        &self,
        stage: &'static str,
        tensor: &Dev,
        rows: usize,
        format: Format,
    ) -> Result<()> {
        let Some(prompt) = self.parity_prompt else {
            return Ok(());
        };
        ensure!(
            rows > 0 && tensor.len().is_multiple_of(rows),
            "parity stage {stage} has invalid row shape"
        );
        // A peer transfer can write the owner allocation from a nondefault
        // stream. Both ranks have submitted the stage by these call sites.
        self.debug_sync_force(stage)?;
        let count = rows.min(PREFIX_ROWS);
        let slots = tensor.len() / rows;
        let bytes: Vec<u8> = self
            .to_host_range(tensor, 0, count * slots)?
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        let row_bytes = slots * 4;
        let sample = Sample {
            format,
            columns: row_bytes / format.bytes(),
            bytes,
        };
        let comparison =
            PRODUCER_STAGES.with_borrow(|s| s.get(stage).map(|p| difference(p, &sample)));
        record(json!({
            "kind":"stage", "prompt":prompt, "stage":stage, "physical_rows":rows,
            "device":tensor.device(), "first_row":0, "rows":count, "columns":sample.columns,
            "dtype":format.name(), "sha256":digest(&sample.bytes),
            "row_sha256":sample.bytes.chunks_exact(row_bytes).map(digest).collect::<Vec<_>>(),
            "vs_producer":comparison
        }));
        if prompt == PRODUCER {
            PRODUCER_STAGES.with_borrow_mut(|s| s.insert(stage, sample));
        }
        Ok(())
    }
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
