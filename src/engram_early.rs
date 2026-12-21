//! `WW_ENGRAM_EARLY=1` (docs/notes/prompt-small-levers-2026-12-20.md §3, src/prompt_levers.rs): the Engram `wkv`
//! tensor-parallel projection of layer L (1 or 14) issued during layer L-1 (0 or 13), on prompt chunks.
//!
//! | When | Where | What |
//! |---|---|---|
//! | layer L-1, before its attention (`stage`) | owner, the link's early stream | records upload, `unpack_b16` into the owner's BF16 wire, wire copy to the peer |
//! | layer L-1, after its attention is issued (`issue_peer`) | peer legacy stream, then the early stream | the peer's half from its wire (BF16 output in place), returned in token slices to the owner's landing buffer |
//! | layer L (`finish`) | owner legacy stream | the owner's half from its wire, per slice: wait, interleave, the Engram update of those rows |
//!
//! Exact: the same GEMM plans and algorithms (`ds_project_wide` = the wide `ds_project` path), the quantizer reads
//! the BF16 values it would round the FP32 embeddings to, and every element operation of `ds_tp_project_sliced`
//! (unpack, pack, scatter with rounding, interleave) keeps its value. Buffers held from L-1 to L (12,288 rows):
//! owner wire 151 MB + landing 315 MB + records 14 MB, peer wire 315 MB.
use super::{Dev, Runtime};
use crate::engram::EngramRows;
use anyhow::{Context, Result};
use std::sync::atomic::Ordering::Relaxed;

/// An issued early projection, finished at layer `layer` (or drained when dropped unfinished).
pub(crate) struct EarlyEngram {
    pub(crate) layer: usize,
    pub(crate) rows: EngramRows,
    name: String,
    owner: i32,
    batch: usize,
    bounds: Vec<i32>,
    _packed: Dev,
    home_wire: Dev,
    peer_wire: Dev,
    landing: Dev,
    peer_issued: bool,
    /// Set when `finish` enqueued every landing and the release (or drained after its own error).
    done: bool,
    /// The link to drain when the issue is dropped unfinished (an error between layer L-1 and L).
    link: Option<usize>,
}

impl Drop for EarlyEngram {
    fn drop(&mut self) {
        if !self.done {
            if let Some(raw) = self.link {
                super::parallel_dense::drain_raw(raw as *mut std::ffi::c_void);
            }
        }
    }
}

impl Runtime {
    /// Layer L-1 start. `Ok(Err(rows))`, with nothing launched, when not eligible (the caller applies the rows at
    /// layer L as before).
    pub(crate) fn engram_early_stage(&mut self, layer: usize, rows: EngramRows) -> Result<std::result::Result<EarlyEngram, EngramRows>> {
        let name = format!("{}.wkv.weight", rows.prefix());
        let batch = rows.batch();
        let key = self.mkey(&name);
        let peer_device = self.peer_device();
        let tp = self.matrices.get(&key).is_some_and(|w| w.peer.is_some() && w.device == self.device);
        let packed = tp
            && self.matrices[&key].mode == 4
            && self.matrices[&key].round_output
            && self.parallel.as_ref().and_then(|p| p.early_link(self.device)).is_some_and(|(_, wire)| wire);
        let wide = tp
            && unsafe {
                super::ds_dense_is_wide(self.contexts[&self.device], batch as i32) == 1
                    && super::ds_dense_is_wide(self.contexts[&peer_device], batch as i32) == 1
            };
        let check = crate::prompt_levers::EarlyCheck {
            on: true,
            target_prefill: self.target_prefill && !self.verification,
            plain: super::lanes::current() < 0 && !crate::decode_graph::capturing(),
            tp,
            packed,
            wide,
            batch,
        };
        if !crate::prompt_levers::early_eligible(check) {
            crate::prompt_levers::EARLY_DECLINED.fetch_add(1, Relaxed);
            return Ok(Err(rows));
        }
        let (w_rows, cols) = (self.matrices[&key].rows, self.matrices[&key].cols);
        let record_rows = rows.record_rows();
        let wire_elems = batch * cols;
        let landing_elems = batch * (w_rows / 2);
        anyhow::ensure!(
            record_rows * crate::engram::EMBED_DIM == wire_elems,
            "{name}: {record_rows} Engram rows for {batch} tokens x {cols} columns"
        );
        // Held from layer L-1 to L. A refused allocation keeps today's path for this layer (the request goes on).
        let buffers = (|| -> Result<(Dev, Dev, Dev, Dev)> {
            Ok((
                self.buffer((record_rows * crate::engram::ROW_BYTES).div_ceil(4))?,
                self.buffer(wire_elems.div_ceil(2))?,
                self.buffer_on(peer_device, wire_elems.max(landing_elems).div_ceil(2))?,
                self.buffer(landing_elems.div_ceil(2))?,
            ))
        })();
        let Ok((mut packed_dev, mut home_wire, mut peer_wire, landing)) = buffers else {
            crate::prompt_levers::EARLY_DECLINED.fetch_add(1, Relaxed);
            return Ok(Err(rows));
        };
        let owner = self.device;
        let parallel = self.parallel.as_mut().context("missing parallel projection")?;
        parallel
            .early_input(
                owner,
                rows.records_ptr(),
                packed_dev.as_mut_ptr().cast(),
                record_rows,
                home_wire.as_mut_ptr().cast(),
                peer_wire.as_mut_ptr().cast(),
                wire_elems,
            )
            .with_context(|| format!("early Engram input {name}"))?;
        crate::prompt_levers::EARLY_STAGED.fetch_add(1, Relaxed);
        let link = parallel.early_link(owner).map(|(raw, _)| raw as usize);
        Ok(Ok(EarlyEngram {
            layer,
            rows,
            name,
            owner,
            batch,
            bounds: crate::prompt_rebalance::engram_bounds(batch, crate::prompt_rebalance::engram_slices()),
            _packed: packed_dev,
            home_wire,
            peer_wire,
            landing,
            peer_issued: false,
            done: false,
            link,
        }))
    }

    /// Layer L-1, after its attention was issued: the peer's half and its return.
    pub(crate) fn engram_early_peer(&mut self, e: &mut EarlyEngram) -> Result<()> {
        if e.peer_issued {
            return Ok(());
        }
        let key = self.mkey(&e.name);
        let peer_device = self.peer_device();
        let w = self.matrices.get(&key).context("early Engram weight dropped")?;
        let peer_ctx = self.contexts[&peer_device];
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .early_peer(
                &mut self.moe_cache,
                w,
                peer_ctx,
                e.peer_wire.as_mut_ptr().cast(),
                e.landing.as_mut_ptr().cast(),
                e.batch,
                &e.bounds,
            )
            .with_context(|| format!("early Engram peer half {}", e.name))?;
        e.peer_issued = true;
        crate::prompt_levers::EARLY_PEER.fetch_add(1, Relaxed);
        Ok(())
    }

    /// Layer L: the owner's half, the landing and `consume(kv, t0, t1)` per slice; returns the projection output
    /// (dropped by the caller after every consumer was queued).
    pub(crate) fn engram_early_finish(
        &mut self,
        e: &mut EarlyEngram,
        mut consume: impl FnMut(*mut f32, usize, usize) -> Result<()>,
    ) -> Result<Dev> {
        anyhow::ensure!(self.device == e.owner, "early Engram finished on device {} (issued on {})", self.device, e.owner);
        self.engram_early_peer(e)?;
        let key = self.mkey(&e.name);
        let n = e.batch * self.matrices.get(&key).context("early Engram weight dropped")?.rows;
        let mut out = self.buffer(n)?;
        let y = out.as_mut_ptr();
        let home_ctx = self.contexts[&self.device];
        let w = &self.matrices[&key];
        let result = self
            .parallel
            .as_mut()
            .context("missing parallel projection")?
            .early_finish(
                &mut self.moe_cache,
                w,
                home_ctx,
                e.home_wire.as_ptr().cast(),
                e.landing.as_ptr().cast(),
                y,
                e.batch,
                &e.bounds,
                |_, t0, t1| consume(y, t0, t1),
            )
            .with_context(|| format!("early Engram finish {}", e.name));
        // `early_finish` drained both devices itself on an error.
        e.done = true;
        result?;
        crate::prompt_levers::EARLY_FINISHED.fetch_add(1, Relaxed);
        Ok(out)
    }
}
