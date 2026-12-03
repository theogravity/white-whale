//! Content-addressed snapshots at exact prefill boundaries. A file contains
//! target KV only. The decoder always evaluates the remaining prompt and output.
use crate::{
    attention::AttentionState,
    restore_timing::{timed, Host, Tier},
};
use anyhow::{ensure, Context, Result};
use bytes::Bytes;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

type Key = [u8; 32];
const MAGIC: &[u8; 8] = b"DS4KV004";
const HEADER: usize = 8 + 32 + 32;
const MIB: usize = 1 << 20;
const RECENT_FOREGROUND_KEYS: usize = 64;

#[derive(Default)]
pub(crate) struct PrefixRestore {
    pub(crate) pos: usize,
    pub(crate) state: AttentionState,
    pub(crate) timing: Option<Host>,
    pub(crate) draft: Option<(Tier, Bytes)>,
}

struct DraftRead {
    bytes: Bytes,
    disk_file: Option<File>,
}

impl DraftRead {
    fn accept(self) -> (Tier, Bytes) {
        let tier = if let Some(file) = self.disk_file {
            // Mark the open inode only when both sides of the restore are selected.
            let _ = file.set_modified(SystemTime::now());
            Tier::Disk
        } else {
            Tier::Ram
        };
        (tier, self.bytes)
    }
}

/// Keep KV prefix keys on the same block boundary used by the vLLM profile,
/// independent of the engine's physical prefill batch size.
pub const PREFIX_BLOCK_TOKENS: usize = 64;

fn mib_env(name: &str, default: usize) -> Result<usize> {
    std::env::var(name)
        .ok()
        .map_or(Ok(default), |v| {
            v.parse::<usize>()
                .with_context(|| format!("invalid {name}"))
        })?
        .checked_mul(MIB)
        .context("cache budget overflows address space")
}
fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}
fn namespace(root: &Path, chunk: usize) -> Result<Sha256> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update([
        u8::from(crate::model::residual::fast_rms()),
        u8::from(crate::runtime::packed_dense()),
        u8::from(crate::attention::fast_attention()),
        u8::from(std::env::var_os("DS4_TP_DENSE").is_some_and(|v| v == "1")),
    ]);
    if std::env::var_os("DS4_PREFILL_LT").is_some_and(|v| v == "1") {
        h.update(b"prefill cuBLASLt MXFP8 v1");
    }
    if std::env::var_os("DS4_PREFILL_BLAS").is_some_and(|v| v == "1") {
        h.update(b"wide cuBLAS FP32/BF16 prefill v1");
    }
    if crate::model::bounded_replay()? {
        h.update(b"bounded decoder tail with full source KV v2");
    }
    if crate::attention::prefill_gpu_pool_pairs() {
        h.update(b"resident two-token CUDA compressor pooling v1");
    }
    if crate::attention::flash_prefill() {
        h.update(b"FlashInfer 946200de SM120 DSV4 MG prompt attention v1");
    }
    if crate::attention::prefill_batched_mqa() {
        h.update(b"SM120 batched MQA prompt index v1");
    } else if crate::attention::prefill_index_fp8() {
        h.update(b"SM120 prompt index E4M3 MMA v1");
    } else if crate::attention::prefill_index_mma() {
        h.update(b"SM120 prompt index BF16 MMA v1");
    }
    if std::env::var_os("DS4_RECIPE_PREFILL").is_some_and(|v| v == "1") {
        h.update(b"Diffbot S8B hot expert prefill v1");
    }
    if crate::moe::tp2_prefill_enabled()? {
        h.update(b"Diffbot S8B TP2 expert prefill v1");
    }
    h.update((chunk as u64).to_le_bytes());
    h.update(Sha256::digest(fs::read(root.join("tokenizer.json"))?));
    let config = fs::read(root.join("config.json"))?;
    h.update(Sha256::digest(config));
    let index = fs::read(root.join("model.safetensors.index.json"))?;
    h.update(Sha256::digest(&index));
    let index: Index = serde_json::from_slice(&index)?;
    for shard in index.weight_map.into_values().collect::<BTreeSet<_>>() {
        let path = Path::new(&shard);
        ensure!(
            matches!(
                path.components().next(),
                Some(std::path::Component::Normal(_))
            ) && path.components().count() == 1,
            "unexpected checkpoint shard"
        );
        let m = fs::metadata(root.join(path))?;
        h.update(shard.as_bytes());
        for v in [
            m.len(),
            m.ino(),
            m.mtime() as u64,
            m.mtime_nsec() as u64,
            m.ctime() as u64,
            m.ctime_nsec() as u64,
        ] {
            h.update(v.to_le_bytes());
        }
    }
    Ok(h)
}

pub struct PrefixCache {
    identity: Sha256,
    draft_identity: Key,
    chunk: usize,
    capacity: usize,
    ram_limit: usize,
    disk_limit: usize,
    dir: Option<PathBuf>,
    ram: VecDeque<(Key, Bytes)>,
    ram_bytes: usize,
    /// Hints only. Foreground stores can still be in flight or evicted.
    recent: Option<VecDeque<(usize, Key)>>,
    /// Disk persists in flight (`save` hashes and writes off the serving
    /// thread; the GPUs idled ~0.6 s per store point while it ran inline).
    persists: Vec<std::thread::JoinHandle<()>>,
}
impl Drop for PrefixCache {
    fn drop(&mut self) {
        for h in self.persists.drain(..) {
            let _ = h.join();
        }
    }
}
impl PrefixCache {
    pub fn new(root: &Path, prefill_chunk: usize, capacity: usize) -> Result<Self> {
        let ram_limit = mib_env("DS4_PREFIX_RAM_MIB", 2048)?;
        let disk_limit = mib_env("DS4_PREFIX_DISK_MIB", 65536)?;
        let mut dir = std::env::var_os("DS4_PREFIX_DIR")
            .filter(|v| !v.is_empty() && disk_limit > 0)
            .map(PathBuf::from);
        if let Some(d) = &dir {
            if let Err(e) = fs::DirBuilder::new().recursive(true).mode(0o700).create(d) {
                eprintln!("KV disk directory unavailable: {e}");
                dir = None;
            }
        }
        let mut dh = Sha256::new();
        dh.update(b"DS4 draft window 1");
        let mode = std::env::var("DS4_DRAFTER").unwrap_or_else(|_| "none".into());
        dh.update(mode.as_bytes());
        if mode == "code" {
            let overlay = root.join("drafter-code-k7");
            dh.update(Sha256::digest(fs::read(
                overlay.join("model.safetensors.index.json"),
            )?));
            for name in [
                "model-00044-of-00048.safetensors",
                "model-00045-of-00048.safetensors",
                "model-00046-of-00048.safetensors",
            ] {
                let m = fs::metadata(overlay.join(name))?;
                for x in [
                    m.len(),
                    m.ino(),
                    m.mtime() as u64,
                    m.mtime_nsec() as u64,
                    m.ctime() as u64,
                    m.ctime_nsec() as u64,
                ] {
                    dh.update(x.to_le_bytes());
                }
            }
        }
        let mut out = Self {
            draft_identity: dh.finalize().into(),
            // Keep cache content isolated by the physical prefill configuration,
            // while keying/restoring snapshots at independent 64-token blocks.
            identity: namespace(root, prefill_chunk)?,
            chunk: PREFIX_BLOCK_TOKENS,
            capacity,
            ram_limit,
            disk_limit,
            dir,
            ram: VecDeque::new(),
            ram_bytes: 0,
            recent: match std::env::var("DS4_PREFIX_DISCOVERY").as_deref() {
                Ok("1") => Some(VecDeque::new()),
                Ok("0") | Err(std::env::VarError::NotPresent) => None,
                _ => anyhow::bail!("DS4_PREFIX_DISCOVERY must be 0 or 1"),
            },
            persists: Vec::new(),
        };
        if let Some(dir) = &out.dir {
            if let Err(e) = Self::lock_dir(dir).and_then(|_lock| out.trim_disk(0)) {
                eprintln!("KV disk store unavailable: {e:#}");
                out.dir = None;
            }
        }
        Ok(out)
    }
    pub fn enabled(&self) -> bool {
        self.ram_limit > 0 || self.dir.is_some()
    }
    pub fn can_warm(&self, pos: usize) -> bool {
        AttentionState::snapshot_bytes(pos).is_ok_and(|size| size <= self.ram_limit)
    }
    pub(crate) fn can_publish(&self, pos: usize, needs_draft: bool) -> bool {
        let Ok(target) = AttentionState::snapshot_bytes(pos) else { return false };
        let draft = if needs_draft { crate::draft_attention::snapshot_bytes(pos) } else { 0 };
        let pair = target.saturating_add(draft);
        pair <= self.ram_limit || (self.dir.is_some()
            && pair.saturating_add(HEADER * (1 + usize::from(needs_draft))) <= self.disk_limit)
    }

    // Conservative admission probe. A present but unreadable blob can only
    // suppress a wait. Actual admission performs the normal validated restore.
    pub(crate) fn best_present(&self, ids: &[u32], points: &[usize], span: usize) -> Result<usize> {
        for (pos, key) in self.keys_at(ids, points, span)?.into_iter().rev() {
            if self.ram.iter().any(|entry| entry.0 == key)
                || self.file(&key).map(|path| path.try_exists()).transpose()?.unwrap_or(false) {
                return Ok(pos);
            }
        }
        Ok(0)
    }
    fn lock_dir(dir: &Path) -> Result<File> {
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(dir.join(".cache.lock"))?;
        f.lock()?;
        Ok(f)
    }
    fn draft_key(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Key> {
        ensure!(
            pos > 0 && pos.is_multiple_of(self.chunk),
            "invalid drafter cache boundary"
        );
        let base = self.keys_at(tokens, &[pos], span)?[0].1;
        Ok(self.sidecar_key(&base))
    }
    fn sidecar_key(&self, base: &Key) -> Key {
        let mut h = Sha256::new();
        h.update(self.draft_identity);
        h.update(base);
        h.finalize().into()
    }
    #[cfg(test)]
    fn read_draft(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
    ) -> Result<Option<(Tier, Bytes)>> {
        let key = self.draft_key(tokens, pos, span)?;
        Ok(self.peek_draft(&key, pos).map(DraftRead::accept))
    }

    // Hold the sidecar before a discovered disk target can evict it from RAM.
    // An incomplete candidate must not displace a usable shorter checkpoint.
    fn peek_draft(&self, key: &Key, pos: usize) -> Option<DraftRead> {
        if let Some((_, data)) = self.ram.iter().find(|e| e.0 == *key) {
            return Some(DraftRead {
                bytes: data.clone(),
                disk_file: None,
            });
        }
        if let Some(path) = self.file(key).filter(|p| p.exists()) {
            match self
                .read_blob(&path, key, 2 * MIB)
                .and_then(|(file, data)| {
                    crate::draft_attention::validate_snapshot(pos, &data)?;
                    Ok(DraftRead {
                        bytes: Bytes::from(data),
                        disk_file: Some(file),
                    })
                }) {
                Ok(image) => return Some(image),
                Err(e) => {
                    eprintln!("unreadable draft cache file: {e:#}");
                    self.discard(&path, key, 2 * MIB, |b| {
                        crate::draft_attention::validate_snapshot(pos, b).is_ok()
                    });
                }
            }
        }
        None
    }
    pub fn write_draft(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
        data: &[u8],
        ram_only: bool,
    ) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }
        crate::draft_attention::validate_snapshot(pos, data)?;
        if ram_only
            && AttentionState::snapshot_bytes(pos)?.saturating_add(data.len()) > self.ram_limit
        {
            return Ok(());
        }
        let key = self.draft_key(tokens, pos, span)?;
        if !self.ram.iter().any(|e| e.0 == key) {
            self.save(key, data.to_vec(), ram_only);
        }
        Ok(())
    }
    #[cfg(test)]
    fn keys(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Vec<(usize, Key)>> {
        let positions: Vec<_> = (self.chunk..=pos).step_by(self.chunk).collect();
        self.keys_at(tokens, &positions, span)
    }
    fn keys_at(
        &self,
        tokens: &[u32],
        positions: &[usize],
        span: usize,
    ) -> Result<Vec<(usize, Key)>> {
        ensure!(
            self.chunk > 0 && (1..=128).contains(&span),
            "invalid prefix lookup"
        );
        let mut state = self.identity.clone();
        state.update((span as u32).to_le_bytes());
        let mut output = Vec::with_capacity(positions.len());
        let mut cursor = 0;
        let mut previous = 0;
        for &pos in positions {
            ensure!(
                pos > previous
                    && pos <= tokens.len()
                    && pos <= self.capacity
                    && pos.is_multiple_of(self.chunk),
                "invalid prefix checkpoint position"
            );
            for x in &tokens[cursor..pos] {
                state.update(x.to_le_bytes());
            }
            cursor = pos;
            previous = pos;
            output.push((pos, state.clone().finalize().into()));
        }
        Ok(output)
    }
    fn file(&self, key: &Key) -> Option<PathBuf> {
        self.dir
            .as_ref()
            .map(|p| p.join(format!("{}.kv", hex(key))))
    }
    fn remember(&mut self, key: Key, data: Bytes) {
        if data.len() > self.ram_limit {
            return;
        }
        while self.ram_bytes + data.len() > self.ram_limit {
            if let Some((_, old)) = self.ram.pop_front() {
                self.ram_bytes -= old.len();
            } else {
                break;
            }
        }
        self.ram_bytes += data.len();
        self.ram.push_back((key, data));
    }
    fn trim_disk(&self, incoming: u64) -> Result<()> {
        let Some(dir) = &self.dir else { return Ok(()) };
        Self::trim_disk_in(dir, self.disk_limit, incoming)
    }
    fn trim_disk_in(dir: &Path, disk_limit: usize, incoming: u64) -> Result<()> {
        let mut entries = vec![];
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(k) = name.to_str().and_then(|n| n.strip_suffix(".kv")) else {
                continue;
            };
            if k.len() != 64
                || !k.bytes().all(|b| b.is_ascii_hexdigit())
                || !entry.file_type()?.is_file()
            {
                continue;
            }
            let m = entry.metadata()?;
            entries.push((
                m.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                m.len(),
                entry.path(),
            ));
        }
        let mut total = entries
            .iter()
            .fold(incoming, |n, (_, sz, _)| n.saturating_add(*sz));
        entries.sort_unstable_by_key(|(time, _, _)| *time);
        for (_, sz, file) in entries {
            if total <= disk_limit as u64 {
                break;
            }
            match fs::remove_file(file) {
                Ok(()) => total = total.saturating_sub(sz),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    total = total.saturating_sub(sz)
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
    fn read_blob(&self, path: &Path, key: &Key, max_payload: usize) -> Result<(File, Vec<u8>)> {
        let mut f = File::open(path)?;
        let total: usize = f.metadata()?.len().try_into()?;
        // The checkpoint uses fewer than 2 KiB of compressed KV per token,
        // plus at most 5 MiB for the forty sliding windows.
        ensure!(
            total >= HEADER && total <= self.disk_limit && total <= HEADER + max_payload,
            "invalid KV file size"
        );
        let mut header = [0u8; HEADER];
        f.read_exact(&mut header)?;
        ensure!(
            &header[..8] == MAGIC && &header[8..40] == key,
            "wrong KV file identity"
        );
        let mut data = vec![0u8; total - HEADER];
        f.read_exact(&mut data)?;
        ensure!(
            Sha256::digest(&data)[..] == header[40..],
            "damaged KV payload"
        );
        Ok((f, data))
    }
    fn discard(&self, path: &Path, key: &Key, max_payload: usize, valid: impl Fn(&[u8]) -> bool) {
        if let Some(dir) = &self.dir {
            if let Ok(_lock) = Self::lock_dir(dir) {
                if !self
                    .read_blob(path, key, max_payload)
                    .is_ok_and(|(_, bytes)| valid(&bytes))
                {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }
    fn decode_target(
        data: &Bytes,
        pos: usize,
        tier: Tier,
        timing: &mut Option<Host>,
    ) -> Result<AttentionState> {
        if let Some(profile) = timing {
            profile.backing_read(tier);
        }
        let (state, elapsed) = timed(timing.is_some(), || {
            AttentionState::decode_prefix(data, pos)
        });
        if let Some(profile) = timing {
            profile.decoded(data.len(), elapsed);
        }
        state
    }
    #[cfg(test)]
    fn restore(
        &mut self,
        tokens: &[u32],
        max_pos: usize,
        span: usize,
    ) -> Result<Option<(usize, AttentionState, Option<Host>)>> {
        let positions: Vec<_> = (self.chunk..=max_pos).step_by(self.chunk).collect();
        Ok(self
            .restore_at(tokens, &positions, span, false, false)?
            .map(|hit| (hit.pos, hit.state, hit.timing)))
    }

    fn lookup_keys(
        &self,
        tokens: &[u32],
        canonical: &[usize],
        span: usize,
        foreground: bool,
    ) -> Result<Vec<(usize, Key)>> {
        let Some(recent) = self.recent.as_ref().filter(|r| foreground && !r.is_empty()) else {
            return self.keys_at(tokens, canonical, span);
        };
        let last = canonical.last().copied().unwrap_or(0);
        let mut points = canonical.to_vec();
        points.extend(recent.iter().map(|&(pos, _)| pos).filter(|&p| p <= last));
        points.sort_unstable();
        points.dedup();
        let mut keys = self.keys_at(tokens, &points, span)?;
        keys.retain(|entry| canonical.binary_search(&entry.0).is_ok() || recent.contains(entry));
        Ok(keys)
    }

    fn read_target(
        &mut self,
        pos: usize,
        key: Key,
        timing: &mut Option<Host>,
    ) -> Result<Option<(Tier, AttentionState)>> {
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            let state = Self::decode_target(&self.ram[i].1, pos, Tier::Ram, timing)?;
            let entry = self.ram.remove(i).unwrap();
            self.ram.push_back(entry);
            return Ok(Some((Tier::Ram, state)));
        }
        if let Some(path) = self.file(&key).filter(|path| path.exists()) {
            let read =
                self.read_blob(&path, &key, 6 * MIB + 2048 * pos)
                    .and_then(|(file, data)| {
                        let data = Bytes::from(data);
                        let state = Self::decode_target(&data, pos, Tier::Disk, timing)?;
                        let _ = file.set_modified(SystemTime::now());
                        Ok((state, data))
                    });
            match read {
                Ok((state, data)) => {
                    self.remember(key, data);
                    return Ok(Some((Tier::Disk, state)));
                }
                Err(e) => {
                    eprintln!("discarding unreadable prefix at {pos} tokens: {e:#}");
                    self.discard(&path, &key, 6 * MIB + 2048 * pos, |b| {
                        AttentionState::decode_snapshot(b, pos).is_ok()
                    });
                }
            }
        }
        Ok(None)
    }

    pub(crate) fn restore_at(
        &mut self,
        tokens: &[u32],
        canonical: &[usize],
        span: usize,
        foreground: bool,
        needs_draft: bool,
    ) -> Result<Option<PrefixRestore>> {
        if !self.enabled() {
            return Ok(None);
        }
        let mut timing = Host::start("prefix");
        let mut draft_before_target = Duration::ZERO;
        for (pos, key) in self
            .lookup_keys(tokens, canonical, span, foreground)?
            .into_iter()
            .rev()
        {
            let extra = canonical.binary_search(&pos).is_err();
            let sidecar_key = needs_draft.then(|| self.sidecar_key(&key));
            let mut sidecar = None;
            if let Some(dk) = sidecar_key.as_ref().filter(|_| extra) {
                let (candidate, elapsed) = timed(timing.is_some(), || {
                    self.peek_draft(dk, pos).filter(|image| {
                        crate::draft_attention::validate_snapshot(pos, &image.bytes).is_ok()
                    })
                });
                draft_before_target += elapsed;
                if candidate.is_none() {
                    continue;
                }
                sidecar = candidate;
            }
            let (tier, state) = match self.read_target(pos, key, &mut timing) {
                Ok(Some(restored)) => restored,
                Ok(None) => continue,
                Err(error) if extra => {
                    eprintln!("skipping unreadable discovered prefix at {pos} tokens: {error:#}");
                    continue;
                }
                Err(error) => return Err(error),
            };
            if let Some(dk) = sidecar_key {
                let mut draft_after_target = Duration::ZERO;
                if !extra {
                    (sidecar, draft_after_target) =
                        timed(timing.is_some(), || self.peek_draft(&dk, pos));
                }
                if let Some(image) = &sidecar {
                    if let Some(i) = self.ram.iter().position(|e| e.0 == dk) {
                        let entry = self.ram.remove(i).unwrap();
                        self.ram.push_back(entry);
                    } else {
                        self.remember(dk, image.bytes.clone());
                    }
                }
                if let Some(profile) = &mut timing {
                    profile.prefix_draft_reads(draft_before_target, draft_after_target);
                }
            }
            eprintln!(
                "prefix tier={} tokens={pos}",
                match tier {
                    Tier::Ram => "ram",
                    Tier::Disk => "disk",
                }
            );
            return Ok(Some(PrefixRestore {
                pos,
                state,
                timing,
                draft: sidecar.map(DraftRead::accept),
            }));
        }
        Ok(None)
    }

    fn note_foreground_store(&mut self, pos: usize, key: Key) {
        if let Some(recent) = &mut self.recent {
            if let Some(i) = recent.iter().position(|&entry| entry == (pos, key)) {
                recent.remove(i);
            } else if recent.len() == RECENT_FOREGROUND_KEYS {
                recent.pop_front();
            }
            recent.push_back((pos, key));
        }
    }
    pub fn store(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
        state: &AttentionState,
        ram_only: bool,
    ) -> Result<()> {
        if self.ram_limit == 0 && self.dir.is_none() {
            return Ok(());
        }
        ensure!(
            pos > 0 && pos.is_multiple_of(self.chunk),
            "invalid prefill boundary"
        );
        let key = self.keys_at(tokens, &[pos], span)?[0].1;
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            if ram_only {
                // Keep the target ahead of unrelated entries when its drafter
                // is appended to the same bounded LRU immediately afterwards.
                let entry = self.ram.remove(i).unwrap();
                self.ram.push_back(entry);
            } else {
                self.note_foreground_store(pos, key);
            }
            return Ok(());
        }
        self.save(key, state.encode_snapshot(pos)?, ram_only);
        if !ram_only {
            self.note_foreground_store(pos, key);
        }
        Ok(())
    }
    fn save(&mut self, key: Key, data: Vec<u8>, ram_only: bool) {
        if ram_only {
            self.remember(key, Bytes::from(data));
            return;
        }
        let data = Bytes::from(data);
        if let Some(path) = self
            .file(&key)
            .filter(|_| data.len() + HEADER <= self.disk_limit)
        {
            if !path.exists() {
                // Hash and write in the background: the serving thread (and
                // both GPUs) otherwise wait ~0.6 s per store point.
                let (bytes, disk_limit) = (data.clone(), self.disk_limit);
                self.persists.retain(|h| !h.is_finished());
                self.persists.push(std::thread::spawn(move || {
                    let persist = || -> Result<()> {
                        let dir = path.parent().unwrap();
                        let _lock = Self::lock_dir(dir)?;
                        if path.exists() {
                            return Ok(());
                        }
                        Self::trim_disk_in(dir, disk_limit, (bytes.len() + HEADER) as u64)?;
                        let mut f = tempfile::NamedTempFile::new_in(dir)?;
                        f.write_all(MAGIC)?;
                        f.write_all(&key)?;
                        f.write_all(&Sha256::digest(&bytes))?;
                        f.write_all(&bytes)?;
                        f.persist(&path)?;
                        Ok(())
                    };
                    if let Err(e) = persist() {
                        eprintln!("KV disk store failed: {e:#}");
                    }
                }));
                if cfg!(test) {
                    // Tests read the file straight after `store`.
                    if let Some(h) = self.persists.pop() {
                        let _ = h.join();
                    }
                }
            }
        }
        self.remember(key, data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checkpoint_and_tokenizer_bind_prefixes_to_their_target() -> Result<()> {
        let d = tempfile::tempdir()?;
        for (name, data) in [
            ("tokenizer.json", "{}"),
            ("config.json", "{}"),
            (
                "model.safetensors.index.json",
                r#"{"weight_map":{"x":"shard"}}"#,
            ),
            ("shard", "1"),
        ] {
            fs::write(d.path().join(name), data)?;
        }
        let original = namespace(d.path(), 64)?.finalize();
        fs::write(d.path().join("tokenizer.json"), "{ }")?;
        assert_ne!(original, namespace(d.path(), 64)?.finalize());
        fs::write(d.path().join("tokenizer.json"), "{}")?;
        assert_ne!(original, namespace(d.path(), 32)?.finalize());
        fs::write(d.path().join("shard"), "changed")?;
        assert_ne!(original, namespace(d.path(), 64)?.finalize());
        Ok(())
    }

    fn discovery_cache(dir: Option<&Path>) -> PrefixCache {
        PrefixCache {
            identity: Sha256::new(),
            draft_identity: [7; 32],
            chunk: 1,
            capacity: 512,
            ram_limit: if dir.is_some() { 0 } else { 8 * MIB },
            disk_limit: 8 * MIB,
            dir: dir.map(Path::to_owned),
            ram: VecDeque::new(),
            ram_bytes: 0,
            recent: Some(VecDeque::new()),
            persists: Vec::new(),
        }
    }

    fn target_image(pos: usize) -> Result<Vec<u8>> {
        let mut data = vec![0; AttentionState::snapshot_bytes(pos)?];
        data[..8].copy_from_slice(b"DS4ATT01");
        data[8..16].copy_from_slice(&(pos as u64).to_le_bytes());
        Ok(data)
    }

    fn draft_image(pos: usize) -> Vec<u8> {
        let mut data = vec![0; crate::draft_attention::snapshot_bytes(pos)];
        data[..8].copy_from_slice(b"DS4DRF01");
        data[8..16].copy_from_slice(&(pos as u64).to_le_bytes());
        data
    }

    fn store_fixture(
        cache: &mut PrefixCache,
        tokens: &[u32],
        pos: usize,
        draft: bool,
        idle: bool,
    ) -> Result<()> {
        let state = AttentionState::decode_snapshot(&target_image(pos)?, pos)?;
        cache.store(tokens, pos, 128, &state, idle)?;
        if draft {
            cache.write_draft(tokens, pos, 128, &draft_image(pos), idle)?;
        }
        Ok(())
    }

    #[test]
    fn discovery_selects_longest_exact_foreground_pair_and_preserves_canonical_fallback(
    ) -> Result<()> {
        let mut cache = discovery_cache(None);
        let ids: Vec<_> = (0..140).collect();
        let canonical = [1, 5];
        store_fixture(&mut cache, &ids, 1, false, false)?;
        store_fixture(&mut cache, &ids, 2, true, false)?;
        store_fixture(&mut cache, &ids, 3, false, false)?;
        store_fixture(&mut cache, &ids, 4, true, true)?;

        let mut branch = ids.clone();
        branch[3] = 700;
        let restore = |c: &mut PrefixCache, tokens: &[u32], foreground, needs_draft| {
            c.restore_at(tokens, &canonical, 128, foreground, needs_draft)
        };
        let paired = restore(&mut cache, &branch, true, true)?.unwrap();
        assert_eq!(paired.pos, 2);
        assert_eq!(paired.state.encode_snapshot(2)?, target_image(2)?);
        let (tier, data) = paired.draft.unwrap();
        assert!(matches!(tier, Tier::Ram));
        assert_eq!(data.as_ref(), draft_image(2));
        assert_eq!(restore(&mut cache, &ids, true, false)?.unwrap().pos, 3);
        assert_eq!(restore(&mut cache, &ids, false, true)?.unwrap().pos, 1);
        assert_eq!(cache.best_present(&ids, &canonical, 128)?, 1);

        // A canonical target keeps its original target-only fallback.
        let canonical_target = cache
            .restore_at(&ids, &[1, 3, 5], 128, true, true)?
            .unwrap();
        assert_eq!(canonical_target.pos, 3);
        assert!(canonical_target.draft.is_none());
        branch[1] = 701;
        assert_eq!(restore(&mut cache, &branch, true, true)?.unwrap().pos, 1);
        assert!(cache
            .restore_at(&ids, &canonical, 64, true, true)?
            .is_none());
        cache.draft_identity = [8; 32];
        assert_eq!(restore(&mut cache, &ids, true, true)?.unwrap().pos, 1);
        cache.draft_identity = [7; 32];
        cache.recent = None;
        assert_eq!(restore(&mut cache, &ids, true, true)?.unwrap().pos, 1);
        Ok(())
    }

    #[test]
    fn discovery_rechecks_disk_pair_and_keeps_canonical_files_after_restart() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut cache = discovery_cache(Some(dir.path()));
        let ids: Vec<_> = (0..140).collect();
        let restore = |c: &mut PrefixCache| c.restore_at(&ids, &[1, 5], 128, true, true);
        for pos in 1..=3 {
            store_fixture(&mut cache, &ids, pos, true, false)?;
        }
        let hit = restore(&mut cache)?.unwrap();
        assert_eq!(hit.pos, 3);
        assert!(matches!(hit.draft.unwrap().0, Tier::Disk));
        let key = cache.keys_at(&ids, &[3], 128)?[0].1;
        let target_path = cache.file(&key).unwrap();
        let draft_path = cache.file(&cache.sidecar_key(&key)).unwrap();

        fs::remove_file(&target_path)?;
        File::open(&draft_path)?.set_modified(SystemTime::UNIX_EPOCH)?;
        assert_eq!(restore(&mut cache)?.unwrap().pos, 2);
        assert_eq!(
            fs::metadata(&draft_path)?.modified()?,
            SystemTime::UNIX_EPOCH
        );
        // A concurrent replacement may pass discard's locked revalidation.
        // Rechecking it must neither unlink it nor extend its lifetime.
        cache.discard(&draft_path, &cache.sidecar_key(&key), 2 * MIB, |bytes| {
            crate::draft_attention::validate_snapshot(3, bytes).is_ok()
        });
        assert_eq!(
            fs::metadata(&draft_path)?.modified()?,
            SystemTime::UNIX_EPOCH
        );
        store_fixture(&mut cache, &ids, 3, true, false)?;
        fs::write(&draft_path, b"truncated")?;
        assert_eq!(restore(&mut cache)?.unwrap().pos, 2);
        assert!(!draft_path.exists());
        assert_eq!(restore(&mut cache)?.unwrap().pos, 2);
        store_fixture(&mut cache, &ids, 3, true, false)?;
        fs::write(&target_path, b"truncated")?;
        assert_eq!(restore(&mut cache)?.unwrap().pos, 2);
        assert!(!target_path.exists());
        store_fixture(&mut cache, &ids, 3, true, false)?;

        let mut restarted = discovery_cache(Some(dir.path()));
        assert_eq!(restore(&mut restarted)?.unwrap().pos, 1);
        File::open(&draft_path)?.set_modified(SystemTime::UNIX_EPOCH)?;
        File::open(&target_path)?.set_modified(SystemTime::UNIX_EPOCH)?;
        assert_eq!(
            restarted
                .restore_at(&ids, &[3], 128, true, true)?
                .unwrap()
                .pos,
            3
        );
        assert!(fs::metadata(&draft_path)?.modified()? > SystemTime::UNIX_EPOCH);
        assert!(fs::metadata(&target_path)?.modified()? > SystemTime::UNIX_EPOCH);
        // The discovered disk target will evict the only (RAM) copy of its
        // draft. The validated sidecar must survive until device restoration.
        cache.ram_limit = AttentionState::snapshot_bytes(3)?;
        cache.write_draft(&ids, 3, 128, &draft_image(3), false)?;
        fs::remove_file(draft_path)?;
        let mixed = restore(&mut cache)?.unwrap();
        assert_eq!(mixed.pos, 3);
        assert!(matches!(mixed.draft.unwrap().0, Tier::Ram));
        Ok(())
    }

    #[test]
    fn discovery_bounds_extra_keys_before_accessing_the_backing_store() -> Result<()> {
        let mut cache = discovery_cache(None);
        let tokens: Vec<_> = (0..140).collect();
        let count = RECENT_FOREGROUND_KEYS + 2;
        let all = cache.keys(&tokens, count, 128)?;
        for &(pos, key) in &all {
            cache.note_foreground_store(pos, key);
        }
        cache.note_foreground_store(all[2].0, all[2].1);
        let recent = cache.recent.as_ref().unwrap();
        assert_eq!(recent.len(), RECENT_FOREGROUND_KEYS);
        assert_eq!(recent.front(), Some(&all[3]));
        assert_eq!(recent.back(), Some(&all[2]));
        let canonical = [1, count];
        let candidates = cache.lookup_keys(&tokens, &canonical, 128, true)?;
        assert_eq!(candidates.len(), RECENT_FOREGROUND_KEYS + 1);
        assert_eq!(&candidates[1..], &all[2..]);
        let mut independent = tokens.clone();
        independent[0] += 1;
        assert_eq!(
            cache.lookup_keys(&independent, &canonical, 128, true)?,
            cache.keys_at(&independent, &canonical, 128)?
        );
        assert_eq!(cache.lookup_keys(&tokens, &[1], 128, true)?, vec![all[0]]);
        Ok(())
    }

    #[test]
    fn disk_lru_corruption_and_cross_branch_restore() -> Result<()> {
        let d = tempfile::tempdir()?;
        let make = || PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: 1,
            capacity: 20,
            ram_limit: 0,
            disk_limit: 10 * MIB,
            dir: Some(d.path().into()),
            ram: VecDeque::new(),
            ram_bytes: 0,
            recent: None,
            persists: Vec::new(),
        };
        let mut cache = make();
        let mut capacity = make();
        let target = AttentionState::snapshot_bytes(8192)?;
        let draft = crate::draft_attention::snapshot_bytes(8192);
        capacity.ram_limit = target;
        capacity.disk_limit = target;
        assert!(capacity.can_publish(8192, false));
        assert!(!capacity.can_publish(8192, true));
        capacity.disk_limit = target + draft + 2 * HEADER;
        assert!(capacity.can_publish(8192, true));
        capacity.dir = None;
        assert!(!capacity.can_publish(8192, true));
        capacity.ram_limit = target + draft;
        assert!(capacity.can_publish(8192, true));
        // Position 1 contains one row in every window and pending pairs for
        // the three ratio-two sources. The remaining source has one full row.
        let mut data = vec![0u8; 16 + 40 * 512 * 2 + 3 * (2 * 512 * 4) + 584 + 132];
        data[..8].copy_from_slice(b"DS4ATT01");
        data[8] = 1;
        let state = AttentionState::decode_snapshot(&data, 1)?;
        let mut warm = make();
        warm.ram_limit = 2 * data.len();
        warm.store(&[77], 1, 128, &state, true)?;
        warm.ram_limit = data.len();
        let mut sidecar = vec![0; 16 + 3 * 512 * 2];
        sidecar[..8].copy_from_slice(b"DS4DRF01");
        sidecar[8..16].copy_from_slice(&1u64.to_le_bytes());
        warm.write_draft(&[77], 1, 128, &sidecar, true)?;
        assert!(warm.read_draft(&[77], 1, 128)?.is_none());
        assert!(warm.restore(&[77], 1, 128)?.is_some());
        assert!(cache.restore(&[77], 1, 128)?.is_none());
        assert!(!warm.file(&warm.keys(&[77], 1, 128)?[0].1).unwrap().exists());
        cache.store(&[22, 33], 1, 128, &state, false)?;
        cache.store(&[23, 88], 1, 128, &state, false)?;
        let mut restarted = make();
        restarted.ram_limit = 2 * data.len();
        assert_eq!(restarted.best_present(&[22, 99], &[1, 2], 128)?, 1);
        assert_eq!(restarted.best_present(&[22, 99], &[2], 128)?, 0);
        assert_eq!(restarted.best_present(&[22, 99], &[1, 2], 64)?, 0);
        let (pos, held, _) = restarted.restore(&[22, 99], 2, 128)?.unwrap();
        assert_eq!(pos, 1);
        assert_eq!(restarted.restore(&[23, 11], 2, 128)?.unwrap().0, 1);
        assert!(restarted.restore(&[22], 1, 64)?.is_none());
        let key = cache.keys(&[22], 1, 128)?[0].1;
        fs::write(cache.file(&key).unwrap(), b"damaged")?;
        assert!(cache.restore(&[22], 1, 128)?.is_none());
        assert!(restarted.restore(&[22], 1, 128)?.is_some());
        assert_eq!(restarted.best_present(&[22], &[1], 128)?, 1);
        // A partially upgraded writer could produce a checksummed but incompatible snapshot.
        cache.save(key, vec![0; 24], false);
        assert!(cache.restore(&[22], 1, 128)?.is_none());
        assert!(!cache.file(&key).unwrap().exists());
        cache.store(&[22], 1, 128, &state, false)?;
        assert!(cache.restore(&[22], 1, 128)?.is_some());
        restarted.ram_limit = data.len();
        restarted.store(&[24], 1, 128, &state, false)?;
        assert_eq!(restarted.ram_bytes, data.len());
        assert!(restarted.ram.iter().all(|(k, _)| k != &key));
        assert_eq!(held.encode_snapshot(pos)?, data);
        restarted.disk_limit = 0;
        restarted.trim_disk(0)?;
        assert!(fs::read_dir(d.path())?.all(|entry| entry.unwrap().file_name() == ".cache.lock"));
        Ok(())
    }

    #[test]
    fn sparse_prefix_lookup_keys_match_the_full_block_key_stream() -> Result<()> {
        let cache = PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: PREFIX_BLOCK_TOKENS,
            capacity: 1024,
            ram_limit: 0,
            disk_limit: 0,
            dir: None,
            ram: VecDeque::new(),
            ram_bytes: 0,
            recent: None,
            persists: Vec::new(),
        };
        let tokens: Vec<_> = (0..1024).map(|n| n as u32).collect();
        let all = cache.keys(&tokens, 768, 128)?;
        let sparse = cache.keys_at(&tokens, &[64, 256, 768], 128)?;
        assert_eq!(sparse, [all[0].clone(), all[3].clone(), all[11].clone()]);
        Ok(())
    }
    #[test]
    fn concurrent_writers_and_lru_keep_the_disk_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let payload = |v: u8| {
            let mut b = vec![v; 16 + 3 * 512 * 2];
            b[..8].copy_from_slice(b"DS4DRF01");
            b[8..16].copy_from_slice(&1u64.to_le_bytes());
            b
        };
        let budget = 2 * (HEADER + payload(0).len());
        let make = || PrefixCache {
            identity: Sha256::new(),
            draft_identity: [1; 32],
            chunk: 1,
            capacity: 10,
            ram_limit: 0,
            disk_limit: budget,
            dir: Some(dir.path().into()),
            ram: VecDeque::new(),
            ram_bytes: 0,
            recent: None,
            persists: Vec::new(),
        };
        let mut cache = make();
        cache.write_draft(&[1], 1, 128, &payload(1), false)?;
        cache.write_draft(&[2], 1, 128, &payload(2), false)?;
        let old = cache.file(&cache.draft_key(&[1], 1, 128)?).unwrap();
        File::open(&old)?.set_modified(SystemTime::UNIX_EPOCH)?;
        cache.write_draft(&[3], 1, 128, &payload(3), false)?;
        assert!(!old.exists());
        assert!(cache.read_draft(&[2], 1, 128)?.is_some());
        let barrier = std::sync::Barrier::new(5);
        std::thread::scope(|scope| {
            for token in 4..9 {
                let mut c = make();
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    c.write_draft(&[token], 1, 128, &payload(4), false).unwrap();
                });
            }
        });
        let size: u64 = fs::read_dir(dir.path())?
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(size, budget as u64);
        let mut distinct = make();
        distinct.draft_identity = [2; 32];
        for token in 4..9 {
            assert!(distinct.read_draft(&[token], 1, 128)?.is_none());
        }
        Ok(())
    }
}
