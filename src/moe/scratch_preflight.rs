// Physical headroom for opted-in large new plain scratch only.
use super::{
    cuda, cudaGetDevice, cudaSetDevice, drained_physical_free, retry_allocation, DeviceCache,
    MoeCache,
};
use crate::runtime::{Pool, ScratchAttempt};
use anyhow::{bail, Context, Result};
use std::{ffi::c_void, sync::Mutex, time::Instant};

unsafe extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
}

fn on_device<T>(device: i32, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut original = 0;
    cuda(unsafe { cudaGetDevice(&mut original) })?;
    let result = cuda(unsafe { cudaSetDevice(device) }).and_then(|_| run());
    match (result, cuda(unsafe { cudaSetDevice(original) })) {
        (Err(error), Err(restore)) => Err(error.context(format!(
            "also failed to restore device {original}: {restore}"
        ))),
        (result, Ok(())) => result,
        (Ok(_), Err(restore)) => Err(restore.context(format!("restoring device {original}"))),
    }
}

enum IdleSource {
    Scratch { missing: usize },
    PeerIndex,
}

#[derive(Default)]
struct Preflight {
    first_free: Option<usize>,
    last_free: Option<usize>,
    physical_total: Option<usize>,
    drains: usize,
    idle_bytes: usize,
    evicted_slots: usize,
}

impl Preflight {
    fn check(
        &mut self,
        target: usize,
        retry: bool,
        query: impl FnOnce() -> Result<(usize, usize)>,
        pressure: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let (free, total) = query()?;
        self.physical_total = Some(total);
        self.first_free = Some(free);
        self.last_free = Some(free);
        if target > total {
            bail!("scratch preflight target exceeds device memory: free={free} total={total} target={target}");
        }
        if free >= target && !retry {
            return Ok(());
        }
        pressure(self)
    }

    fn release(
        &mut self,
        target: usize,
        mut try_peer_index: bool,
        mut drain: impl FnMut() -> Result<usize>,
        mut reclaim_idle: impl FnMut(IdleSource) -> Result<Option<usize>>,
        mut evict_slot: impl FnMut() -> Result<Option<usize>>,
    ) -> Result<()> {
        loop {
            self.drains += 1;
            let free = drain()?;
            self.last_free = Some(free);
            if free >= target {
                return Ok(());
            }
            let mut missing = target - free;
            let prior_idle = self.idle_bytes;
            while missing > 0 {
                let Some(bytes) = reclaim_idle(IdleSource::Scratch { missing })? else {
                    break;
                };
                self.idle_bytes += bytes;
                missing = missing.saturating_sub(bytes);
            }
            if self.idle_bytes > prior_idle {
                continue;
            }

            // Kernel scratch previously reclaimed a returned peer index on OOM.
            // Always remeasure its physical gain before evicting any expert slots.
            if try_peer_index {
                try_peer_index = false;
                let bytes = reclaim_idle(IdleSource::PeerIndex)?.unwrap_or(0);
                if bytes != 0 {
                    self.idle_bytes += bytes;
                    continue;
                }
            }

            // A freed slot may be held in a CUDA pool. Bound each batch by
            // both the observed deficit and the existing pressure batch size.
            let prior_slots = self.evicted_slots;
            for _ in 0..8 {
                let Some(bytes) = evict_slot()? else { break };
                self.evicted_slots += 1;
                missing = missing.saturating_sub(bytes);
                if missing == 0 {
                    break;
                }
            }
            if self.evicted_slots == prior_slots {
                bail!("insufficient physical memory for scratch preflight: free={free} target={target} shortfall={missing}");
            }
        }
    }
}

/// Report Runtime and MoE scratch as separate call sites while measuring the same physical reserve.
fn check_physical(
    device: i32,
    bytes: usize,
    target: usize,
    attempt: ScratchAttempt,
    trace_label: Option<&str>,
    recover: impl FnOnce(&mut Preflight) -> Result<()>,
) -> Result<()> {
    let started = trace_label.map(|_| Instant::now());
    let mut pass = Preflight::default();
    let result = on_device(device, || {
        pass.check(
            target,
            attempt != ScratchAttempt::Initial,
            || {
                let (mut free, mut total) = (0, 0);
                cuda(unsafe { cudaMemGetInfo(&mut free, &mut total) })?;
                Ok((free, total))
            },
            recover,
        )
    })
    .with_context(|| format!("preflighting {bytes} scratch bytes on device {device}"));
    if let (Some(started), Some(label)) = (started, trace_label) {
        let field = |n: Option<usize>| n.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
        eprintln!("{label} device={device} attempt={attempt:?} buffer_bytes={bytes} target_bytes={target} first_free={} physical_free={} drains={} idle_reclaimed_bytes={} evicted_slots={} duration_us={} status={} physical_total={}",
            field(pass.first_free), field(pass.last_free), pass.drains, pass.idle_bytes, pass.evicted_slots,
            started.elapsed().as_micros(), if result.is_ok() { "ok" } else { "failed" }, field(pass.physical_total));
    }
    result
}

impl Preflight {
    fn reclaim(
        &mut self,
        device: i32,
        execution_devices: &[i32],
        pool: Option<&Mutex<Pool>>,
        mut cache: Option<&mut DeviceCache>,
        kernel_group: Option<u64>,
        target: usize,
    ) -> Result<()> {
        // Keep the idle set stable across the drain, including any peer readers.
        let mut idle = pool.map(|pool| pool.lock().unwrap_or_else(|e| e.into_inner()));
        self.release(
            target,
            kernel_group.is_some(),
            || drained_physical_free(device, execution_devices),
            |source| {
                let Some(pool) = idle.as_mut() else {
                    return Ok(None);
                };
                match source {
                    IdleSource::Scratch { missing } => {
                        pool.reclaim_drained_plain(missing, |ptr| cuda(unsafe { cudaFree(ptr) }))
                    }
                    IdleSource::PeerIndex => pool
                        .peer_index
                        .as_mut()
                        .map(|index| index.trim_idle())
                        .transpose(),
                }
            },
            || {
                let Some(cache) = cache.as_mut() else {
                    return Ok(None);
                };
                let Some((ptr, size)) =
                    cache.take_preflight_victim(kernel_group.unwrap_or(u64::MAX))?
                else {
                    return Ok(None);
                };
                // A slot's async allocation can be freed here after its users have drained.
                cuda(unsafe { cudaFree(ptr as *mut c_void) })?;
                Ok(Some(size))
            },
        )
    }
}

impl MoeCache {
    pub(crate) fn preflight_plain_scratch(
        &mut self,
        device: i32,
        pool: &Mutex<Pool>,
        bytes: usize,
        target: usize,
        attempt: ScratchAttempt,
        trace: bool,
    ) -> Result<()> {
        check_physical(
            device,
            bytes,
            target,
            attempt,
            trace.then_some("scratch-preflight"),
            |pass| {
                pass.reclaim(
                    device,
                    &self.execution_devices,
                    Some(pool),
                    self.devices.get_mut(&device),
                    None,
                    target,
                )
            },
        )
    }
}

fn preflight_then_allocate(
    mut preflight: impl FnMut(ScratchAttempt) -> Result<()>,
    allocate: impl FnMut() -> i32,
) -> Result<()> {
    preflight(ScratchAttempt::Initial)?;
    // The ordinary MoE OOM handler clears only the matching allocator error before retrying.
    retry_allocation(allocate, || preflight(ScratchAttempt::Physical))
}

impl DeviceCache {
    fn take_preflight_victim(&mut self, group_start: u64) -> Result<Option<(usize, usize)>> {
        self.eviction_candidate(group_start)
            .map(|v| self.remove_victim(v))
            .transpose()
    }

    pub(super) fn allocate_kernel_scratch(
        &mut self,
        bytes: usize,
        group_start: u64,
        allocate: impl FnMut() -> i32,
    ) -> Result<()> {
        if let Some(policy) = self.kernel_scratch_preflight {
            if let Some(target) = policy.target(bytes, crate::runtime::async_transients())? {
                let device = self.device;
                let trace_label = policy.trace.then_some("kernel-preflight");
                return preflight_then_allocate(
                    |attempt| {
                        check_physical(device, bytes, target, attempt, trace_label, |pass| {
                            let idle = self.idle_pool.as_ref().and_then(|pool| pool.upgrade());
                            let devices = self.execution_devices.clone();
                            // This group already owns expert pointers in its job descriptors.
                            pass.reclaim(
                                device,
                                &devices,
                                idle.as_deref(),
                                Some(self),
                                Some(group_start),
                                target,
                            )
                        })
                    },
                    allocate,
                )
                .with_context(|| {
                    format!("allocating kernel-scratch on device {device} ({bytes} bytes)")
                });
            }
        }
        self.allocation("kernel-scratch", bytes, group_start, allocate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::allocate_plain_scratch;
    use std::cell::RefCell;

    #[test]
    fn kernel_growth_checks_before_each_malloc_and_stops_on_recovery_failure() -> Result<()> {
        for reject_retry in [false, true] {
            let events = RefCell::new(Vec::new());
            let mut attempts = 0;
            let result = preflight_then_allocate(
                |attempt| {
                    events.borrow_mut().push(match attempt {
                        ScratchAttempt::Initial => "initial check",
                        ScratchAttempt::Physical => "retry check",
                    });
                    if attempt == ScratchAttempt::Physical && reject_retry {
                        bail!("no eligible unpinned slots");
                    }
                    Ok(())
                },
                || {
                    events.borrow_mut().push("malloc");
                    attempts += 1;
                    if attempts == 1 {
                        2
                    } else {
                        0
                    }
                },
            );
            if reject_retry {
                assert!(result
                    .unwrap_err()
                    .to_string()
                    .contains("no eligible unpinned slots"));
                assert_eq!(attempts, 1);
                assert_eq!(*events.borrow(), ["initial check", "malloc", "retry check"]);
            } else {
                result?;
                assert_eq!(
                    *events.borrow(),
                    ["initial check", "malloc", "retry check", "malloc"]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn kernel_pressure_tries_the_idle_peer_index_once_before_evicting_slots() -> Result<()> {
        for index_bytes in [None, Some(0), Some(60)] {
            let mut pass = Preflight::default();
            let events = RefCell::new(Vec::new());
            let mut physical = [40, 100].into_iter();
            pass.release(
                100,
                true,
                || {
                    events.borrow_mut().push("drain");
                    Ok(physical.next().unwrap())
                },
                |source| match source {
                    IdleSource::Scratch { .. } => Ok(None),
                    IdleSource::PeerIndex => {
                        events.borrow_mut().push("index");
                        Ok(index_bytes)
                    }
                },
                || {
                    events.borrow_mut().push("slot");
                    Ok(Some(60))
                },
            )?;
            if index_bytes == Some(60) {
                assert_eq!(*events.borrow(), ["drain", "index", "drain"]);
                assert_eq!((pass.idle_bytes, pass.evicted_slots), (60, 0));
            } else {
                assert_eq!(*events.borrow(), ["drain", "index", "slot", "drain"]);
                assert_eq!((pass.idle_bytes, pass.evicted_slots), (0, 1));
            }
        }
        let mut pass = Preflight::default();
        let result = pass.release(
            100,
            true,
            || Ok(40),
            |source| match source {
                IdleSource::Scratch { .. } => Ok(None),
                IdleSource::PeerIndex => bail!("index free failed"),
            },
            || panic!("a failed free must stop recovery"),
        );
        assert_eq!(result.unwrap_err().to_string(), "index free failed");
        Ok(())
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn kernel_scratch_eviction_preserves_group_and_pinned_slots() -> Result<()> {
        use crate::moe::{Layer::Backbone, SLOT_BYTES};
        let mut cache = DeviceCache::new(0)?;
        cache.rank_first = false;
        cache.frequencies = None;
        cache.protect_full_layer = Some(2);
        let snapshot = Backbone(2).full(4);
        let pinned = Backbone(4).full(1);
        let idle = Backbone(4).full(2);
        let active = Backbone(4).full(3);
        cache.pinned.insert(pinned);
        for (stamp, key) in [(1, snapshot), (2, pinned), (3, idle), (4, active)] {
            cache.slots.insert(key, (0, stamp));
            cache.eviction_order.insert((0, stamp, key));
            cache.resident_bytes += SLOT_BYTES;
        }
        assert_eq!(cache.take_preflight_victim(3)?, Some((0, SLOT_BYTES)));
        assert_eq!(cache.take_preflight_victim(3)?, None);
        for key in [snapshot, pinned, active] {
            assert!(cache.slots.contains_key(&key));
        }
        assert_eq!(cache.resident_bytes, 3 * SLOT_BYTES);
        Ok(())
    }

    #[test]
    fn initial_check_at_target_skips_pressure_and_malloc_failure_forces_a_drain() -> Result<()> {
        let mut allocations = 0;
        let mut checks = 0;
        let mut drains = 0;
        allocate_plain_scratch(|attempt| {
            checks += 1;
            let mut pass = Preflight::default();
            pass.check(
                100,
                attempt == ScratchAttempt::Physical,
                || Ok((100, 100)),
                |pass| {
                    pass.release(
                        100,
                        false,
                        || {
                            drains += 1;
                            Ok(100)
                        },
                        |_| panic!(),
                        || panic!(),
                    )
                },
            )?;
            allocations += 1;
            Ok(if allocations == 1 { 2 } else { 0 })
        })?;
        assert_eq!((checks, drains, allocations), (2, 1, 2));
        Ok(())
    }

    #[test]
    fn target_exceeding_physical_total_skips_pressure_and_malloc_on_initial_and_retry() {
        for impossible_at in [ScratchAttempt::Initial, ScratchAttempt::Physical] {
            let mut mallocs = 0;
            let mut pass = Preflight::default();
            let error = allocate_plain_scratch(|attempt| {
                let measurement = if attempt == impossible_at {
                    (60, 99)
                } else {
                    (100, 100)
                };
                pass.check(
                    100,
                    attempt == ScratchAttempt::Physical,
                    || Ok(measurement),
                    |_| panic!("pressure cannot satisfy a target above the device total"),
                )?;
                mallocs += 1;
                Ok(2) // Force the physical retry when the first preflight can fit.
            })
            .unwrap_err();
            assert!(error.to_string().contains("free=60 total=99 target=100"));
            assert_eq!(
                mallocs,
                usize::from(impossible_at == ScratchAttempt::Physical)
            );
            assert_eq!(
                (pass.drains, pass.idle_bytes, pass.evicted_slots),
                (0, 0, 0)
            );
        }
    }

    #[test]
    fn scratch_reclamation_is_measured_before_any_slot_eviction() -> Result<()> {
        let events = RefCell::new(Vec::new());
        let mut physical = [40, 70, 100].into_iter();
        let mut idle = Some(60);
        let mut pass = Preflight::default();
        pass.release(
            100,
            false,
            || {
                events.borrow_mut().push("drain");
                Ok(physical.next().unwrap())
            },
            |source| {
                let IdleSource::Scratch { missing } = source else {
                    panic!("Runtime must retain the idle index")
                };
                events.borrow_mut().push("idle");
                assert_eq!(missing, if idle.is_some() { 60 } else { 30 });
                Ok(idle.take())
            },
            || {
                events.borrow_mut().push("slot");
                Ok(Some(20))
            },
        )?;
        // The idle buffer nominally covered the whole gap. Its actual gain
        // was only 30. The new deficit requires exactly two 20-byte slots.
        assert_eq!(
            events.into_inner(),
            ["drain", "idle", "drain", "idle", "slot", "slot", "drain"]
        );
        assert_eq!(
            (
                pass.drains,
                pass.last_free,
                pass.idle_bytes,
                pass.evicted_slots
            ),
            (3, Some(100), 60, 2)
        );

        let mut pass = Preflight::default();
        let mut readings = [12, 100].into_iter();
        pass.release(
            100,
            false,
            || Ok(readings.next().unwrap()),
            |source| match source {
                IdleSource::Scratch { missing } => Ok(Some(missing)),
                IdleSource::PeerIndex => panic!("Runtime must retain the idle index"),
            },
            || panic!("unnecessary eviction"),
        )?;
        assert_eq!(pass.evicted_slots, 0);
        Ok(())
    }

    #[test]
    fn insufficient_physical_bytes_and_cuda_failures_prevent_malloc() {
        for failure in ["query", "drain", "idle", "evict", "unattainable"] {
            let mut pass = Preflight::default();
            let mut allocations = 0;
            let mut slots = Some(80);
            let error = allocate_plain_scratch(|_| {
                pass.check(
                    100,
                    false,
                    || {
                        if failure == "query" {
                            bail!("query")
                        } else {
                            Ok((20, 200))
                        }
                    },
                    |pass| {
                        pass.release(
                            100,
                            false,
                            || {
                                if failure == "drain" {
                                    bail!("drain")
                                } else {
                                    Ok(20)
                                }
                            },
                            |_| {
                                if failure == "idle" {
                                    bail!("idle")
                                } else {
                                    Ok(None)
                                }
                            },
                            || {
                                if failure == "evict" {
                                    bail!("evict")
                                } else {
                                    Ok(slots.take())
                                }
                            },
                        )
                    },
                )?;
                allocations += 1;
                Ok(0)
            })
            .unwrap_err();
            assert_eq!(allocations, 0);
            if failure == "unattainable" {
                assert!(error
                    .to_string()
                    .contains("free=20 target=100 shortfall=80"));
                assert_eq!((pass.drains, pass.evicted_slots), (2, 1));
            } else {
                assert_eq!(error.to_string(), failure);
            }
        }
    }
}
