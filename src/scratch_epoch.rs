// Retired buffers are labelled with the next generation under the pool mutex.
// A single outstanding fence covers all returns through its generation.
#[derive(Default)]
pub(super) struct Epoch<F> {
    completed: u64,
    outstanding: Option<F>,
    pending: usize,
    misses: usize,
}

impl<F> Epoch<F> {
    pub(super) fn retire(&mut self) -> u64 {
        self.pending = self.pending.saturating_add(1);
        self.completed + 1 + u64::from(self.outstanding.is_some())
    }

    pub(super) fn has_retirements(&self) -> bool {
        self.pending != 0 || self.outstanding.is_some()
    }

    pub(super) fn completed(&self) -> u64 {
        self.completed
    }

    // Called only on misses with a fitting, quarantined buffer. Allow sparse
    // returns to coalesce over several misses before paying for a snapshot.
    pub(super) fn advance<E>(
        &mut self,
        snapshot: impl FnOnce() -> Result<F, E>,
        ready: impl FnOnce(&F) -> Result<bool, E>,
    ) -> Result<(), E> {
        if self.outstanding.is_none() {
            self.misses += 1;
            if self.pending == 0 || (self.pending < 16 && self.misses < 8) {
                return Ok(());
            }
            self.outstanding = Some(snapshot()?);
            self.pending = 0;
            self.misses = 0;
        }
        if ready(self.outstanding.as_ref().unwrap())? {
            self.completed += 1;
            self.outstanding = None;
        }
        Ok(())
    }
    /// `WW_PROMPT_SYNC_DIET=1`, at a prompt layer boundary: publish a
    /// completed fence, then fence every retirement so far at once, without
    /// the coalescing thresholds of `advance` (a prompt layer returns a few
    /// large buffers, fewer than the 16 / 8 that `advance` waits for, so its
    /// snapshot came only after several layers and the next layers missed).
    /// The fence semantics are unchanged: a snapshot covers the work issued
    /// before it; while one is outstanding, later retirements wait for the
    /// next one. Returns whether a snapshot was taken.
    pub(super) fn advance_now<E>(
        &mut self,
        snapshot: impl FnOnce() -> Result<F, E>,
        ready: impl FnOnce(&F) -> Result<bool, E>,
    ) -> Result<bool, E> {
        if let Some(outstanding) = self.outstanding.as_ref() {
            if !ready(outstanding)? {
                return Ok(false);
            }
            self.completed += 1;
            self.outstanding = None;
        }
        if self.pending == 0 {
            return Ok(false);
        }
        self.outstanding = Some(snapshot()?);
        self.pending = 0;
        self.misses = 0;
        Ok(true)
    }
    /// Wait for the outstanding fence (if any) and publish it: what retired before
    /// it becomes reusable. `WW_PROMPT_SYNC_DIET` plain-scratch OOM path
    /// (`Pool::reuse_fitting_after_oom`): the GPU reaching an earlier layer
    /// boundary, not a drain of everything enqueued since. Returns whether a
    /// fence was waited for; a failed wait publishes nothing.
    pub(super) fn wait_outstanding<E>(&mut self, wait: impl FnOnce(&F) -> Result<(), E>) -> Result<bool, E> {
        let Some(outstanding) = self.outstanding.as_ref() else {
            return Ok(false);
        };
        wait(outstanding)?;
        self.completed += 1;
        self.outstanding = None;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_retirements_and_excludes_later_drops() {
        let mut epoch = Epoch::<()>::default();
        let mut fences = 0;
        for _ in 0..256 {
            let generation = epoch.completed() + 1;
            for _ in 0..16 {
                assert_eq!(epoch.retire(), generation);
            }
            epoch
                .advance(
                    || {
                        fences += 1;
                        Ok::<_, ()>(())
                    },
                    |_| Ok(false),
                )
                .unwrap();
            assert_eq!(epoch.retire(), generation + 1);
            assert!(epoch.completed() < generation);
            epoch.advance(|| panic!(), |_| Ok::<_, ()>(true)).unwrap();
            assert_eq!(epoch.completed(), generation);
        }
        assert_eq!(fences, 256);
    }

    #[test]
    fn sparse_progress_and_errors_do_not_publish() {
        let mut epoch = Epoch::<()>::default();
        assert_eq!(epoch.retire(), 1);
        for _ in 0..7 {
            epoch.advance::<()>(|| panic!(), |_| panic!()).unwrap();
        }
        assert!(epoch.advance(|| Err(()), |_| panic!()).is_err());
        assert!(epoch.advance(|| Ok(()), |_| Err(())).is_err());
        assert_eq!(epoch.completed(), 0);
        epoch.advance(|| panic!(), |_| Ok::<_, ()>(true)).unwrap();
        assert_eq!(epoch.completed(), 1);
    }

    #[test]
    fn advance_now_fences_every_layer_without_coalescing() {
        let mut epoch = Epoch::<u32>::default();
        let mut fences = 0;
        // Nothing retired: no snapshot.
        assert!(!epoch.advance_now::<()>(|| panic!(), |_| panic!()).unwrap());
        // Layer 1 returns two buffers: one snapshot at once (advance would wait for 16 / 8 misses).
        assert_eq!(epoch.retire(), 1);
        assert_eq!(epoch.retire(), 1);
        assert!(epoch.advance_now::<()>(|| { fences += 1; Ok(fences) }, |_| panic!()).unwrap());
        assert_eq!(epoch.completed(), 0);
        // Layer 2: its returns wait for the next fence while the first is outstanding.
        assert_eq!(epoch.retire(), 2);
        // The first fence is not done yet: no new snapshot, nothing published.
        assert!(!epoch.advance_now::<()>(|| panic!(), |f| { assert_eq!(*f, 1); Ok(false) }).unwrap());
        assert_eq!(epoch.completed(), 0);
        assert_eq!(epoch.retire(), 2);
        // Layer 3: the first fence completed: generation 1 is published and generation 2 fenced.
        assert!(epoch.advance_now::<()>(|| { fences += 1; Ok(fences) }, |f| { assert_eq!(*f, 1); Ok(true) }).unwrap());
        assert_eq!(epoch.completed(), 1);
        assert_eq!(epoch.retire(), 3);
        // Layer 4: the second fence completed; the layer-3 return gets fence 3.
        assert!(epoch.advance_now::<()>(|| { fences += 1; Ok(fences) }, |f| { assert_eq!(*f, 2); Ok(true) }).unwrap());
        assert_eq!(epoch.completed(), 2);
        assert!(!epoch.advance_now::<()>(|| panic!(), |_| Ok(false)).unwrap());
        assert!(epoch.advance_now::<()>(|| panic!(), |_| Ok(true)).is_ok());
        assert_eq!(epoch.completed(), 3);
        assert!(!epoch.has_retirements());
        assert_eq!(fences, 3);
    }

    #[test]
    fn wait_outstanding_publishes_only_a_waited_fence() {
        let mut epoch = Epoch::<u32>::default();
        assert!(!epoch.wait_outstanding::<()>(|_| panic!("no fence")).unwrap());
        assert_eq!(epoch.retire(), 1);
        assert!(epoch.advance_now::<()>(|| Ok(7), |_| panic!()).unwrap());
        // Retired while the fence is outstanding: needs the next one.
        assert_eq!(epoch.retire(), 2);
        assert!(epoch.wait_outstanding(|f| if *f == 7 { Err(()) } else { Ok(()) }).is_err());
        assert_eq!(epoch.completed(), 0, "a failed wait publishes nothing");
        assert!(epoch.wait_outstanding::<()>(|f| { assert_eq!(*f, 7); Ok(()) }).unwrap());
        assert_eq!(epoch.completed(), 1);
        assert!(epoch.has_retirements(), "the later return still waits for its own fence");
        assert!(!epoch.wait_outstanding::<()>(|_| panic!("already published")).unwrap());
        assert!(epoch.advance_now::<()>(|| Ok(8), |_| panic!()).unwrap());
        assert!(epoch.wait_outstanding::<()>(|f| { assert_eq!(*f, 8); Ok(()) }).unwrap());
        assert_eq!(epoch.completed(), 2);
    }

    #[test]
    fn advance_now_errors_publish_nothing() {
        let mut epoch = Epoch::<()>::default();
        epoch.retire();
        assert!(epoch.advance_now(|| Err(()), |_| panic!()).is_err());
        assert_eq!(epoch.completed(), 0);
        assert!(epoch.has_retirements());
        assert!(epoch.advance_now(|| Ok::<_, ()>(()), |_| panic!()).unwrap());
        assert!(epoch.advance_now(|| panic!(), |_| Err(())).is_err());
        assert_eq!(epoch.completed(), 0);
        // The lazy path and the eager path share the state: `advance` publishes the outstanding fence.
        epoch.advance(|| panic!(), |_| Ok::<_, ()>(true)).unwrap();
        assert_eq!(epoch.completed(), 1);
    }
}
