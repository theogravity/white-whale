//! The image decode pool (security review 2026-12-16, F3): pixel decodes run on their own few
//! threads, never on rayon's global pool, which the engine's per-step work shares (`engram.rs`
//! `gather_at`, `moe.rs` `upload_slot`, the TP2 expert fills). A queue of decodes then delays only
//! other decodes, and the inference thread never waits on one (`SessionImages::decoded_for`).
//!
//! | Setting | Default | Read |
//! |---|---|---|
//! | `WW_IMAGE_DECODE_THREADS` | 4 | at boot (`Policy::from_env` calls `configure`); the pool starts with the first decode |

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

/// `WW_IMAGE_DECODE_THREADS` default. An image at the pixel cap takes about 2 s and 2.7 GB of
/// transient memory to decode (security review estimates), so four at once stay near 11 GB.
pub const DEFAULT_THREADS: usize = 4;

type Job = Box<dyn FnOnce() + Send>;

static THREADS: AtomicUsize = AtomicUsize::new(DEFAULT_THREADS);
static POOL: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();

/// Set the pool size before its first decode (boot); later calls do not resize a running pool.
pub fn configure(threads: usize) {
    THREADS.store(threads.max(1), Ordering::Relaxed);
}

/// Queue `job` on the pool (started on first use). A panicking job is caught (the decode itself
/// turns its panic into an image error; this is the second guard) so a worker never dies.
pub fn spawn(job: impl FnOnce() + Send + 'static) {
    let sender = POOL.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..THREADS.load(Ordering::Relaxed) {
            let rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("ww-image-decode-{i}"))
                .spawn(move || work(&rx))
                .expect("spawn an image decode thread");
        }
        Mutex::new(tx)
    });
    let sender = sender.lock().unwrap_or_else(|p| p.into_inner());
    // The receivers live as long as the process: a send cannot fail.
    let _ = sender.send(Box::new(job));
}

fn work(rx: &Mutex<Receiver<Job>>) {
    loop {
        let job = match rx.lock().unwrap_or_else(|p| p.into_inner()).recv() {
            Ok(job) => job,
            Err(_) => return,
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    }
}
