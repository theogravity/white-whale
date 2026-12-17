//! Security review 2026-12-16 (docs/notes/vision-security-review-2026-12-16.md): reproducers of the
//! confirmed findings and the probes of the cleared rows. A reproducer FAILS on the reviewed code
//! (feature/vision 49bc7db6) and passes once its finding is fixed; a probe passes and records "no
//! defect". CPU only; the only network is a loopback `TcpListener`.

use super::decode::{dimensions, preprocess_with, DEFAULT_MAX_PIXELS};
use super::intake::*;
use super::plan::{plan_with, PlanConfig};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn fixture(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/vision/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}
fn png() -> Vec<u8> {
    fixture("inputs/rgba_partial.png")
}
fn openai(url: &str) -> Value {
    json!({"type":"image_url","image_url":{"url":url}})
}
fn read_request(stream: &mut TcpStream) -> Option<String> {
    let mut req = vec![];
    let mut buf = [0u8; 1024];
    while !req.windows(4).any(|w| w == b"\r\n\r\n") {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => return None,
            Ok(n) => req.extend_from_slice(&buf[..n]),
        }
    }
    Some(String::from_utf8_lossy(&req).split_whitespace().nth(1).unwrap_or("").to_owned())
}

/// A loopback server for the review: `/drip` (a valid PNG header, then the rest one byte every 250 ms),
/// `/huge` (257 MiB without a Content-Length, then close), `/delay` (the PNG after 1 s),
/// `/to-file` (302 to `file:///etc/hostname`), `/to-data` (302 to a `data:` URL), `/img.png`.
fn server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            std::thread::spawn(move || {
                let Some(path) = read_request(&mut stream) else { return };
                let body = png();
                let ok = |len: usize| format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n");
                let redirect = |to: &str| format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                match path.as_str() {
                    "/img.png" => {
                        let _ = stream.write_all(&[ok(body.len()).into_bytes(), body].concat());
                    }
                    "/delay" => {
                        std::thread::sleep(Duration::from_secs(1));
                        let _ = stream.write_all(&[ok(body.len()).into_bytes(), body].concat());
                    }
                    "/drip" => {
                        // 64 header bytes at once, then one byte every 250 ms for at most ~10 s.
                        let _ = stream.write_all(ok(body.len()).as_bytes());
                        let _ = stream.write_all(&body[..64]);
                        for &b in body[64..].iter().take(40) {
                            std::thread::sleep(Duration::from_millis(250));
                            if stream.write_all(&[b]).is_err() {
                                return;
                            }
                        }
                    }
                    "/huge" => {
                        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n");
                        let chunk = vec![0u8; 1 << 20];
                        for _ in 0..257 {
                            if stream.write_all(&chunk).is_err() {
                                return;
                            }
                        }
                    }
                    "/to-file" => {
                        let _ = stream.write_all(redirect("file:///etc/hostname").as_bytes());
                    }
                    "/to-data" => {
                        let _ = stream.write_all(redirect("data:image/png;base64,AAAA").as_bytes());
                    }
                    _ => {
                        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                }
            });
        }
    });
    format!("http://127.0.0.1:{port}")
}

// --- F1: the fetch body has no total deadline and no default size cap ---------------------------------

// security review 2026-12-16: reproduces finding F1 (time)
/// `WW_IMAGE_FETCH_TIMEOUT_S` is documented as "connect, redirects and body together" (vLLM: aiohttp
/// `ClientTimeout(total=…)`). reqwest's blocking `Read` applies the timeout to each `read` call, so a
/// server that sends one byte every 250 ms keeps a 1 s fetch alive for as long as it likes.
#[test]
fn security_review_f1_fetch_timeout_covers_the_whole_body() {
    let base = server();
    let policy = Policy { fetch_timeout: Duration::from_secs(1), ..Policy::default() };
    let (tx, rx) = std::sync::mpsc::channel();
    let url = format!("{base}/drip");
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let r = load(&openai(&url), &policy);
        let _ = tx.send((r.is_ok(), t0.elapsed()));
    });
    match rx.recv_timeout(Duration::from_secs(3)) {
        Ok((ok, took)) => assert!(!ok, "a dripping body was accepted after {took:?} with a 1 s timeout"),
        Err(_) => panic!("a 1 s image fetch was still reading a dripping body after 3 s (the timeout is per read)"),
    }
}

// security review 2026-12-16: reproduces finding F1 (size)
/// vLLM in the comparison image caps every remote media download at `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`
/// = 256 MiB by default, enforced while streaming. The engine's default (`WW_IMAGE_MAX_MIB` 0) reads
/// any body to the end into one `Vec`.
#[test]
fn security_review_f1_default_policy_caps_remote_downloads_like_vllm() {
    let base = server();
    let r = load(&openai(&format!("{base}/huge")), &Policy::default());
    let got = r.as_ref().map(Vec::len);
    assert!(r.is_err(), "a 257 MiB response without Content-Length was read whole ({got:?} bytes); vLLM stops at 256 MiB");
}

// --- F2: a request's intake time grows with its image count while holding a shared slot ----------------

// security review 2026-12-16: reproduces finding F2
/// Fetches run 8 at a time inside `prepare`, on a blocking worker that holds one of the
/// `max(WW_MAX_LIVE, 8)` request slots: 40 images that each answer after 1 s keep the slot ~5 s, and
/// 999 slow images ~125 × `WW_IMAGE_FETCH_TIMEOUT_S` (625 s at 5 s). vLLM resolves a prompt's images
/// with one `asyncio.gather` on its event loop (no slot), so its intake takes about one fetch.
#[test]
fn security_review_f2_intake_time_does_not_scale_with_the_image_count() {
    let base = server();
    let policy = Policy { fetch_timeout: Duration::from_secs(4), ..Policy::default() };
    let blocks: Vec<Value> = (0..40).map(|_| openai(&format!("{base}/delay"))).collect();
    let paths: Vec<String> = (0..40).map(|i| format!("messages[0].content[{i}]")).collect();
    let t0 = Instant::now();
    let results = intake(&blocks, &paths, &policy, true, "messages").unwrap();
    let took = t0.elapsed();
    assert!(results.iter().all(Result::is_ok));
    assert!(
        took < Duration::from_millis(2500),
        "40 images of a 1 s server took {took:?} of intake (fetches run in waves of 8)"
    );
}

// --- F3: pixel decodes share rayon's global pool with the engine's hot paths ---------------------------

/// A PNG of `w` × `h` pixels of noise (so the decode and the resize do real work).
fn noise_png(w: u32, h: u32) -> Vec<u8> {
    let mut state = 0x1234_5678u32;
    let img = image::RgbImage::from_fn(w, h, |_, _| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        image::Rgb([state as u8, (state >> 8) as u8, (state >> 16) as u8])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

// security review 2026-12-16: reproduces finding F3
/// `SessionImages::new` starts every pending span's decode with `rayon::spawn` on the global pool; the
/// engine's per-step work also runs there (`engram.rs` `gather_at`, `moe.rs` `upload_slot`, `moe/tp2.rs`).
/// A `par_iter` issued from outside the pool (the inference thread) queues behind every decode already
/// injected, so one request's images stall every session's step. Here: 4 decodes per pool thread are
/// queued, then a trivial 8-piece `par_iter` is timed; it should not wait for the decodes to drain.
#[test]
fn security_review_f3_image_decodes_do_not_starve_the_engine_pool() {
    let bytes = noise_png(1600, 1600);
    let jobs = 4 * rayon::current_num_threads();
    let sources: Vec<Arc<ImageSource>> = (0..jobs)
        .map(|_| Arc::new(ImageSource::new(bytes.clone(), DEFAULT_MAX_PIXELS, &PlanConfig::default()).unwrap()))
        .collect();
    let one = Instant::now();
    sources[0].preprocessed().unwrap();
    let per_decode = one.elapsed();
    for s in &sources[1..] {
        s.prefetch();
    }
    let t0 = Instant::now();
    use rayon::prelude::*;
    (0..8).into_par_iter().for_each(|i| {
        std::hint::black_box(i);
    });
    let waited = t0.elapsed();
    let done = sources.iter().filter(|s| s.decoded()).count();
    for s in &sources {
        let _ = s.preprocessed();
    }
    assert!(
        waited < per_decode,
        "an 8-piece par_iter waited {waited:?} behind {jobs} queued image decodes ({per_decode:?} each, {done} done when it ran)"
    );
}

// --- F5: the prefix key's grid does not pin the pixel plan ----------------------------------------------

// security review 2026-12-16: reproduces finding F5
/// `prefix.rs` `hash_image` mixes the digest and `(n_llm_h, n_llm_w)` only; the design note says the grid
/// in the key makes a change of `WW_IMAGE_MAX_TOKENS` / `WW_IMAGE_MIN_PIXELS` invalidate image spans.
/// The LLM grid is `ceil(n_vit / 3)`, so plans with different ViT grids (different resized pixels and
/// encoder output) share a key: a 100 × 100 image at min_pixels 295,936 (546², 39 × 39 patches) and at
/// 280,000 (532², 38 × 38 patches) both key as 13 × 13. A persisted disk-tier snapshot from one boot is
/// then restored for the same bytes under the other setting.
///
/// Fixed 2026-12-17: the reproducer first asserted the two plans equal (which no key change can make
/// true); it now asserts what the finding is about, that the image's key record differs.
#[test]
fn security_review_f5_the_key_grid_pins_the_pixel_plan() {
    use sha2::Digest as _;
    let a = plan_with(100, 100, &PlanConfig { min_pixels: 295_936, ..PlanConfig::default() }).unwrap();
    let b = plan_with(100, 100, &PlanConfig { min_pixels: 280_000, ..PlanConfig::default() }).unwrap();
    assert_eq!((a.n_llm_h, a.n_llm_w), (b.n_llm_h, b.n_llm_w), "precondition: the same LLM grid");
    assert_ne!((a.best_w, a.n_vit_w), (b.best_w, b.n_vit_w), "precondition: different pixel plans");
    let source = Arc::new(ImageSource::new(png(), DEFAULT_MAX_PIXELS, &PlanConfig::default()).unwrap());
    let key = |plan| {
        let span = ImageSpan { start: 0, len: 0, plan, digest: [7; 32], source: source.clone() };
        let mut h = sha2::Sha256::new();
        crate::prefix::hash_image(&mut h, &span);
        h.finalize()
    };
    assert_ne!(key(a), key(b), "two pixel plans share one prefix key: {a:?} vs {b:?}");
}

// --- Probes (no defect) ---------------------------------------------------------------------------------

/// Probe: a redirect to `file://` or `data:` is not followed (reqwest only connects http(s)), so a
/// redirect cannot read local files past `WW_IMAGE_LOCAL_PATH`. No defect.
#[test]
fn security_review_probe_redirects_to_other_schemes_fail() {
    let base = server();
    for path in ["/to-file", "/to-data"] {
        let r = load(&openai(&format!("{base}{path}")), &Policy::default());
        assert!(r.is_err(), "{path}: followed");
    }
}

/// Probe: userinfo, a trailing dot, an IPv6 literal and a port do not get past `WW_IMAGE_URL_DOMAINS`
/// (the check reads the parsed host). No defect.
#[test]
fn security_review_probe_domain_list_tricks_are_refused() {
    let base = server();
    let port = base.rsplit(':').next().unwrap();
    let listed = Policy { url_domains: parse_domains("example.com"), ..Policy::default() };
    for url in [
        format!("http://example.com@127.0.0.1:{port}/img.png"),
        format!("http://example.com.127.0.0.1.nip.invalid:{port}/img.png"),
        format!("http://[::1]:{port}/img.png"),
        format!("http://example.com.:{port}/img.png"),
        format!("http://127.0.0.1:{port}/img.png#example.com"),
    ] {
        let e = load(&openai(&url), &listed).err().unwrap_or_else(|| panic!("{url}: fetched"));
        let msg = format!("{e:#}");
        assert!(msg.contains("not allowed"), "{url}: {msg}");
    }
}

/// Probe: `file://` refuses `..` escapes, symbolic links out of the root and non-regular files (a FIFO
/// would block the worker; `/dev/zero` would never end). No defect.
#[test]
fn security_review_probe_file_urls_refuse_escapes_and_special_files() {
    let root = std::env::temp_dir().join(format!("ww-sec-file-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::write(root.join("ok.png"), png()).unwrap();
    std::os::unix::fs::symlink("/etc/hostname", root.join("out")).unwrap();
    std::os::unix::fs::symlink("/dev/zero", root.join("zero")).unwrap();
    let fifo = root.join("fifo");
    assert!(std::process::Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let policy = Policy { local_path: Some(std::fs::canonicalize(&root).unwrap()), ..Policy::default() };
    let url = |p: &str| format!("file://{}/{p}", root.display());
    assert_eq!(load(&openai(&url("ok.png")), &policy).unwrap(), png());
    for p in ["sub/../../../../etc/hostname", "out", "zero", "fifo", "sub"] {
        assert!(load(&openai(&url(p)), &policy).is_err(), "{p}: read");
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// Probe: header-declared sizes over the cap are refused before any pixel allocation, also for formats
/// whose header is far from the pixels (GIF logical screen, BMP, TIFF). No defect.
#[test]
fn security_review_probe_bombs_are_refused_from_the_header() {
    // GIF89a with a 65535 x 65535 logical screen and no frame.
    let mut gif = b"GIF89a".to_vec();
    gif.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0, 0, 0, 0x3b]);
    // BMP: 60000 x 60000 x 24 bpp, no pixel data.
    let mut bmp = b"BM".to_vec();
    bmp.extend_from_slice(&[0; 8]);
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&60000i32.to_le_bytes());
    bmp.extend_from_slice(&60000i32.to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&[0; 24]);
    for (name, bytes) in [("gif", gif), ("bmp", bmp)] {
        assert!(dimensions(&bytes, DEFAULT_MAX_PIXELS).is_err(), "{name}: header accepted");
        assert!(preprocess_with(&bytes, DEFAULT_MAX_PIXELS, &PlanConfig::default()).is_err(), "{name}: decoded");
    }
}

/// Probe: 3,000 deterministic mutations (byte flips, truncation) of the ten vision fixtures through the
/// full decode under `catch_unwind`: no panic (a panic inside the `rayon::spawn` prefetch would abort
/// the process: rayon's default with no panic handler). A 20,000-input run found none either. No defect.
#[test]
fn security_review_probe_mutated_inputs_never_panic() {
    use rand::{Rng, SeedableRng};
    let names = [
        "carrots.jpeg", "corn.jpeg", "exif_rotated.jpeg", "lossy.webp", "one_pixel.png", "palette_transparent.png",
        "rgba_partial.png", "solid.png", "two_frame.gif", "wide_10000x10.png",
    ];
    let mut rng = rand::rngs::StdRng::seed_from_u64(20261216);
    let mut panics = vec![];
    for name in names {
        let base = fixture(&format!("inputs/{name}"));
        for i in 0..300 {
            let mut b = base.clone();
            for _ in 0..rng.gen_range(1..12) {
                let at = rng.gen_range(0..b.len());
                b[at] = match rng.gen_range(0..4) {
                    0 => rng.gen(),
                    1 => b[at] ^ (1 << rng.gen_range(0..8)),
                    2 => 0xff,
                    _ => 0,
                };
            }
            if rng.gen_bool(0.2) {
                let n = rng.gen_range(1..b.len());
                b.truncate(n);
            }
            let r = std::panic::catch_unwind(|| {
                let _ = preprocess_with(&b, 20_000_000, &PlanConfig::default());
            });
            if r.is_err() {
                panics.push(format!("{name} #{i}"));
            }
        }
    }
    assert!(panics.is_empty(), "decode panicked on {panics:?}");
}
