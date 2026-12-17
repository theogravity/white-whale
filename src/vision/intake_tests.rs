//! Block shapes, the URL policy (a loopback HTTP server, no external network), `file://`, the
//! limits, counting and the span expansion.

use super::*;
use serde_json::json;
use std::io::{Read, Write};
use std::net::TcpListener;

fn fixture(path: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/vision/{path}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}
fn png() -> Vec<u8> {
    fixture("inputs/rgba_partial.png")
}
fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}
fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", b64(bytes))
}
fn openai(url: &str) -> Value {
    json!({"type":"image_url","image_url":{"url":url,"detail":"high"}})
}
fn err(r: Result<Vec<u8>>) -> (String, bool) {
    let e = r.err().expect("an error");
    (format!("{e:#}"), e.downcast_ref::<super::super::error::Failure>().is_some_and(|f| f.policy))
}

/// A loopback HTTP/1.1 server: `/img.png` (200), `/redirect` (302 to `/img.png` on the same
/// host), `/redirect-localhost` (302 to `localhost`), `/missing` (404), `/slow` (answers after 3 s).
fn server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = png();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let body = body.clone();
            std::thread::spawn(move || {
                let mut req = vec![];
                let mut buf = [0u8; 1024];
                while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => return,
                        Ok(n) => req.extend_from_slice(&buf[..n]),
                    }
                }
                let path = String::from_utf8_lossy(&req).split_whitespace().nth(1).unwrap_or("").to_owned();
                let head = |status: &str, extra: &str, len: usize| {
                    format!("HTTP/1.1 {status}\r\nContent-Length: {len}\r\nConnection: close\r\n{extra}\r\n")
                };
                let reply: Vec<u8> = match path.as_str() {
                    "/img.png" => [head("200 OK", "Content-Type: image/png\r\n", body.len()).into_bytes(), body].concat(),
                    "/redirect" => head("302 Found", &format!("Location: http://127.0.0.1:{port}/img.png\r\n"), 0).into_bytes(),
                    "/redirect-localhost" => {
                        head("302 Found", &format!("Location: http://localhost:{port}/img.png\r\n"), 0).into_bytes()
                    }
                    "/slow" => {
                        std::thread::sleep(Duration::from_secs(3));
                        [head("200 OK", "", body.len()).into_bytes(), body].concat()
                    }
                    _ => head("404 Not Found", "", 0).into_bytes(),
                };
                let _ = stream.write_all(&reply);
            });
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[test]
fn block_shapes_of_the_three_wires() {
    let bytes = png();
    let url = data_url(&bytes);
    let policy = Policy::default();
    for block in [
        openai(&url),
        json!({"type":"image_url","image_url":url}),
        json!({"type":"input_image","image_url":url,"detail":"auto"}),
        json!({"type":"input_image","image_url":{"url":url}}),
        json!({"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":b64(&bytes)}}),
        json!({"type":"image","source":{"type":"url","url":url}}),
    ] {
        assert_eq!(load(&block, &policy).unwrap(), bytes, "{block}");
    }
    // Base64 with line breaks and without padding.
    let wrapped = b64(&bytes).trim_end_matches('=').as_bytes().chunks(76).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>().join("\n");
    let block = json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":wrapped}});
    assert_eq!(load(&block, &policy).unwrap(), bytes);
    for (block, want, is_refused) in [
        (json!({"type":"input_image","file_id":"file-1"}), "file_id is not supported", true),
        (json!({"type":"image","source":{"type":"file","file_id":"f"}}), "source type file is not supported", true),
        (json!({"type":"image","source":{}}), "does not contain a valid source", false),
        (json!({"type":"image_url","image_url":{"detail":"low"}}), "has no url", false),
        (openai("data:image/png,rawbytes"), "unsupported data URL encoding", false),
        (openai("data:image/png;base64,@@@"), "invalid base64", false),
        (openai("/etc/passwd"), "unsupported image URL", true),
        (openai("ftp://example.com/a.png"), "unsupported image URL", true),
    ] {
        let (msg, r) = err(load(&block, &policy));
        assert!(msg.contains(want), "{block}: {msg}");
        assert_eq!(r, is_refused, "{block}: {msg}");
    }
}

#[test]
fn http_urls_follow_the_fetch_switch_the_domain_list_and_redirects() {
    let base = server();
    let bytes = png();
    let policy = Policy::default();
    assert_eq!(load(&openai(&format!("{base}/img.png")), &policy).unwrap(), bytes);
    assert_eq!(load(&openai(&format!("{base}/redirect")), &policy).unwrap(), bytes);
    let (msg, r) = err(load(&openai(&format!("{base}/missing")), &policy));
    assert!(msg.contains("HTTP 404") && !r, "{msg}");

    let off = Policy { url_fetch: false, ..Policy::default() };
    let (msg, r) = err(load(&openai(&format!("{base}/img.png")), &off));
    assert!(msg.contains("WW_IMAGE_URL_FETCH=0") && r, "{msg}");

    let listed = Policy { url_domains: parse_domains(" 127.0.0.1 , Example.com"), ..Policy::default() };
    assert_eq!(listed.url_domains, ["127.0.0.1", "example.com"]);
    assert_eq!(load(&openai(&format!("{base}/redirect")), &listed).unwrap(), bytes);
    let (msg, r) = err(load(&openai(&format!("{base}/redirect-localhost")), &listed));
    assert!(msg.contains("localhost is not allowed") && r, "{msg}");
    let other = Policy { url_domains: parse_domains("example.com"), ..Policy::default() };
    let (msg, r) = err(load(&openai(&format!("{base}/img.png")), &other));
    assert!(msg.contains("127.0.0.1 is not allowed (WW_IMAGE_URL_DOMAINS)") && r, "{msg}");

    let capped = Policy { max_bytes: Some(1000), ..Policy::default() };
    let (msg, _) = err(load(&openai(&format!("{base}/img.png")), &capped));
    assert!(msg.contains("WW_IMAGE_MAX_MIB"), "{msg}");

    let quick = Policy { fetch_timeout: Duration::from_secs(1), ..Policy::default() };
    let t0 = Instant::now();
    let (msg, r) = err(load(&openai(&format!("{base}/slow")), &quick));
    assert!(msg.contains("timed out after 1 s (WW_IMAGE_FETCH_TIMEOUT_S)") && !r, "{msg}");
    assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
}

#[test]
fn file_urls_resolve_only_under_the_local_path() {
    let dir = tempfile::tempdir().unwrap();
    let inside = dir.path().join("allowed");
    std::fs::create_dir(&inside).unwrap();
    std::fs::write(inside.join("a.png"), png()).unwrap();
    std::fs::write(dir.path().join("outside.png"), png()).unwrap();
    std::os::unix::fs::symlink(dir.path().join("outside.png"), inside.join("link.png")).unwrap();
    let url = |p: &std::path::Path| openai(&reqwest::Url::from_file_path(p).unwrap().to_string());

    let (msg, r) = err(load(&url(&inside.join("a.png")), &Policy::default()));
    assert!(msg.contains("WW_IMAGE_LOCAL_PATH is unset") && r, "{msg}");
    let policy = Policy { local_path: Some(std::fs::canonicalize(&inside).unwrap()), ..Policy::default() };
    assert_eq!(load(&url(&inside.join("a.png")), &policy).unwrap(), png());
    for p in [dir.path().join("outside.png"), inside.join("link.png"), inside.join("../outside.png"), inside.join("none.png")] {
        let (msg, r) = err(load(&url(&p), &policy));
        assert!(msg.contains("not a readable file under WW_IMAGE_LOCAL_PATH") && r, "{}: {msg}", p.display());
    }
    let capped = Policy { max_bytes: Some(100), ..policy };
    assert!(err(load(&url(&inside.join("a.png")), &capped)).0.contains("WW_IMAGE_MAX_MIB"));
}

#[test]
fn intake_counts_from_the_header_and_names_the_failing_image() {
    let good = openai(&data_url(&png()));
    let blocks = [good.clone(), openai(&data_url(&fixture("inputs/wide_10000x10.png")))];
    let counted = ok(intake(&blocks, &paths(2), &Policy::default(), true, "messages").unwrap());
    assert!(counted.iter().all(|i| matches!(i, Intaken::Counted(_))));
    let decoded = ok(intake(&blocks, &paths(2), &Policy::default(), false, "messages").unwrap());
    for (c, d) in counted.iter().zip(&decoded) {
        assert_eq!(c.plan(), d.plan());
        let Intaken::Loaded(src) = d else { panic!("not loaded") };
        assert!(!src.decoded(), "intake decodes no pixel");
        let p = src.preprocessed().unwrap();
        assert_eq!(p.patches.len(), p.plan.patches() * super::super::plan::PATCH_FEATURES);
    }
    // The pixel cap holds in count mode too (from the header); each image is its result.
    let capped = Policy { max_pixels: 99_999, ..Policy::default() };
    let out = intake(&blocks, &paths(2), &capped, true, "messages").unwrap();
    assert!(out[0].is_ok());
    let e = out[1].as_ref().err().unwrap();
    assert_eq!((e.code, e.param.as_str(), e.reason.as_str()), (ImageErrorCode::ImageTooLarge, "p[1]", "over WW_IMAGE_MAX_PIXELS"));
    assert!(e.message.starts_with("image 2: ") && e.message.contains("WW_IMAGE_MAX_PIXELS"), "{}", e.message);
    let out = intake(&[good.clone(), openai("data:image/png;base64,AAAA"), openai("x")], &paths(3), &Policy::default(), false, "messages").unwrap();
    let e = out[1].as_ref().err().unwrap();
    assert_eq!((e.code, e.reason.as_str()), (ImageErrorCode::InvalidImageFormat, "unrecognised image format"));
    assert!(e.message.starts_with("image 2: "), "{}", e.message);
    let e = out[2].as_ref().err().unwrap();
    assert_eq!((e.code, e.policy, e.reason.as_str()), (ImageErrorCode::InvalidImageUrl, true, "unsupported image URL scheme"));
    assert_eq!(e.placeholder_text(), "[image could not be processed: invalid_image_url: unsupported image URL scheme]");
    let few = Policy { max_per_request: 1, ..Policy::default() };
    let e = intake(&blocks, &paths(2), &few, false, "input").err().unwrap();
    let e = e.downcast_ref::<ImageError>().unwrap();
    assert_eq!((e.code, e.param.as_str()), (ImageErrorCode::TooManyImages, "input"));
    assert!(e.message.contains("2 images, over the limit of 1 per request (WW_IMAGE_MAX_PER_REQUEST)"), "{}", e.message);
    assert!(intake(&blocks[..1], &paths(1), &few, false, "messages").is_ok());
}

fn paths(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("p[{i}]")).collect()
}
fn ok(v: Vec<std::result::Result<Intaken, ImageError>>) -> Vec<Intaken> {
    v.into_iter().map(|r| r.unwrap_or_else(|e| panic!("{e}"))).collect()
}

#[test]
fn placeholders_expand_into_spans_in_order() {
    let blocks = [openai(&data_url(&png())), openai(&data_url(&fixture("inputs/one_pixel.png")))];
    let images = ok(intake(&blocks, &paths(2), &Policy::default(), false, "messages").unwrap());
    let (t0, t1) = (images[0].plan().tokens(), images[1].plan().tokens());
    let ids = vec![1, 2, IMAGE_TOKEN_ID, 3, IMAGE_TOKEN_ID, 4];
    let (out, spans) = expand(ids, &images).unwrap();
    assert_eq!(out.len(), 6 - 2 + t0 + t1);
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].start, spans[0].len), (2, t0));
    assert_eq!((spans[1].start, spans[1].len), (2 + t0 + 1, t1));
    assert!(out[2..2 + t0].iter().all(|&t| t == IMAGE_TOKEN_ID));
    assert_eq!(out[2 + t0], 3);
    assert_eq!(out[out.len() - 1], 4);
    assert_eq!(spans[0].digest, <[u8; 32]>::from(<sha2::Sha256 as sha2::Digest>::digest(png())));
    // Counted images expand the ids but carry no span.
    let counted = ok(intake(&blocks, &paths(2), &Policy::default(), true, "messages").unwrap());
    let (out2, spans2) = expand(vec![1, 2, IMAGE_TOKEN_ID, 3, IMAGE_TOKEN_ID, 4], &counted).unwrap();
    assert_eq!((out2, spans2.len()), (out, 0));
    let e = expand(vec![IMAGE_TOKEN_ID], &images).err().unwrap().to_string();
    assert!(e.contains("1 image placeholders for 2 images"), "{e}");
}

/// F2 (security review 2026-12-16): one budget for a request's whole intake. An image whose host
/// outlasts `WW_IMAGE_INTAKE_TIMEOUT_S` fails with `invalid_image_url` when the budget ends; the other
/// images of the request are unaffected.
#[test]
fn the_intake_budget_ends_every_unfinished_image() {
    let base = server();
    let policy = Policy { fetch_timeout: Duration::from_secs(10), intake_timeout: Duration::from_secs(1), ..Policy::default() };
    let blocks = [openai(&format!("{base}/slow")), openai(&data_url(&png()))];
    let t0 = Instant::now();
    let results = intake(&blocks, &paths(2), &policy, true, "messages").unwrap();
    assert!(t0.elapsed() < Duration::from_millis(2500), "{:?}", t0.elapsed());
    let e = results[0].as_ref().err().expect("the slow image failed");
    assert_eq!((e.code, e.param.as_str()), (ImageErrorCode::InvalidImageUrl, "p[0]"));
    assert!(e.message.contains("within 1 s (WW_IMAGE_INTAKE_TIMEOUT_S)"), "{}", e.message);
    assert!(results[1].is_ok());
}

/// F1 (security review 2026-12-16): `WW_IMAGE_MAX_MIB` defaults to vLLM's 256 MiB download cap and
/// also bounds base64 data and data URLs (refused from the encoded length before decoding).
#[test]
fn the_byte_cap_defaults_to_vllms_and_covers_inline_data() {
    assert_eq!(Policy::default().max_bytes, Some(256 << 20));
    let capped = Policy { max_bytes: Some(1000), ..Policy::default() };
    let big = vec![0u8; 4000];
    for block in [openai(&data_url(&big)), json!({"type":"image","source":{"type":"base64","data":b64(&big)}})] {
        let (msg, _) = err(load(&block, &capped));
        assert!(msg.contains("over the limit of 0 MiB (WW_IMAGE_MAX_MIB)"), "{msg}");
    }
    assert_eq!(load(&openai(&data_url(&[1u8; 1000])), &capped).unwrap().len(), 1000);
    assert!(err(load(&openai(&data_url(&[1u8; 1001])), &capped)).0.contains("1001 bytes"));
}

/// The lazy decode: intake reads headers only; `preprocessed` decodes once across concurrent
/// callers and equals `preprocess`; a broken body behind a good header fails at decode, cached.
#[test]
fn image_sources_decode_lazily_and_once() {
    let bytes = fixture("inputs/corn.jpeg");
    let images = ok(intake(&[openai(&data_url(&bytes))], &paths(1), &Policy::default(), false, "messages").unwrap());
    let Intaken::Loaded(src) = &images[0] else { panic!("not loaded") };
    assert!(!src.decoded());
    let (_, spans) = expand(vec![IMAGE_TOKEN_ID], &images).unwrap();
    assert!(!spans[0].source.decoded(), "expand reads only the plan");
    let before = stats::stats(true, false).decode_ms_total;
    let ptrs: Vec<usize> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..8).map(|_| s.spawn(|| src.preprocessed().unwrap() as *const Preprocessed as usize)).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(ptrs.windows(2).all(|w| w[0] == w[1]), "one cached decode");
    let want = super::super::decode::preprocess(&bytes, DEFAULT_MAX_PIXELS).unwrap();
    let got = src.preprocessed().unwrap();
    assert_eq!((got.plan, &got.patches, got.digest), (want.plan, &want.patches, want.digest));
    assert_eq!(src.digest, want.digest);
    assert!(stats::stats(true, false).decode_ms_total > before);
    // prefetch after the decode is a no-op; on a fresh source it decodes in the background once.
    src.prefetch();
    let fresh = Arc::new(ImageSource::new(bytes.clone(), DEFAULT_MAX_PIXELS, &PlanConfig::default()).unwrap());
    fresh.prefetch();
    fresh.prefetch();
    let _ = fresh.preprocessed().unwrap();
    assert!(fresh.decoded());
    // A valid PNG header with a truncated body: intake accepts it, the decode fails (and stays failed).
    let mut png = png();
    png.truncate(png.len() / 2);
    let broken = ImageSource::new(png, DEFAULT_MAX_PIXELS, &PlanConfig::default()).unwrap();
    let e1 = broken.preprocessed().err().unwrap().to_string();
    assert_eq!(broken.preprocessed().err().unwrap().to_string(), e1);
}

/// `WW_IMAGE_URL_INSECURE_TLS`: off by default; on, the fetch client is built without certificate
/// and host-name verification (the builder's settings; no HTTPS fixture). The parse is the registry's
/// strict 0/1 switch.
#[test]
fn insecure_tls_reaches_the_client_builder() {
    assert!(!Policy::default().insecure_tls);
    let off = format!("{:?}", client_builder(&Policy::default()));
    assert!(!off.contains("danger_accept_invalid"), "{off}");
    let on = format!("{:?}", client_builder(&Policy { insecure_tls: true, ..Policy::default() }));
    assert!(on.contains("danger_accept_invalid_certs") && on.contains("danger_accept_invalid_hostnames"), "{on}");
    assert_eq!(crate::env::parse_bool01(Some("1")), Ok(Some(true)));
    assert!(crate::env_registry::BOOL01.contains(&"WW_IMAGE_URL_INSECURE_TLS"));
}

/// The boot checks of the grid settings: `WW_IMAGE_MAX_TOKENS` 16..=4096 (`env::INTS`, the same
/// range as `MAX_TOKENS_RANGE`), `WW_IMAGE_MIN_PIXELS` 1..=`WW_IMAGE_MAX_PIXELS`.
#[test]
fn grid_settings_are_checked_at_boot() {
    let spec = crate::env::int_spec("WW_IMAGE_MAX_TOKENS").unwrap();
    let range = super::super::plan::MAX_TOKENS_RANGE;
    assert_eq!((spec.min, spec.max), (*range.start() as u64, *range.end() as u64));
    for (v, ok) in [("15", false), ("16", true), ("1024", true), ("4096", true), ("4097", false), ("1k", false)] {
        assert_eq!(spec.parse(v).is_ok(), ok, "{v}");
    }
    let check = |min: Option<&str>, max: Option<&str>| {
        let (min, max) = (min.map(str::to_owned), max.map(str::to_owned));
        check_min_pixels(&move |name: &str| match name {
            "WW_IMAGE_MIN_PIXELS" => min.clone(),
            "WW_IMAGE_MAX_PIXELS" => max.clone(),
            _ => None,
        })
    };
    assert!(check(None, None).is_ok());
    assert!(check(Some("1"), None).is_ok());
    assert!(check(Some("178956970"), None).is_ok());
    let e = check(Some("178956971"), None).unwrap_err();
    assert!(e.contains("WW_IMAGE_MIN_PIXELS") && e.contains("1..=178956970"), "{e}");
    assert!(check(Some("0"), None).is_err());
    assert!(check(Some("100"), Some("99")).is_err());
    assert!(check(Some("99"), Some("99")).is_ok());
    assert!(check(Some("x"), None).is_err());
    assert_eq!(parse_min_pixels(None, 5), Ok(super::super::plan::MIN_PIXELS));
}

/// The policy's grid settings reach counting, the spans and the decode.
#[test]
fn the_token_budget_reaches_intake_and_the_decode() {
    let small = Policy { plan: PlanConfig { max_tokens: 64, ..PlanConfig::default() }, ..Policy::default() };
    let blocks = [openai(&data_url(&fixture("inputs/corn.jpeg")))];
    let counted = ok(intake(&blocks, &paths(1), &small, true, "messages").unwrap());
    let loaded = ok(intake(&blocks, &paths(1), &small, false, "messages").unwrap());
    assert!(counted[0].plan().tokens() <= 64 && counted[0].plan() == loaded[0].plan());
    let Intaken::Loaded(src) = &loaded[0] else { panic!() };
    assert_eq!(src.preprocessed().unwrap().plan, src.plan);
    let full = ok(intake(&blocks, &paths(1), &Policy::default(), true, "messages").unwrap());
    assert!(full[0].plan().tokens() > 64);
}

/// L5 (security review 2026-12-16): a decoder panic is that image's `invalid_image_format` error, not
/// a process abort or a dead decode thread.
#[test]
fn a_decoder_panic_is_an_image_error() {
    let e = guarded(|| panic!("decoder bug")).err().expect("an error");
    let f = e.downcast_ref::<super::super::error::Failure>().expect("typed");
    assert_eq!((f.code, f.reason.as_str()), (ImageErrorCode::InvalidImageFormat, "cannot decode the image"));
    assert!(format!("{e:#}").contains("panicked"));
}

/// L2 (security review 2026-12-16): an image with a valid header and an undecodable body passes intake
/// once and fails at its lazy decode; that failure is recorded by digest, so the next request with the
/// same bytes (a resent history) gets the image's `invalid_image_format` at intake, counting included,
/// and is substituted or refused there instead of failing mid-prefill again. Other bytes pass.
#[test]
fn a_body_broken_image_fails_at_intake_after_its_first_decode() {
    let mut broken = png();
    broken.truncate(broken.len() / 2);
    // Bytes no other test uses (the record is process-wide).
    broken.extend_from_slice(&std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos().to_le_bytes());
    let blocks = [openai(&data_url(&broken)), openai(&data_url(&png()))];
    let first = ok(intake(&blocks, &paths(2), &Policy::default(), false, "messages").unwrap());
    let Intaken::Loaded(src) = &first[0] else { panic!("not loaded") };
    let e = src.preprocessed().err().expect("the body does not decode");
    let code = e.downcast_ref::<super::super::error::Failure>().map(|f| f.code);
    assert_eq!(code, Some(ImageErrorCode::InvalidImageFormat));
    for count in [false, true] {
        let again = intake(&blocks, &paths(2), &Policy::default(), count, "messages").unwrap();
        let e = again[0].as_ref().err().unwrap_or_else(|| panic!("count={count}: accepted again"));
        assert_eq!((e.code, e.param.as_str()), (ImageErrorCode::InvalidImageFormat, "p[0]"), "count={count}");
        assert!(again[1].is_ok(), "count={count}");
    }
    assert!(!failed_decodes::is_empty());
}

/// L2: the record is bounded; the oldest digests leave first.
#[test]
fn the_failed_decode_record_is_bounded() {
    let failure = super::super::error::Failure {
        code: ImageErrorCode::InvalidImageFormat,
        reason: "cannot decode the image".into(),
        detail: "test".into(),
        policy: false,
    };
    let mut cache = failed_decodes::Cache::default();
    let digest = |i: u32| {
        let mut d = [0; 32];
        d[..4].copy_from_slice(&i.to_le_bytes());
        d
    };
    for i in 0..1100 {
        cache.insert(digest(i), &failure);
    }
    assert_eq!(cache.len(), 1024);
    assert!(cache.get(&digest(75)).is_none() && cache.get(&digest(76)).is_some() && cache.get(&digest(1099)).is_some());
}

/// L3 (security review 2026-12-16): client strings in image errors are cut at 120 characters (a data
/// URL head, a URL, a source type), and a fetch error does not echo the URL.
#[test]
fn image_errors_echo_at_most_120_characters_of_client_text() {
    let long = "x".repeat(10_000);
    let blocks = [
        openai(&format!("data:image/png;{long},AAAA")),
        openai(&format!("ftp://{long}")),
        json!({"type":"image","source":{"type":long}}),
        openai(&format!("http://127.0.0.1:9/{long}")),
    ];
    for block in blocks {
        let (msg, _) = err(load(&block, &Policy::default()));
        assert!(msg.len() < 400, "{} bytes: {}", msg.len(), &msg[..200]);
        assert!(!msg.contains(&"x".repeat(121)), "{}", &msg[..200]);
    }
}

/// L4 (security review 2026-12-16): the opened descriptor itself is checked, so a swap between the path
/// check and the open cannot escape the root: a file outside the root, or a directory inside it, opened
/// directly, is refused by `opened_under`; a regular file inside is accepted with its size.
#[test]
fn local_images_are_checked_through_the_opened_descriptor() {
    let root = std::env::temp_dir().join(format!("ww-l4-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::write(root.join("a.png"), png()).unwrap();
    let outside = std::env::temp_dir().join(format!("ww-l4-out-{}.png", std::process::id()));
    std::fs::write(&outside, png()).unwrap();
    let root = std::fs::canonicalize(&root).unwrap();
    let open = |p: &std::path::Path| std::fs::File::open(p).unwrap();
    assert_eq!(opened_under(&open(&root.join("a.png")), &root), Some(png().len() as u64));
    assert_eq!(opened_under(&open(&outside), &root), None, "outside the root");
    assert_eq!(opened_under(&open(&root.join("sub")), &root), None, "not a regular file");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_file(&outside);
}
