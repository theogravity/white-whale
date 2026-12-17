//! Image input through the full `router(state)` (docs/notes/vision-design-2026-12-16.md §5, §7):
//! the spans reach the engine's `start` on the three wires, `http(s)` images are fetched from the
//! request's worker, a failed image is substituted and relayed as a warning (or a 400 with its code
//! under `WW_IMAGE_ON_ERROR=reject`), and token counting includes the spans.
use super::conformance_tests::{
    anthropic_body, call, call_with, openai_body, responses_body, Engine, Reply, KEY,
};
use super::*;
use crate::vision::intake::Policy;
use axum::http::StatusCode;
use base64::Engine as _;
use std::io::{Read as _, Write as _};

fn png() -> Vec<u8> {
    std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/vision/inputs/rgba_partial.png")).unwrap()
}
fn b64() -> String {
    base64::engine::general_purpose::STANDARD.encode(png())
}
fn data_url() -> String {
    format!("data:image/png;base64,{}", b64())
}
/// Positions one `rgba_partial.png` span takes.
fn span_len() -> usize {
    crate::vision::decode::preprocess(&png(), crate::vision::decode::DEFAULT_MAX_PIXELS).unwrap().plan.tokens()
}
fn post(path: &str) -> axum::http::request::Builder {
    axum::http::Request::builder().method("POST").uri(path).header("authorization", format!("Bearer {KEY}"))
}
fn with_policy(vision: Policy) -> ApiConfig {
    ApiConfig { key: Some(KEY.into()), vision, ..ApiConfig::default() }
}

fn openai_with(content: Value) -> Value {
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["messages"] = json!([{"role":"user","content":content}]);
    body
}
fn anthropic_with(content: Value) -> Value {
    let mut body = anthropic_body(DEFAULT_MODEL_ID, false);
    body["messages"] = json!([{"role":"user","content":content}]);
    body
}
fn responses_with(content: Value) -> Value {
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    body["input"][0]["content"] = content;
    body
}

/// The same one-image request on the three wires, with `url` as the image source.
fn three_wires(url: &str) -> [(&'static str, Value); 3] {
    [
        ("/v1/chat/completions", openai_with(json!([{"type":"text","text":"x"},{"type":"image_url","image_url":{"url":url}}]))),
        ("/v1/messages", anthropic_with(json!([{"type":"text","text":"x"},{"type":"image","source":{"type":"url","url":url}}]))),
        ("/v1/responses", responses_with(json!([{"type":"input_text","text":"x"},{"type":"input_image","image_url":url}]))),
    ]
}

fn error_message(reply: &Reply, path: &str) -> String {
    assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}: {}", reply.body);
    let v = reply.json();
    assert_eq!(v["error"]["type"], "invalid_request_error", "{path}: {v}");
    v["error"]["message"].as_str().unwrap().to_owned()
}

#[tokio::test(flavor = "multi_thread")]
async fn image_spans_reach_the_engine_on_every_wire() {
    let len = span_len();
    let mut cases: Vec<(&str, Value, usize)> = three_wires(&data_url()).into_iter().map(|(p, b)| (p, b, 1)).collect();
    cases.push(("/v1/messages", anthropic_with(json!([
        {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":b64()}},
        {"type":"text","text":"x"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":b64()}}])), 2));
    cases.push(("/v1/chat/completions", openai_with(json!([{"type":"image_url","image_url":data_url()}])), 1));
    for (path, body, n) in cases {
        let reply = call_with(Engine::default(), with_policy(Policy::default()), post(path), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        assert_eq!(reply.images.len(), 1, "{path}");
        let spans = &reply.images[0];
        assert_eq!(spans.len(), n, "{path}: {spans:?}");
        assert!(spans.iter().all(|&(start, l)| start > 0 && l == len), "{path}: {spans:?}");
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{path}: {spans:?}");
    }
}

/// A one-file HTTP server on the loopback: every request gets the PNG.
fn image_server() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let body = png();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = stream.write_all(&[head.as_bytes(), &body].concat());
        }
    });
    format!("http://{addr}/a.png")
}

/// `http(s)` images are fetched on the server's runtime before the request takes its slot for
/// tokenization (`intake_async`), on every wire; with `WW_IMAGE_URL_FETCH=0` the image is substituted
/// and the request proceeds with an `invalid_image_url` warning.
#[tokio::test(flavor = "multi_thread")]
async fn http_images_are_fetched_and_the_switch_refuses_them() {
    let url = image_server();
    for (path, body) in three_wires(&url) {
        let reply = call_with(Engine::default(), with_policy(Policy::default()), post(path), Some(body.clone())).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        assert_eq!(reply.images[0].len(), 1, "{path}");
        let off = Policy { url_fetch: false, ..Policy::default() };
        let reply = call_with(Engine::default(), with_policy(off), post(path), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        assert_eq!(reply.images, [Vec::<(usize, usize)>::new()], "{path}: nothing to encode");
        let w = &reply.json()["warnings"][0];
        assert_eq!(w["code"], "invalid_image_url", "{path}: {w}");
        assert!(w["message"].as_str().unwrap().contains("WW_IMAGE_URL_FETCH=0"), "{path}: {w}");
    }
}

/// A loopback HTTP server that answers every request with the PNG after `delay` (one thread per
/// connection, so concurrent fetches wait in parallel).
fn slow_image_server(delay: std::time::Duration) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                std::thread::sleep(delay);
                let body = png();
                let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(&[head.as_bytes(), &body].concat());
            });
        }
    });
    format!("http://{addr}/a.png")
}

/// F2 (security review 2026-12-16): the image intake holds no request slot. Ten count_tokens
/// requests (more than the 8 slots) wait on an image host that answers after 2 s; a text-only
/// request is still answered at once (it was 429 "too many pending requests"), and the image
/// requests all finish in about one fetch.
#[tokio::test(flavor = "multi_thread")]
async fn slow_images_hold_no_request_slot() {
    let url = slow_image_server(std::time::Duration::from_secs(2));
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, with_policy(Policy::default()), 4096);
    let body = |content: Value| Bytes::from(anthropic_with(content).to_string());
    let t0 = Instant::now();
    let image = json!([{"type":"text","text":"x"},{"type":"image","source":{"type":"url","url":url}}]);
    let mut slow = vec![];
    for _ in 0..10 {
        // Staggered: each one renders (a slot for a few ms) before the next arrives.
        slow.push(tokio::spawn(post_request(state.clone(), body(image.clone()), Wire::Anthropic, true)));
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    }
    let text = post_request(state.clone(), body(json!("hello")), Wire::Anthropic, true).await;
    assert_eq!(text.status(), StatusCode::OK);
    assert!(t0.elapsed() < std::time::Duration::from_millis(1500), "{:?}", t0.elapsed());
    for reply in slow {
        assert_eq!(reply.await.unwrap().status(), StatusCode::OK);
    }
    assert!(t0.elapsed() < std::time::Duration::from_secs(4), "{:?}", t0.elapsed());
}

/// One good and one bad image per wire, with the bad block's path as the client sent it.
fn good_and_bad(bad: &str) -> [(&'static str, Value, &'static str); 3] {
    [
        ("/v1/chat/completions", openai_with(json!([{"type":"image_url","image_url":data_url()},{"type":"image_url","image_url":bad}])),
         "messages[0].content[1]"),
        ("/v1/messages", anthropic_with(json!([{"type":"image","source":{"type":"url","url":data_url()}},{"type":"image","source":{"type":"url","url":bad}}])),
         "messages[0].content[1]"),
        ("/v1/responses", responses_with(json!([{"type":"input_image","image_url":data_url()},{"type":"input_image","image_url":bad}])),
         "input[0].content[1]"),
    ]
}

/// `WW_IMAGE_ON_ERROR=placeholder` (default): the bad image becomes text, the request succeeds with
/// one warning (header, body field), the good image still reaches the engine, and the request-error
/// log has one `substituted` line of class image.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_image_is_substituted_and_relayed_as_a_warning() {
    let bad = "ftp://substituted-line-test.invalid/a.png";
    for (path, body, param) in good_and_bad(bad) {
        let reply = call_with(Engine::default(), with_policy(Policy::default()), post(path), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        assert_eq!(reply.headers[IMAGE_WARNINGS_HEADER], "1", "{path}");
        assert_eq!(reply.images[0].len(), 1, "{path}: the good image is kept");
        let v = reply.json();
        assert_eq!(v["warnings"].as_array().unwrap().len(), 1, "{path}: {v}");
        let w = &v["warnings"][0];
        assert_eq!((w["code"].as_str(), w["param"].as_str()), (Some("invalid_image_url"), Some(param)), "{path}: {w}");
        assert!(w["message"].as_str().unwrap().starts_with("image 2: unsupported image URL"), "{path}: {w}");
    }
    let lines = request_errors::test_log::matching("substituted-line-test.invalid");
    assert!(lines.len() >= 3, "{lines:?}");
    assert!(lines.iter().all(|l| l.contains("phase=request class=image: invalid_image_url at ") && l.contains(" substituted: image 2: ")), "{lines:?}");
    // A stream carries the warning as an SSE comment before the first event.
    let mut body = good_and_bad(bad)[0].1.clone();
    body["stream"] = json!(true);
    let reply = call_with(Engine::default(), with_policy(Policy::default()), post("/v1/chat/completions"), Some(body)).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(reply.headers[IMAGE_WARNINGS_HEADER], "1");
    assert!(reply.body.starts_with(": white-whale warning invalid_image_url messages[0].content[1] image 2: "), "{}", reply.body);
    assert!(reply.events().iter().all(|(_, d)| d.get("warnings").is_none()));
}

/// The substituted text is the same on every resend (the prefix tier keys on the ids).
#[tokio::test(flavor = "multi_thread")]
async fn the_substituted_text_is_stable_across_requests() {
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, with_policy(Policy::default()), 4096);
    let body = good_and_bad("data:image/png;base64,AAAA")[0].1.clone();
    let run = |body: Value| {
        let state = state.clone();
        tokio::task::spawn_blocking(move || {
            let prepared = prepare(body, &state, false, Wire::OpenAi).unwrap();
            (prepared.ids, prepared.image_warnings)
        })
    };
    let (a, wa) = run(body.clone()).await.unwrap();
    let (b, wb) = run(body).await.unwrap();
    assert_eq!(a, b);
    assert_eq!(wa, wb);
    assert_eq!(wa[0].placeholder_text(), "[image could not be processed: invalid_image_format: unrecognised image format]");
}

/// `WW_IMAGE_ON_ERROR=reject`: 400 with the image's code and its block path as `param`; Anthropic
/// carries both in the message. One `rejected` line of class image is logged.
#[tokio::test(flavor = "multi_thread")]
async fn reject_mode_answers_400_with_the_code_and_the_path() {
    let reject = |p: Policy| with_policy(Policy { on_error: crate::vision::intake::OnError::Reject, ..p });
    let cases = [
        ("data:image/png;base64,AAAA", Policy::default(), "invalid_image_format", "unrecognised image format"),
        (&data_url() as &str, Policy { max_pixels: 100, ..Policy::default() }, "image_too_large", "WW_IMAGE_MAX_PIXELS"),
        ("file:///rejected-line-test.png", Policy::default(), "invalid_image_url", "WW_IMAGE_LOCAL_PATH is unset"),
    ];
    for (bad, policy, code, reason) in cases {
        for (path, body, param) in good_and_bad(bad) {
            let reply = call_with(Engine::default(), reject(policy.clone()), post(path), Some(body)).await;
            assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}: {}", reply.body);
            let v = reply.json();
            assert_eq!(v["error"]["type"], "invalid_request_error", "{path}: {v}");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains(reason), "{path}: {msg}");
            // The first image fails too under the pixel cap: the first failure is the answer.
            let want_param = if code == "image_too_large" { param.replace("[1]", "[0]") } else { param.into() };
            if path == "/v1/messages" {
                assert!(msg.ends_with(&format!("(code: {code}, at {want_param})")), "{msg}");
            } else {
                assert_eq!((v["error"]["code"].as_str(), v["error"]["param"].as_str()), (Some(code), Some(want_param.as_str())), "{path}: {v}");
                assert!(msg.starts_with("image "), "{msg}");
            }
        }
    }
    let lines = request_errors::test_log::matching("file:// image URLs are refused on this server");
    assert!(lines.iter().any(|l| l.contains("class=image: invalid_image_url at messages[0].content[1] rejected: image 2: ")), "{lines:?}");
}

/// The request-level refusals are 400 in both modes: the per-request limit and the placeholder
/// spelling in text, with their codes and params.
#[tokio::test(flavor = "multi_thread")]
async fn request_level_image_errors_are_400_in_both_modes() {
    let lit = crate::vision::plan::IMAGE_PLACEHOLDER;
    for on_error in [crate::vision::intake::OnError::Placeholder, crate::vision::intake::OnError::Reject] {
        let one = Policy { max_per_request: 1, on_error, ..Policy::default() };
        for (path, body, param) in good_and_bad(&data_url()) {
            let reply = call_with(Engine::default(), with_policy(one.clone()), post(path), Some(body)).await;
            let msg = error_message(&reply, path);
            assert!(msg.contains("2 images, over the limit of 1 per request (WW_IMAGE_MAX_PER_REQUEST)"), "{path}: {msg}");
            let root = param.split('[').next().unwrap();
            if path == "/v1/messages" {
                assert!(msg.ends_with(&format!("(code: too_many_images, at {root})")), "{msg}");
            } else {
                assert_eq!(reply.json()["error"]["code"], "too_many_images");
                assert_eq!(reply.json()["error"]["param"], root);
            }
        }
        for (path, body, param) in [
            ("/v1/chat/completions", openai_with(json!(format!("a {lit} b"))), "messages[0]"),
            ("/v1/messages", anthropic_with(json!([{"type":"text","text":lit}])), "messages[0]"),
            ("/v1/responses", responses_with(json!([{"type":"input_text","text":lit}])), "input[0]"),
        ] {
            let policy = Policy { on_error, ..Policy::default() };
            let reply = call_with(Engine::default(), with_policy(policy), post(path), Some(body)).await;
            let msg = error_message(&reply, path);
            assert!(msg.contains("contains the image placeholder"), "{path}: {msg}");
            if path != "/v1/messages" {
                assert_eq!(reply.json()["error"]["code"], "invalid_image_placeholder");
                assert_eq!(reply.json()["error"]["param"], param);
            }
        }
    }
    let body = responses_with(json!([{"type":"input_image","file_id":"file-abc"}]));
    let reject = Policy { on_error: crate::vision::intake::OnError::Reject, ..Policy::default() };
    let reply = call_with(Engine::default(), with_policy(reject), post("/v1/responses"), Some(body)).await;
    let msg = error_message(&reply, "file_id");
    assert!(msg.starts_with("image 1: ") && msg.contains("file_id is not supported"), "{msg}");
    assert_eq!(reply.json()["error"]["code"], "invalid_image_url");
}

/// `count_tokens` counts the expanded span (from the header), as the prompt will take it; a failed
/// image counts as its substituted text and is reported in `warnings`; with vision off the image is
/// its text placeholder.
#[tokio::test(flavor = "multi_thread")]
async fn count_tokens_counts_the_image_span() {
    let count = |body: Value, vision: Policy| async move {
        let reply = call_with(Engine::default(), with_policy(vision), post("/v1/messages/count_tokens"), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        assert!(reply.images.is_empty(), "counting admits nothing");
        reply.json()
    };
    let n = |v: &Value| v["input_tokens"].as_u64().unwrap() as usize;
    let text = anthropic_with(json!([{"type":"text","text":"x"}]));
    let image = anthropic_with(json!([{"type":"text","text":"x"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":b64()}}]));
    let base = n(&count(text.clone(), Policy::default()).await);
    // The conformance tokenizer splits on whitespace: the "\n\n" join adds no token.
    assert_eq!(n(&count(image.clone(), Policy::default()).await), base + span_len());
    let bad = anthropic_with(json!([{"type":"text","text":"x"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]));
    let v = count(bad, Policy::default()).await;
    // "[image could not be processed: invalid_image_format: unrecognised image format]": 9 words.
    assert_eq!(n(&v), base + 9);
    assert_eq!(v["warnings"][0]["code"], "invalid_image_format");
    let off = Policy { enabled: false, ..Policy::default() };
    assert_eq!(n(&count(text, off.clone()).await), base);
    assert!(n(&count(image, off).await) < base + span_len());
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_report_the_vision_block() {
    let reply = call(Engine::default(), "POST", "/v1/chat/completions", Some(openai_with(json!([{"type":"image_url","image_url":data_url()}]))), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let m = call(Engine::default(), "GET", "/metrics", None, true).await.json();
    let v = &m["vision"];
    assert_eq!(v["enabled"], true, "{v}");
    assert_eq!(v["insecure_tls"], false, "{v}");
    assert!(v["substituted"].is_u64(), "{v}");
    // Process-wide counters: other tests add to them concurrently.
    assert!(v["images"].as_u64().unwrap() >= 1 && v["image_tokens"].as_u64().unwrap() >= span_len() as u64, "{v}");
    for k in ["failures", "url_refused"] {
        assert!(v[k].is_u64(), "{k}: {v}");
    }
    assert!(v["decode_ms_total"].is_f64(), "{v}");
}

// security review 2026-12-16: reproduces finding F4 (through the router)
/// The F4 smuggle on the wire: an OpenAI message with `"type":"image_url"` and the bare placeholder
/// spelling in a text block. The renderer panics on the request's blocking worker, and the client gets
/// a 500 `tokenizer worker failed` instead of the 400 `invalid_image_placeholder`.
#[tokio::test(flavor = "multi_thread")]
async fn security_review_f4_smuggled_placeholder_is_a_400_not_a_worker_panic() {
    let lit = crate::vision::plan::IMAGE_PLACEHOLDER;
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["messages"] = json!([{"role":"user","type":"image_url","content":[
        {"type":"image_url","image_url":{"url":data_url()}},{"type":"text","text":lit}]}]);
    let reply = call_with(Engine::default(), with_policy(Policy::default()), post("/v1/chat/completions"), Some(body)).await;
    let msg = error_message(&reply, "/v1/chat/completions");
    assert!(msg.contains("contains the image placeholder"), "{msg}");
}
