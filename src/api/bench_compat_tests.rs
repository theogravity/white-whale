//! vLLM-compatible extensions the community benchmark llm-inference-bench relies on (API.md
//! "Continuous usage", "ignore_eos", "Prometheus format"), through the full router and the
//! scheduler over the scripted engine.
use super::conformance_tests::{
    anthropic_body, call, normalize, openai_body, responses_body, state_with, tokenizer, Engine, Reply, Script, KEY,
};
use super::prometheus::tests::{parse_exposition, value};
use super::*;
use axum::body::to_bytes;
use tower::ServiceExt;

fn text_body(stream: bool, extra: Value) -> Value {
    let mut body = json!({"model":DEFAULT_MODEL_ID,"stream":stream,"max_tokens":64,
        "messages":[{"role":"user","content":"x x"}]});
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}
fn chunks(reply: &Reply) -> Vec<Value> {
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    reply.events().into_iter().map(|(_, data)| data).filter(|d| d.is_object()).collect()
}
async fn chat(script: Script, body: Value) -> Reply {
    call(Engine { script, ..Engine::default() }, "POST", "/v1/chat/completions", Some(body), true).await
}

/// vLLM's `continuous_usage_stats`: every chunk carries the cumulative usage (the first with 0
/// output tokens), the counts never fall, the finish chunk equals the final usage, and the final
/// usage-only chunk is unchanged.
#[tokio::test(flavor = "multi_thread")]
async fn continuous_usage_is_on_every_chunk_and_ends_at_the_final_usage() {
    for script in [Script::Text, Script::Tool] {
        let opts = json!({"stream_options":{"include_usage":true,"continuous_usage_stats":true}});
        let mut body = text_body(true, opts.clone());
        if script == Script::Tool {
            body = openai_body(DEFAULT_MODEL_ID, true);
            body.as_object_mut().unwrap().extend(opts.as_object().unwrap().clone());
        }
        let events = chunks(&chat(script, body).await);
        let (last, deltas) = events.split_last().unwrap();
        assert_eq!(last["choices"], json!([]), "the final chunk is usage-only");
        let final_usage = &last["usage"];
        assert!(final_usage["prompt_tokens_details"].is_object(), "the final usage keeps every field");
        let prompt = final_usage["prompt_tokens"].as_u64().unwrap();
        let mut previous = 0;
        for (i, chunk) in deltas.iter().enumerate() {
            let usage = &chunk["usage"];
            let completion = usage["completion_tokens"].as_u64().unwrap_or_else(|| panic!("chunk {i}: {chunk}"));
            assert_eq!(usage.as_object().unwrap().len(), 3, "prompt, completion, total: {usage}");
            assert_eq!(usage["prompt_tokens"].as_u64(), Some(prompt));
            assert_eq!(usage["total_tokens"].as_u64(), Some(prompt + completion));
            assert!(completion >= previous, "chunk {i}: {completion} < {previous}");
            previous = completion;
        }
        assert_eq!(deltas[0]["usage"]["completion_tokens"], 0, "the role chunk");
        let finish = deltas.last().unwrap();
        assert!(finish["choices"][0]["finish_reason"].is_string());
        assert_eq!(finish["usage"]["completion_tokens"], final_usage["completion_tokens"]);
        // Thinking tokens are completion tokens: the counts rise inside the reasoning.
        let thinking: Vec<u64> = deltas
            .iter()
            .filter(|c| c["choices"][0]["delta"]["reasoning_content"].is_string())
            .map(|c| c["usage"]["completion_tokens"].as_u64().unwrap())
            .collect();
        assert_eq!(thinking, [1, 2, 3], "one usage per reasoning token");
        if script == Script::Tool {
            let call = deltas.iter().find(|c| c["choices"][0]["delta"]["tool_calls"].is_array()).unwrap();
            assert!(call["usage"]["completion_tokens"].as_u64() > Some(0), "the tool-call chunk too");
        }
    }
}

/// Without `include_usage`, `continuous_usage_stats` adds nothing (vLLM: it needs both); without
/// it, the stream is byte-for-byte the plain one apart from ids.
#[tokio::test(flavor = "multi_thread")]
async fn continuous_usage_needs_include_usage_and_changes_nothing_else() {
    let plain = chunks(&chat(Script::Text, text_body(true, json!({}))).await);
    let alone = chunks(&chat(Script::Text, text_body(true, json!({"stream_options":{"continuous_usage_stats":true}}))).await);
    assert!(alone.iter().all(|c| c.get("usage").is_none()), "{alone:?}");
    let strip = |mut v: Vec<Value>| {
        v.iter_mut().for_each(normalize);
        v
    };
    assert_eq!(strip(plain), strip(alone));
    // With both on, removing every chunk's usage gives the include_usage stream.
    let usage_only = chunks(&chat(Script::Text, text_body(true, json!({"stream_options":{"include_usage":true}}))).await);
    let mut both = chunks(
        &chat(Script::Text, text_body(true, json!({"stream_options":{"include_usage":true,"continuous_usage_stats":true}})))
            .await,
    );
    let n = both.len();
    for c in &mut both[..n - 1] {
        c.as_object_mut().unwrap().remove("usage");
    }
    assert_eq!(strip(usage_only), strip(both));
}

/// The Anthropic and Responses wires ignore the field (OpenAI chat only).
#[tokio::test(flavor = "multi_thread")]
async fn other_wires_ignore_continuous_usage() {
    for (path, base) in [
        ("/v1/messages", anthropic_body(DEFAULT_MODEL_ID, true)),
        ("/v1/responses", responses_body(DEFAULT_MODEL_ID, true)),
    ] {
        let mut with = base.clone();
        with.as_object_mut().unwrap().insert(
            "stream_options".into(),
            json!({"include_usage":true,"continuous_usage_stats":true}),
        );
        let a = call(Engine::default(), "POST", path, Some(base), true).await;
        let b = call(Engine::default(), "POST", path, Some(with), true).await;
        let (mut a, mut b) = (chunks(&a), chunks(&b));
        a.iter_mut().for_each(normalize);
        b.iter_mut().for_each(normalize);
        assert_eq!(a, b, "{path}");
    }
}

/// `ignore_eos` (vLLM): the answer runs to `max_tokens` (`length`); the end-of-sequence token is
/// counted as output but never appears in the text. Without it, or on the Anthropic wire, the
/// answer ends at the end of sequence as before.
#[tokio::test(flavor = "multi_thread")]
async fn ignore_eos_runs_to_max_tokens() {
    let ignored = chat(Script::Text, text_body(false, json!({"max_tokens":12,"ignore_eos":true}))).await;
    let v = ignored.json();
    assert_eq!(ignored.status, StatusCode::OK, "{}", ignored.body);
    assert_eq!(v["usage"]["completion_tokens"], 12);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    let text = v["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(text.starts_with("Hello world.") && text.len() > "Hello world.".len(), "{text:?}");
    assert!(!text.contains("end▁of▁sentence") && !text.contains("[UNK]"), "{text:?}");
    let plain = chat(Script::Text, text_body(false, json!({"max_tokens":12,"ignore_eos":false}))).await.json();
    assert_eq!(plain["usage"]["completion_tokens"], 7, "six tokens and the end of sequence");
    assert_eq!(plain["choices"][0]["finish_reason"], "stop");
    assert_eq!(plain["choices"][0]["message"]["content"], "Hello world.");
    let mut anthropic = anthropic_body(DEFAULT_MODEL_ID, false);
    anthropic["ignore_eos"] = json!(true);
    anthropic.as_object_mut().unwrap().remove("tools");
    let reply = call(Engine { script: Script::Text, ..Engine::default() }, "POST", "/v1/messages", Some(anthropic), true).await;
    assert_eq!(reply.json()["stop_reason"], "end_turn", "Anthropic ignores the field");
    let bad = chat(Script::Text, text_body(false, json!({"ignore_eos":"true"}))).await;
    assert_eq!(bad.status, StatusCode::BAD_REQUEST);
    assert!(bad.body.contains("ignore_eos must be a boolean"), "{}", bad.body);
}

/// `ignore_eos` with continuous usage (the tool's request): the counts reach `max_tokens`.
#[tokio::test(flavor = "multi_thread")]
async fn ignore_eos_streams_continuous_usage_to_max_tokens() {
    let body = text_body(
        true,
        json!({"max_tokens":20,"ignore_eos":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}),
    );
    let events = chunks(&chat(Script::Text, body).await);
    let (last, deltas) = events.split_last().unwrap();
    assert_eq!(last["usage"]["completion_tokens"], 20);
    let finish = deltas.last().unwrap();
    assert_eq!((finish["choices"][0]["finish_reason"].as_str(), finish["usage"]["completion_tokens"].as_u64()), (Some("length"), Some(20)));
}

/// A tool-call turn with `ignore_eos`: the call is returned, generation continues past the end of
/// sequence to the limit, and the answer ends `length` (API.md "ignore_eos").
#[tokio::test(flavor = "multi_thread")]
async fn ignore_eos_after_a_tool_call_runs_to_the_limit() {
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["ignore_eos"] = json!(true);
    body["max_tokens"] = json!(12);
    let v = chat(Script::Tool, body).await.json();
    assert_eq!(v["usage"]["completion_tokens"], 12);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
    // 4 thinking + 2 text + the calls block + the end of sequence = 8; the 4 tokens after it are text.
    assert_eq!(v["choices"][0]["message"]["content"], "Hello world.xxxx");
}

/// One server: a request, then `/metrics` in each representation.
async fn metrics_after_one_request() -> (Value, Vec<(Option<&'static str>, Option<&'static str>, StatusCode, String, String)>) {
    let tok = tokenizer();
    let (state, jobs) = state_with(&tok, ApiConfig { key: Some(KEY.into()), ..ApiConfig::default() }, 4096);
    let script: Vec<u32> = ["Let", " me", " think.", "</think>", "Hello", " world."]
        .iter()
        .map(|p| tok.token_to_id(p).unwrap())
        .collect();
    let metrics = state.metrics.clone();
    let handle = tokio::runtime::Handle::current();
    let worker = std::thread::spawn(move || {
        let mut engine = super::tests::TestEngine { script, drafts: true, ..Default::default() };
        let limits = scheduler::Limits { resident: 2, live: 8, quantum: 32 };
        scheduler::schedule(&mut engine, &tok, jobs, limits, &metrics, &handle);
    });
    let request = |method: &str, uri: &str| {
        axum::http::Request::builder().method(method).uri(uri).header("authorization", format!("Bearer {KEY}"))
    };
    let req = request("POST", "/v1/chat/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(serde_json::to_vec(&text_body(false, json!({}))).unwrap()))
        .unwrap();
    let answer = router(state.clone()).oneshot(req).await.unwrap();
    let answer: Value = serde_json::from_slice(&to_bytes(answer.into_body(), 1 << 20).await.unwrap()).unwrap();
    // The scheduler folds the finished request before it answers; the counters are final.
    let mut out = vec![];
    for (accept, query) in [
        (None, None),
        (Some("*/*"), None),
        (Some("application/json"), None),
        (Some("text/plain"), None),
        (Some("application/openmetrics-text;version=1.0.0;q=0.5,text/plain;version=0.0.4;q=0.4,*/*;q=0.1"), None),
        (None, Some("format=prometheus")),
        (Some("text/plain"), Some("format=json")),
        (None, Some("format=xml")),
    ] {
        let uri = match query {
            Some(q) => format!("/metrics?{q}"),
            None => "/metrics".into(),
        };
        let mut req = request("GET", &uri);
        if let Some(a) = accept {
            req = req.header("accept", a);
        }
        let res = router(state.clone()).oneshot(req.body(axum::body::Body::empty()).unwrap()).await.unwrap();
        let status = res.status();
        let ctype = res.headers().get("content-type").map(|v| v.to_str().unwrap().to_owned()).unwrap_or_default();
        let body = String::from_utf8(to_bytes(res.into_body(), 1 << 22).await.unwrap().to_vec()).unwrap();
        out.push((accept, query, status, ctype, body));
    }
    drop(state);
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
    (answer, out)
}

/// JSON stays the answer for every existing consumer (no header, `*/*`, explicit JSON); the text
/// format answers a request that prefers it, with the same counters; an unknown `format` is a 400.
#[tokio::test(flavor = "multi_thread")]
#[allow(clippy::await_holding_lock)]
async fn metrics_negotiates_json_or_prometheus() {
    let _flags = crate::runtime_flags::test_lock(); // no test changes WW_METRICS_FORMAT meanwhile
    let (answer, replies) = metrics_after_one_request().await;
    let usage = &answer["usage"];
    let mut json_keys = None;
    for (accept, query, status, ctype, body) in &replies {
        let label = format!("{accept:?} {query:?}");
        match query.map(|q| q.trim_start_matches("format=")) {
            Some("xml") => {
                assert_eq!(*status, StatusCode::BAD_REQUEST, "{label}");
                continue;
            }
            _ => assert_eq!(*status, StatusCode::OK, "{label}: {body}"),
        }
        let prometheus = query == &Some("format=prometheus") || (query.is_none() && accept.is_some_and(|a| a.contains("text/plain")));
        if prometheus {
            assert_eq!(ctype, prometheus::CONTENT_TYPE, "{label}");
            let lines = parse_exposition(body);
            let v = |name: &str| value(&lines, name, &[]).unwrap_or_else(|| panic!("{label}: {name}"));
            assert_eq!(Some(v("vllm:generation_tokens_total") as u64), usage["completion_tokens"].as_u64());
            assert_eq!(Some(v("white_whale_generation_tokens_total") as u64), usage["completion_tokens"].as_u64());
            assert_eq!(v("vllm:request_success_total"), 1.0);
            assert_eq!(v("vllm:request_prefill_time_seconds_count"), 1.0);
            assert_eq!(v("vllm:num_requests_running") + v("vllm:num_requests_waiting"), 0.0, "idle");
            assert_eq!(
                Some(v("vllm:prompt_tokens_total") as u64),
                usage["prompt_tokens"].as_u64(),
                "computed + restored = the prompt"
            );
            assert!(v("vllm:spec_decode_num_drafts_total") > 0.0, "the scripted engine drafts");
        } else {
            assert!(ctype.starts_with("application/json"), "{label}: {ctype}");
            let m: Value = serde_json::from_str(body).unwrap();
            assert_eq!(m["generated_tokens"], usage["completion_tokens"]);
            assert_eq!((m["prefill_count"].as_u64(), m["ttft_count"].as_u64()), (Some(1), Some(1)));
            assert!(m["prefill_ms_sum"].as_f64().is_some_and(|p| p >= 0.0 && p <= m["ttft_ms_sum"].as_f64().unwrap()));
            let keys: Vec<String> = m.as_object().unwrap().keys().cloned().collect();
            match &json_keys {
                None => json_keys = Some(keys),
                Some(k) => assert_eq!(k, &keys, "{label}: one JSON shape"),
            }
        }
    }
}
