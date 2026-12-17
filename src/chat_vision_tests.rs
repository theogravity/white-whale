//! Image blocks in the rendered prompt (docs/notes/vision-design-2026-12-16.md §2, §3 "Roles", §7):
//! the reference goldens on the three wires, the literal-placeholder refusal, and `WW_VISION=0`.
use super::*;
use crate::think_style::Style;
use crate::vision::plan::IMAGE_PLACEHOLDER as MARK;

fn goldens() -> Vec<Value> {
    let fixture: Value =
        serde_json::from_str(include_str!("../tests/fixtures/encoding/pack-1214-grounding.json")).unwrap();
    fixture["cases"].as_array().unwrap().clone()
}
fn golden(name: &str) -> Value {
    goldens().into_iter().find(|c| c["name"] == name).unwrap()
}
fn segments(case: &Value) -> Vec<(String, bool)> {
    serde_json::from_value(case["segments"].clone()).unwrap()
}
fn render_vision(req: &Value, vision: bool) -> Result<Prompt> {
    render_seeded(req, ThinkingDefault::On, Style::None, vision).map(|r| r.0)
}
fn urls(p: &Prompt) -> Vec<String> {
    p.images()
        .iter()
        .map(|b| match b["type"].as_str() {
            Some("image") => b["source"]["url"].as_str().unwrap().to_owned(),
            Some("input_image") => b["image_url"].as_str().unwrap().to_owned(),
            _ => b["image_url"].get("url").unwrap_or(&b["image_url"]).as_str().unwrap().to_owned(),
        })
        .collect()
}
fn url_of(block: &Value) -> &str {
    block["image_url"].get("url").unwrap_or(&block["image_url"]).as_str().unwrap()
}
/// OpenAI content blocks as Anthropic ones (`image_url` -> `image` with a URL source).
fn anthropic_blocks(content: &Value) -> Value {
    json!(content
        .as_array()
        .unwrap()
        .iter()
        .map(|b| if b["type"] == "image_url" { json!({"type":"image","source":{"type":"url","url":url_of(b)}}) } else { b.clone() })
        .collect::<Vec<_>>())
}
/// OpenAI content blocks as Responses parts (`input_text`, `input_image`).
fn responses_parts(content: &Value) -> Value {
    json!(content
        .as_array()
        .unwrap()
        .iter()
        .map(|b| match b["type"].as_str() {
            Some("image_url") => json!({"type":"input_image","image_url":url_of(b),"detail":"auto"}),
            _ => json!({"type":"input_text","text":b["text"]}),
        })
        .collect::<Vec<_>>())
}

/// The pack's two-image prompt (its `test_input_5.json`) on the OpenAI, Anthropic and Responses
/// wires: the reference's segments, the two images in order.
#[test]
fn two_interleaved_images_render_as_the_reference_on_every_wire() {
    let case = golden("image_two_interleaved_reference_case");
    let openai = case["request"].clone();
    let system = openai["messages"][0]["content"].clone();
    let user = &openai["messages"][1]["content"];
    let anthropic = json!({"system":system,"reasoning_effort":"max",
        "messages":[{"role":"user","content":anthropic_blocks(user)}]});
    let responses = responses_request(&json!({"model":"m","instructions":system,"reasoning":{"effort":"max"},
        "input":[{"type":"message","role":"user","content":responses_parts(user)}]}))
    .unwrap();
    for (wire, req) in [("openai", openai), ("anthropic", anthropic), ("responses", responses)] {
        let p = render_vision(&req, true).unwrap();
        assert_eq!(p.0, segments(&case), "{wire}");
        assert_eq!(urls(&p), ["examples/images/carrots.jpeg", "examples/images/corn.jpeg"], "{wire}");
    }
}

/// Images inside tool results follow the results into call order on every wire.
#[test]
fn tool_result_images_follow_call_order_on_every_wire() {
    let case = golden("image_in_tool_results_sorted_by_call");
    let openai = case["request"].clone();
    let m = openai["messages"].as_array().unwrap();
    let (s2, s1) = (&m[3]["content"], &m[4]["content"]);
    let assistant = &m[2];
    let calls: Vec<Value> = assistant["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            json!({"type":"tool_use","id":c["id"],"name":c["function"]["name"],
                "input":serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap()).unwrap()})
        })
        .collect();
    let mut blocks = vec![json!({"type":"thinking","thinking":assistant["reasoning_content"]})];
    blocks.extend(calls);
    let tools = json!(openai["tools"].as_array().unwrap().iter().map(|t| {
        let f = &t["function"];
        json!({"name":f["name"],"description":f["description"],"input_schema":f["parameters"]})
    }).collect::<Vec<_>>());
    let anthropic = json!({"system":"","tools":tools,"messages":[m[1].clone(),
        {"role":"assistant","content":blocks},
        {"role":"user","content":[
            {"type":"tool_result","tool_use_id":"s2","content":anthropic_blocks(s2)},
            {"type":"tool_result","tool_use_id":"s1","content":anthropic_blocks(s1)}]}]});
    let rtools = json!(openai["tools"].as_array().unwrap().iter().map(|t| {
        let f = &t["function"];
        json!({"type":"function","name":f["name"],"description":f["description"],"parameters":f["parameters"]})
    }).collect::<Vec<_>>());
    let mut input = vec![json!({"type":"message","role":"user","content":m[1]["content"]}),
        json!({"type":"reasoning","content":[{"type":"reasoning_text","text":assistant["reasoning_content"]}]}),
        json!({"type":"message","role":"assistant","content":""})];
    for c in assistant["tool_calls"].as_array().unwrap() {
        input.push(json!({"type":"function_call","call_id":c["id"],"name":c["function"]["name"],"arguments":c["function"]["arguments"]}));
    }
    input.push(json!({"type":"function_call_output","call_id":"s2","output":responses_parts(s2)}));
    input.push(json!({"type":"function_call_output","call_id":"s1","output":responses_parts(s1)}));
    let responses = responses_request(&json!({"model":"m","tools":rtools,"input":input})).unwrap();
    for (wire, req) in [("openai", openai), ("anthropic", anthropic), ("responses", responses)] {
        let p = render_vision(&req, true).unwrap();
        assert_eq!(p.0, segments(&case), "{wire}");
        assert_eq!(urls(&p), ["examples/images/carrots.jpeg", "examples/images/corn.jpeg"], "{wire}");
    }
}

/// The placeholder spelling in any text the client wrote is refused while vision is on (the
/// reference's rule); with `WW_VISION=0` it is ordinary text, as before. Text the model wrote
/// (assistant content, reasoning, tool-call arguments) keeps it as ordinary text (security review
/// 2026-12-16, L6: a sampled id 129264 must not make the resent history a 400 every turn).
#[test]
fn literal_placeholder_text_is_refused_with_vision_on() {
    let lit = format!("see {MARK} here");
    let call = |args: Value| json!([{"id":"c","type":"function","function":{"name":"f","arguments":args.to_string()}}]);
    for (label, req) in [
        ("user", json!({"messages":[{"role":"user","content":lit}]})),
        ("user block", json!({"messages":[{"role":"user","content":[{"type":"text","text":lit}]}]})),
        ("system", json!({"system":lit,"messages":[{"role":"user","content":"q"}]})),
        ("system message", json!({"messages":[{"role":"system","content":lit},{"role":"user","content":"q"}]})),
        ("tool result", json!({"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":lit}]}]}]})),
    ] {
        let e = format!("{:#}", render_vision(&req, true).err().unwrap_or_else(|| panic!("{label}: accepted")));
        assert!(e.contains("contains the image placeholder") && e.contains("image content blocks"), "{label}: {e}");
        let off = render_vision(&req, false).unwrap();
        assert!(off.images().is_empty(), "{label}");
        assert!(off.0.iter().all(|(s, control)| !control || s != MARK), "{label}: no placeholder control token");
    }
    for (label, req) in [
        ("assistant", json!({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":lit},{"role":"user","content":"q"}]})),
        ("reasoning", json!({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":lit},{"role":"user","content":"q"}]})),
        ("tool arguments", json!({"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":call(json!({"x":lit}))},{"role":"tool","tool_call_id":"c","content":"r"}]})),
    ] {
        let on = render_vision(&req, true).unwrap_or_else(|e| panic!("{label}: {e:#}"));
        assert!(on.images().is_empty(), "{label}");
        assert!(on.0.iter().all(|(s, control)| !control || s != MARK), "{label}: no placeholder control token");
        // The template drops an earlier turn's reasoning; the other two keep the spelling as text.
        let kept = on.0.iter().any(|(s, control)| !control && s.contains(MARK));
        assert!(kept || label == "reasoning", "{label}: kept as text");
        let mut forged = req.clone();
        forged["messages"][1]["reasoning_content"] = json!("\u{FDD0}0\u{FDD1}");
        assert!(render_vision(&forged, true).is_err(), "{label}: a marker code point in assistant text");
    }
    // An image block's own fields are not text: a data URL is never scanned.
    let req = json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":format!("data:x;base64,{MARK}")}}]}]});
    assert_eq!(render_vision(&req, true).unwrap().images().len(), 1);
}

/// `WW_VISION=0`: every golden renders exactly as the text-only server did (image cases with the
/// text placeholder, no image collected), and text-only goldens render the same with vision on or off.
#[test]
fn vision_off_keeps_the_text_only_rendering() {
    for case in goldens() {
        let on = render_vision(&case["request"], true).unwrap();
        let off = render_vision(&case["request"], false).unwrap();
        assert!(off.images().is_empty());
        let text = |p: &Prompt| p.0.iter().map(|(s, _)| s.as_str()).collect::<String>();
        if case.get("images").is_none() {
            assert_eq!(on.0, off.0, "{}", case["name"]);
        } else {
            assert_eq!(text(&off).matches(IMAGE_PLACEHOLDER).count(), on.images().len(), "{}", case["name"]);
            assert!(!text(&off).contains(MARK), "{}", case["name"]);
        }
    }
}

/// Each image is one control segment, so the encoded prompt holds exactly one placeholder id per
/// image (the expansion in `prepare` relies on it).
#[test]
fn one_control_segment_per_image() {
    let case = golden("image_only_and_text_then_image");
    let p = render_vision(&case["request"], true).unwrap();
    let controls = p.0.iter().filter(|(s, c)| *c && s == MARK).count();
    assert_eq!((controls, p.images().len()), (2, 2));
    assert!(p.0.iter().all(|(s, c)| *c || !s.contains(MARK)));
}

/// An `input_image` in a Responses assistant message is an image in place among the turn's text, as
/// on the other wires (the `image_in_assistant_history` golden); vision off keeps the text placeholder.
#[test]
fn responses_assistant_images_render_as_the_reference() {
    let case = golden("image_in_assistant_history");
    let m = case["request"]["messages"].as_array().unwrap();
    let parts = |content: &Value, text_type: &str| -> Value {
        json!(content.as_array().unwrap().iter().map(|b| match b["type"].as_str() {
            Some("image_url") => json!({"type":"input_image","image_url":url_of(b)}),
            Some("image") => json!({"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo="}),
            _ => json!({"type":text_type,"text":b["text"]}),
        }).collect::<Vec<_>>())
    };
    let req = json!({"model":"m","thinking":{"type":"disabled"},"input":[
        {"type":"message","role":"user","content":m[0]["content"]},
        {"type":"message","role":"assistant","content":parts(&m[1]["content"], "output_text")},
        {"type":"message","role":"user","content":parts(&m[2]["content"], "input_text")}]});
    let chat = responses_request_with(&req, true).unwrap();
    let p = render_vision(&chat, true).unwrap();
    assert_eq!(p.0, segments(&case));
    assert_eq!(p.images().len(), 2);
    let off = render_vision(&responses_request_with(&req, false).unwrap(), false).unwrap();
    let text: String = off.0.iter().map(|(s, _)| s.as_str()).collect();
    assert!(text.contains(&format!("Here is <｜ref｜>one<｜/ref｜>:\n\n{IMAGE_PLACEHOLDER}\n\nDone.")), "{text}");
}

/// Every image block reports its path in the request as the client sent it; Responses blocks
/// report the original `input[i]` path, not the converted message's.
#[test]
fn image_paths_name_the_block_as_sent() {
    let img = json!({"type":"image","source":{"type":"url","url":"data:x;base64,AA"}});
    let req = json!({"system":[{"type":"text","text":"s"}, img],"messages":[
        {"role":"user","content":[{"type":"text","text":"a"}, img]},
        {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"r"}, img]}]},
        {"role":"tool","tool_call_id":"t","content":[img]}]});
    let p = render_vision(&req, true).unwrap();
    assert_eq!(p.image_paths(), ["system[1]", "messages[0].content[1]", "messages[2].content[0].content[1]", "messages[3].content[0]"]);
    let url = "data:image/png;base64,AA";
    let responses = responses_request(&json!({"model":"m","input":[
        {"type":"message","role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":url}]},
        {"type":"function_call","call_id":"c","name":"f","arguments":"{}"},
        {"type":"function_call_output","call_id":"c","output":[{"type":"input_image","image_url":url}]},
        {"type":"message","role":"assistant","content":[{"type":"input_image","image_url":url}]},
        {"type":"message","role":"user","content":"next"}]}))
    .unwrap();
    let p = render_vision(&responses, true).unwrap();
    assert_eq!(p.image_paths(), ["input[0].content[1]", "input[2].output[0]", "input[3].content[0]"]);
}

/// A failed image's text takes the block's place exactly as a text block would: the same segments
/// as the request with that text instead of the image.
#[test]
fn a_substituted_image_renders_as_a_text_block() {
    let text = "[image could not be processed: invalid_image_url: fetch answered HTTP 404]";
    let with = |middle: Value| {
        json!({"messages":[{"role":"user","content":[{"type":"text","text":"a"}, middle, {"type":"text","text":"b"},
            {"type":"image_url","image_url":"data:x;base64,AA"}]}]})
    };
    let mut p = render_vision(&with(json!({"type":"image_url","image_url":"data:y;base64,AA"})), true).unwrap();
    p.substitute_image(0, text);
    let want = render_vision(&with(json!({"type":"text","text":text})), true).unwrap();
    assert_eq!(p.0, want.0);
    assert_eq!((p.images(), p.image_paths()), (want.images(), want.image_paths()));
    assert_eq!(p.image_paths(), ["messages[0].content[3]"]);
}

// security review 2026-12-16: reproduces finding F4
/// `reject_placeholder_text` skips every object whose `type` is an image type (`is_image`), the
/// message objects included. A message with an extra `"type":"image"` field therefore carries the
/// placeholder spelling past the check into `Prompt::content`, whose marker parser then panics
/// (`expect("an image marker is closed")`, a non-numeric index, an index past the images) or reads a
/// spliced marker as a second copy of image 0. Each must be the 400 `invalid_image_placeholder`.
#[test]
fn security_review_f4_a_typed_message_cannot_smuggle_the_placeholder() {
    let image = json!({"type":"image_url","image_url":"data:image/png;base64,AA"});
    for text in [MARK.to_owned(), format!("{MARK}x{MARK}"), format!("{MARK}7{MARK}"), format!("{MARK}0{MARK}")] {
        for ty in ["image", "image_url", "input_image"] {
            let req = json!({"messages":[{"role":"user","type":ty,"content":[image.clone(),{"type":"text","text":text}]}]});
            let outcome = std::panic::catch_unwind(|| render_vision(&req, true).map(|p| p.images().len()));
            match outcome {
                Err(_) => panic!("type {ty}, text {text:?}: the renderer panicked"),
                Ok(Ok(n)) => panic!("type {ty}, text {text:?}: accepted with {n} images"),
                Ok(Err(e)) => assert!(format!("{e:#}").contains("contains the image placeholder"), "{ty} {text:?}: {e:#}"),
            }
        }
    }
}

/// F4 (security review 2026-12-16): the marker code points are refused in request text like the
/// placeholder spelling; a Responses item typed `input_image` does not skip the refusal either; a
/// malformed marker reaching the parser is a 400 `invalid_image_placeholder`, never a panic.
#[test]
fn security_review_f4_marker_code_points_are_refused_and_malformed_markers_never_panic() {
    use crate::vision::error::{ImageError, ImageErrorCode};
    let image = json!({"type":"image_url","image_url":"data:image/png;base64,AA"});
    for text in ["\u{FDD0}0\u{FDD1}", "a\u{FDD0}", "\u{FDD1}"] {
        let req = json!({"messages":[{"role":"user","content":[image.clone(),{"type":"text","text":text}]}]});
        let e = format!("{:#}", render_vision(&req, true).err().unwrap_or_else(|| panic!("{text:?}: accepted")));
        assert!(e.contains("reserved image marker"), "{text:?}: {e}");
    }
    let smuggled = json!({"input":[{"role":"user","type":"input_image","content":[{"type":"input_text","text":MARK}]}]});
    assert!(reject_placeholder_in_responses(&smuggled).is_err());
    let images = vec![(image.clone(), "messages[0].content[0]".to_owned())];
    for text in ["\u{FDD0}", "\u{FDD0}x\u{FDD1}", "\u{FDD0}7\u{FDD1}", "\u{FDD0}99999999999999999999999\u{FDD1}"] {
        let mut p = Prompt::default();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| p.content(text, &images, false)));
        let e = r.unwrap_or_else(|_| panic!("{text:?}: panicked")).expect_err("malformed marker accepted");
        assert_eq!(e.downcast_ref::<ImageError>().map(|e| e.code), Some(ImageErrorCode::InvalidImagePlaceholder), "{text:?}");
    }
    // The placeholder spelling is no marker: with images in the request it stays ordinary text.
    let mut p = Prompt::default();
    p.content(&format!("{MARK}0{MARK}"), &images, false).unwrap();
    assert!(p.images().is_empty() && p.0.iter().all(|(_, control)| !control));
}
