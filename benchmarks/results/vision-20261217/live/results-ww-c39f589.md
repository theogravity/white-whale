| Check | Status | Time | Warnings | Expected found | Answer (start) |
|---|---|---|---|---|---|
| oai code.png bug+secret | 200 | 0.4 |  | True | **Bug:** The loop uses `items[i + 1]` instead of `items[i]`, causing an `IndexError` (out of bounds) on the last iteration.  **Secret word:** ORCHID-73 / reasoning:  |
| oai chart.png | 200 | 0.2 |  | True | Thursday, 42 / reasoning:  |
| oai alpha.png | 200 | 0.1 |  | True | The text in the image is **TRANSPARENT 42**. / reasoning:  |
| oai tiny_green.png | 200 | 0.1 |  | True | Green / reasoning:  |
| oai sun.jpg | 200 | 0.2 |  | True | A bright yellow circle sits in the center of the image. / reasoning:  |
| anthropic chart.png | 200 | 0.2 |  | True | Thursday, with 42 tickets closed. |
| responses tiny_green | 200 | 0.4 |  | True | Green |
| anthropic tool_result image | 200 | 0.6 |  | True | The secret word written in the screenshot is **ORCHID-73** (found in the comment line: `# secret word: ORCHID-73`).  A quick note on the code itself, in case it's relevant: the function has an off-by-one bug — `sum += it |
| oai http url chart.png | 200 | 0.1 |  | True | Thursday / reasoning:  |
| oai http url refused (closed port) | 200 | 0.2 | 1 | None | I can't view the image because it failed to load, so I can't tell what's in it. / reasoning:  |
| oai garbage bytes | 200 | 0.2 | 1 | None | The image could not be processed due to an invalid or unrecognized image format, so no visual content is available to describe. / reasoning:  |
| cached turn TTFT (first / second) | 200/200 | 0.01s / 0.00s |  | None | encodes 9->10->11, restored_spans 5->6->7 |

vision metrics before: {"enabled": true, "insecure_tls": false, "images": 5, "image_tokens": 1388, "failures": 0, "url_refused": 0, "substituted": 0, "decode_ms_total": 19.508, "pinned_mib": 925.576171875, "encodes": 2, "encode_ms_total": 169.713, "encode_rows": 800, "restored_spans": 3}

vision metrics after: {"enabled": true, "insecure_tls": false, "images": 18, "image_tokens": 6237, "failures": 2, "url_refused": 0, "substituted": 2, "decode_ms_total": 69.521, "pinned_mib": 925.576171875, "encodes": 11, "encode_ms_total": 537.717, "encode_rows": 3940, "restored_spans": 7}
