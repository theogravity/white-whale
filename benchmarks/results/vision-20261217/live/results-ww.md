| Check | Status | Time | Warnings | Expected found | Answer (start) |
|---|---|---|---|---|---|
| oai code.png bug+secret | 200 | 0.5 |  | True | **Bug:** The loop uses `items[i + 1]` instead of `items[i]`, causing an `IndexError` (out of bounds) on the last iteration.  **Secret word:** ORCHID-73 / reasoning:  |
| oai chart.png | 200 | 0.3 |  | True | Thursday, 42 / reasoning:  |
| oai alpha.png | 200 | 0.2 |  | True | The text in the image is **TRANSPARENT 42**. / reasoning:  |
| oai tiny_green.png | 200 | 0.2 |  | True | Green / reasoning:  |
| oai sun.jpg | 200 | 0.4 |  | True | A bright yellow circle sits in the center of the image. / reasoning:  |
| anthropic chart.png | 200 | 0.9 |  | True | Thursday had the most tickets closed, with 42. |
| responses tiny_green | 200 | 0.4 |  | True | Green |
| anthropic tool_result image | 200 | 0.9 |  | True | The secret word written in the screenshot is **ORCHID-73**.  It appears in the comment line near the bottom of the code:  ```python # secret word: ORCHID-73 ```  The rest of the screenshot shows a (buggy) Python function |
| oai http url chart.png | 200 | 0.1 |  | True | Thursday / reasoning:  |
| oai http url refused (closed port) | 200 | 0.2 | 1 | None | I can't view the image because it failed to load, so I can't tell what's in it. / reasoning:  |
| oai garbage bytes | 200 | 0.2 | 1 | None | The image could not be processed due to an invalid or unrecognized image format, so no visual content is available to describe. / reasoning:  |
| cached turn TTFT (first / second) | 200/200 | 0.00s / 0.00s |  | None | encodes 14->16->17, restored_spans 0->0->1 |

vision metrics before: {"enabled": true, "insecure_tls": false, "images": 5, "image_tokens": 1388, "failures": 0, "url_refused": 0, "substituted": 0, "decode_ms_total": 27.123, "pinned_mib": 925.576171875, "encodes": 5, "encode_ms_total": 238.395, "encode_rows": 1307, "restored_spans": 0}

vision metrics after: {"enabled": true, "insecure_tls": false, "images": 18, "image_tokens": 6237, "failures": 2, "url_refused": 0, "substituted": 2, "decode_ms_total": 82.876, "pinned_mib": 925.576171875, "encodes": 17, "encode_ms_total": 710.132, "encode_rows": 5439, "restored_spans": 1}
