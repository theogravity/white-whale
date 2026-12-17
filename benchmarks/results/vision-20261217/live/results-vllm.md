| Check | Status | Time | Warnings | Expected found | Answer (start) |
|---|---|---|---|---|---|
| oai code.png bug+secret | 200 | 0.8 |  | True | **Bug:** Off-by-one error in indexing. `items[i + 1]` causes an `IndexError` on the last iteration; it should be `items[i]`.  **Secret word:** ORCHID-73 / reasoning:  |
| oai chart.png | 200 | 0.4 |  | True | Thursday, 42 / reasoning:  |
| oai alpha.png | 200 | 0.4 |  | True | The text in the image is **TRANSPARENT 42**. / reasoning:  |
| oai tiny_green.png | 200 | 0.3 |  | True | Green / reasoning:  |
| oai sun.jpg | 200 | 0.5 |  | True | A bright yellow circle sits in the center of the image. / reasoning:  |
| responses tiny_green | 200 | 0.4 |  | True | Green |
| oai http url chart.png | 200 | 0.3 |  | True | Thursday / reasoning:  |
| oai http url refused (closed port) | 500 | 5.0 |  | None | {"error":{"message":"Cannot connect to host 127.0.0.1:8766 ssl:default [Connect call failed ('127.0.0.1', 8766)]","type":"InternalServerError","param":null,"code":500}} |
| oai garbage bytes | 400 | 0.0 |  | None | {"error":{"message":"Failed to load image: cannot identify image file <_io.BytesIO object>","type":"BadRequestError","param":null,"code":400}} |
| cached turn TTFT (first / second) | 200/200 | 0.32s / 0.22s |  | None | encodes None->None->None, restored_spans None->None->None |

vision metrics before: {}

vision metrics after: {}
