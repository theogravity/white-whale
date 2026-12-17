# Pelican Riding a Bicycle — SVG

A single hand-written SVG: a white pelican with an oversized orange bill and throat pouch, wearing a coral scarf, rides
a teal bicycle along a sandy seaside path at golden hour. The model also saved a PNG render of it when asked.

How it was made:

- **Model:** [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000).
- **Engine:** [White Whale](../../README.md) [v1.3.0](../../CHANGELOG.md#v130) (image `white-whale:c39f589`), the native
  Rust + CUDA inference engine, on two RTX PRO 6000 Blackwell GPUs.
- **Reasoning effort:** `max`.
- **Harness:** Oh My Pi with the superpowers skills.
- **Prompt:** [PROMPT.md](PROMPT.md).

## The image

![A white pelican with an orange bill and coral scarf riding a teal bicycle along a sandy seaside path](pelican-bicycle.svg)

## Files

| File | Holds |
|---|---|
| [`pelican-bicycle.svg`](pelican-bicycle.svg) | The model's SVG: 960 × 660, self-contained (no scripts, no external references), with a `<title>` and `<desc>` |
| [`pelican-bicycle.png`](pelican-bicycle.png) | A 1920 × 1320 PNG the model rendered from it after a follow-up request ("save the image as a png in the dir") |

Open the SVG in any browser; it needs nothing else.

## Notes

- The first answer came about five and a half minutes after the prompt (2026-12-17 20:07:45 → 20:13:18 UTC, from the
  session log).
- The model checked its own work: it rendered the SVG in headless Chrome at 960 × 660 and 1920 × 1320 and checked that
  the XML parses, with no duplicate ids or unresolved references.
