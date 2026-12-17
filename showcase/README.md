# Showcase

Real applications written end to end by a model served by White Whale. Read this to see what the engine produces in
daily agentic coding work, beyond the speed numbers in [BENCHMARKS.md](../BENCHMARKS.md).

## What this is for

- **Output quality, not speed.** The benchmarks measure tok/s and latency. The showcase shows what that speed builds:
  complete, runnable projects from a single prompt.
- **An agentic run.** Each sample comes from a coding harness driving the model on White Whale; the code is the
  model's.
- **Reproducible inputs.** Every sample records the exact model, engine version, reasoning effort, harness and the
  verbatim prompt, so a run can be repeated or compared against another engine or model.

The model in every sample is
[`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000),
on two RTX PRO 6000 Blackwell GPUs.

## Samples

| Sample | What it shows | Engine | Effort | Harness |
|---|---|---|---|---|
| [boeing](boeing/README.md) | A procedural Boeing 747-8 Intercontinental built by one headless Blender Python script (airframe, GEnx-style engines, landing gear and a code-painted livery), exported to GLB and shown on a three.js sunset apron with camera presets and spinning fans | [v1.3.0](../CHANGELOG.md#v130) | `max` | Oh My Pi + superpowers skills |
| [car](car/README.md) | An interactive Three.js / WebGL showroom of a procedural seven-seat European MPV / crossover: lofted body, wheels, lights and a full cabin built in code, with working doors, tailgate, steering, lights, turntable, exploded view and walk mode | [v1.3.0](../CHANGELOG.md#v130) | `max` | Oh My Pi + superpowers skills |
| [pelican](pelican/README.md) | A single self-contained SVG of a pelican riding a bicycle along a seaside path, plus the PNG the model rendered from it | [v1.3.0](../CHANGELOG.md#v130) | `max` | Oh My Pi + superpowers skills |

## Layout of a sample

Each sample is a self-contained directory:

| File | Holds |
|---|---|
| `README.md` | What the app is, how it was made (model, engine version, effort, harness), how to run it, a screenshot gallery |
| `PROMPT.md` | The prompt the model was given, verbatim |
| `screenshots/` | The images the README gallery shows |
| Source files | The model's code, as it wrote it. Dependencies (`node_modules/`) and build output (such as a generated `scene.glb`) stay out of git |

## Not part of the engine build

`showcase/` is outside everything that builds or checks the engine:

- the container images and the Cargo workspace never include it;
- a change only under `showcase/` does not trigger CI;
- the repository's docs, name and secret checks skip it;
- edits here do not mark the checkout dirty for image builds or `tools/ww_build.sh`.

Run a sample with its own toolchain, as its README describes.
