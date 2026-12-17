# Aurelia 7 Grand Tourer — Interactive 3D Showroom

A procedural, fully interactive Three.js / WebGL showroom for a modern seven-seat European MPV / crossover in metallic
graphite silver. Every mesh, texture, light and animation is generated in code: there is no downloaded car model and
no pre-rendered media.

How it was made:

- **Model:** [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000).
- **Engine:** [White Whale](../../README.md) [v1.3.0](../../CHANGELOG.md#v130) (image `white-whale:c39f589`), the native
  Rust + CUDA inference engine, on two RTX PRO 6000 Blackwell GPUs.
- **Reasoning effort:** `max`.
- **Harness:** Oh My Pi with the superpowers skills.
- **Prompt:** [PROMPT.md](PROMPT.md), by u/pzarevich, from their
  [r/DeepSeek post](https://www.reddit.com/r/DeepSeek/s/eLyWcPk2m6).

## Gallery

| | |
|---|---|
| ![Front three-quarter hero view](screenshots/01-hero-showroom.jpg)<br>Front three-quarter hero view | ![Profile with the left doors open](screenshots/02-profile-doors-open.jpg)<br>Profile, left doors open |
| ![Front view, headlights on, wheels steered](screenshots/03-front-headlights-steered.jpg)<br>Front, headlights on, wheels steered | ![Rear three-quarter, tailgate up, taillights on](screenshots/04-rear-hatch-taillights.jpg)<br>Rear three-quarter, tailgate up |
| ![First-row cabin and dashboard](screenshots/05-cabin-dashboard.jpg)<br>Cabin and dashboard | ![Exploded view of the assemblies](screenshots/06-exploded-showroom.jpg)<br>Exploded view |

## Run locally

The commands below run from this directory (`showcase/car`).

Requirements: Node.js 20 or newer and a desktop browser with WebGL 2.

```bash
npm install
npm run dev
```

Open the URL Vite prints (normally <http://localhost:5173>).

Production build and preview:

```bash
npm run build
npm run preview
```

Browser smoke test (`playwright-core` with a system Chrome or Chromium; it starts its own Vite server on port 4173):

```bash
npm run smoke
```

Set `CHROME_PATH` for a Chrome or Chromium in a non-standard location, or `SHOWROOM_URL` to test a server that is
already running.

## What is in the showroom

**Interactions**
- All four side doors open and close independently (`FL`, `FR`, `RL`, `RR`) on hinges, revealing the seven-seat cabin
  and the inner door panels.
- A power tailgate lifts on gas struts to show the load bay and the third-row seats.
- Front-wheel steering from −30° to +30° with ± buttons, a slider and a reset.
- Headlights: LED projector and DRL emitters, additive halo, floor spill pools and spotlights.
- Taillights: ruby LED wrap matrix, high-mounted brake light, red halo and rear light spill.
- Turntable, exploded view (roof, hood, fascias, tailgate, wheels and doors) and an eye-level walk mode with collision
  against the body.
- Reset all closes every moving part, clears lights, steering, exploded view, turntable and walk mode, and returns to
  the hero camera.

**The vehicle**
- Parametric lofted body surfaces (side strips, hood, greenhouse, fascias, hatch) around real wheel-arch cuts.
- Chrome beltline trim, gloss-black window frames and pillar trim, roof rails, a panoramic sunroof with an internal
  shade, sculpted hood creases and shut lines, chrome lower-door blades, matte cladding.
- Five twin-spoke machined wheels with gloss-black aero inserts, thick-sidewall tires with tread blocks, brake discs,
  calipers and wheel-well liners.
- Headlights with clear lenses, housings, chrome bezels, DRL signature, twin projectors and amber markers; taillight
  clusters wrapping the D-pillar; reflectors, dual exhaust finishers, grille blades, diamond mesh, sensors, plate and
  wordmark.
- Seven-seat dark leather cabin with tan accents: three seat rows, a dashboard with digital instruments and a widescreen
  infotainment display, steering wheel, gear selector, centre console, door cards with ambient ribbons, headliner with
  overhead console and reading lights.
- Body-coloured door handles, two-tone mirrors with repeaters, wipers, roof spoiler and shark-fin antenna.

**Studio and rendering**
- Seamless neutral cyclorama dome, polished floor with soft contact shadows, raised circular turntable with a machined
  inlay ring.
- A hand-built HDR softbox environment through `PMREMGenerator` for paint, glass, chrome and alloy reflections; a
  low-intensity directional key and fill for floor shadows; warm interior spots kept inside the cabin.
- Half-float multisampled `EffectComposer` → `RenderPass` → `UnrealBloomPass` (threshold above the paint reflection
  peaks, so only the LEDs bloom) → `OutputPass`, with ACES Filmic tone mapping.
- Metallic graphite-silver clearcoat paint with a procedural flake normal map.

## Controls

| Input | Action |
| --- | --- |
| Drag | Orbit around the car |
| Scroll / pinch | Zoom in and out |
| Right-drag | Pan |
| View dock | `Front ¾`, `Profile`, `Rear ¾`, `Front`, `Rear`, `Cabin` presets and zoom buttons |
| Control panel | Doors, tailgate, steering, headlights, taillights, turntable, exploded view, walk mode, reset |
| Walk mode | Drag to look; `W A S D` or the arrow keys to walk, `Shift` to sprint, `Esc` to exit |

The panel collapses with the top-right toggle and adapts to narrow screens.

## Project map

```
index.html          page shell, loader, HUD, glass-panel controls
src/main.js         renderer, composer, camera presets, orbit and walk modes, state, animation loop, telemetry API
src/studio.js       HDR softbox environment, cyclorama, floor, turntable, lights, contact shadows
src/materials.js    PBR material library (paint, glass, chrome, rubber, leather, LEDs…)
src/textures.js     procedural canvas textures (flakes, tread, plate, displays, glow sprites…)
src/dims.js         vehicle proportions and parametric profile and surface functions
src/utils.js        geometry builders, tubes, rounded boxes, superellipses, spline helpers
src/body.js         body assembly, doors, hood, greenhouse, fascias, lights, hatch, trim
src/wheels.js       wheel, rim, tire, tread and brake assemblies
src/interior.js     seven-seat cabin, dashboard, console, door cards, roof liner
src/car.js          vehicle composition, cabin lights, struts, headlight spots, floor pools
src/ui.js           panel and view-dock bindings, state sync
src/styles.css      responsive showroom UI
scripts/smoke.mjs   Playwright interaction and rendering smoke test
```

## Notes

- Everything is local except the npm packages: Three.js, Vite and the Manrope font come from npm, and every runtime
  asset is generated in the browser.
- Geometry is built once at startup and shared where possible; the device pixel ratio is capped at 2, the composer
  target is multisampled 4×, and shadow casting is limited to meshes where grounding matters.
- Software WebGL works for headless verification, more slowly.
- This sample replaced an earlier run of the same prompt on White Whale v1.2.0 (the Valois S7, commit `da7ac532`).
