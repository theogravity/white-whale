# Valois S7 Grand Touring — Interactive 3D Showroom

A complete, single-vehicle Three.js / WebGL showroom: a modern European seven-seat family MPV / crossover rendered in a minimal neutral studio. Every surface, wheel, seat, light and trim piece is generated procedurally in code — there is no downloaded car model, no pre-rendered video and no image-based asset dependency.

How it was made:

- **Model:** [`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`](https://huggingface.co/diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000).
- **Engine:** [White Whale](../../README.md) [v1.2.0](../../CHANGELOG.md#v120) (image `white-whale:cca4636`), the native
  Rust + CUDA inference engine, on two RTX PRO 6000 Blackwell GPUs.
- **Reasoning effort:** `max`.
- **Harness:** Oh My Pi with the superpowers skills.
- **Prompt:** [PROMPT.md](PROMPT.md), by u/pzarevich, from their
  [r/DeepSeek post](https://www.reddit.com/r/DeepSeek/s/eLyWcPk2m6).

## Gallery

| | |
|---|---|
| ![Showroom hero view](screenshots/01-showroom-hero.jpg)<br>Showroom hero view | ![Front three-quarter view](screenshots/02-front-three-quarter.jpg)<br>Front three-quarter |
| ![Side profile](screenshots/03-side-profile.jpg)<br>Side profile | ![Rear three-quarter view](screenshots/04-rear-three-quarter.jpg)<br>Rear three-quarter |
| ![Exploded view of the assemblies](screenshots/05-exploded-assemblies.jpg)<br>Exploded assemblies | ![Cabin interior](screenshots/06-cabin-interior.jpg)<br>Cabin interior |

## Run locally

The commands below run from this directory (`showcase/car`).

Requirements: Node.js 20 or newer and a desktop browser with WebGL 2 enabled (hardware acceleration recommended for the smoothest frame rate).

```bash
npm install
npm run dev
```

Open the printed local URL (normally <http://localhost:5173>).

Production build and preview:

```bash
npm run build
npm run preview
```

## What is in the showroom

**The vehicle**
- Metallic graphite-silver 1.88 m wide, 4.68 m long, 1.70 m tall seven-seat crossover MPV on a 2.875 m wheelbase, with 20-inch wheels and raised crossover ride height.
- Lofted body shells with sculpted shoulders, real wheel-arch cutouts, a trimmed panoramic roof opening, two raised bonnet creases, body-coloured door handles, satin roof rails and a floating gloss-black D-pillar wrap.
- Five doors: four independently hinged side doors with glazed frames, mirrors, inner cards, armrests, speakers, handles and chrome trim, plus a lifting tailgate.
- Large tinted side glass, curved panoramic windscreen with two resting wipers and chrome beltline/roof-rail trim, a see-through tinted panoramic glass sunroof over the cabin, and a curved hatch glass with spoiler, wiper and high-mounted stop lamp.
- Wide diamond-studded shield grille with chrome surround and crest, slim angular LED headlights with clear covers, internal projectors and glowing DRL signatures, lower intake, sculpted air curtains, EU-style showroom plates and a satin skid plate. Wraparound rear LED clusters combine rear-face blades with quarter-panel sweeps.
- Machined 5 twin-spoke alloy wheels with black inserts, lug bolts, hub crests, drilled brake rotors and red calipers; lathed tires with real circumferential grooves, tread/sidewall relief and 235/50 R20 lettering.
- Full dark-leather seven-seat cabin (2 + 3 + 2): stitched/perforated seats, dashboard, climate vents, floating infotainment display, digital cluster, steering wheel with crest, centre console with rotary controller, cupholders and ambient lighting, headliner around the roof opening, and a lined cargo bay with floor, side trim, wheel humps and courtesy lamps.

**Studio and lighting**
- Seamless neutral cyclorama, polished floor, low circular showroom plinth with machined rings, soft contact shadow decal and real-time shadows.
- Procedural HDR-style studio environment map (softbox strips) generated with `PMREMGenerator` for accurate clearcoat paint, chrome, glass and alloy reflections.
- Physically based materials (`MeshPhysicalMaterial` for paint, clearcoat, glass and lenses; `MeshStandardMaterial` for metals, rubber, leather and interior trim), ACES filmic tone mapping and PBR light units.

**Controls**

| Action | How |
| --- | --- |
| Orbit / zoom / pan | Drag / scroll or pinch / right-drag on the car |
| Camera presets | `3/4 Front`, `Front`, `Profile`, `Rear 3/4`, `Top`, `Wheel`, `Cabin` pills |
| Open or close each door | Click `FL`, `FR`, `RL`, `RR` in the dock, or press `1`–`4` |
| Tailgate | Click `Hatch` or press `H` |
| Turn front wheels | Drag the steering slider, use the arrow buttons or press `←` / `→` |
| Headlights / taillights | `Head` / `Tail` buttons or `L` / `T` — fades LED emission, glow and real light pools |
| Turntable | `Turntable` button or `Space` |
| Exploded view | `Exploded` button or `E` — separates doors, wheels, bonnet, roof, hatch, fascias |
| Walk / inspection mode | `Walk mode` button or `I`; drag to look, `W A S D` to move, `Q`/`E` height, `Shift` to move faster, scroll to zoom; `Esc` or `I` exits |
| Keyboard shortcuts | Press `?` / open the studio guide button for the full list |
| Reset everything | `Reset` button or `R` — closes doors/hatch, centres steering, restores lights, turns off turntable/exploded, closes inspection mode and returns the camera to the hero view |

All controls are keyboard-accessible with visible focus states, live state readouts and `aria-pressed` states.

## Project map

```
index.html               page shell, HUD markup and inline icons
src/main.js              renderer, camera rig, interaction state machine, animation loop
src/style.css            HUD, dock, help panel, responsive and loading styles
src/studio.js            studio geometry, environment map, plinth, contact shadow, lights
src/materials.js         shared PBR material library
src/textures.js          procedural canvas textures (tires, displays, plates, grille, leather…)
src/utils.js             surface lofting/tessellation, extrusions, ribbons, static mesh batching
src/car/dimensions.js    package dimensions and analytic body profiles
src/car/exterior.js      hulls, greenhouse, roof/sunroof, bonnet, doors, mirrors, fascias, hatch
src/car/wheel.js         merged wheel, tire, rotor, caliper and alloy assemblies
src/car/lights.js        headlight, corner marker and taillight assemblies with emissive/glow rigs
src/car/interior.js      cabin shell, seven seats, dashboard, displays, steering wheel, console, cargo trim
src/car/badge.js         procedural crest emblem
public/favicon.svg       showroom favicon
```

## Notes

- Everything is local: Three.js, Vite and the bundled Manrope / Space Grotesk font files are installed from npm; runtime assets are generated in the browser.
- Meshes are batched by material for the cabin, doors, fascia and wheel assemblies, and static transparent parts are excluded from shadow casting to keep draw calls low.
- A small automation handle (`window.__VALOIS__`) exposes state and camera/control functions for smoke checks and power-user scripting.
- On very slow software WebGL implementations the first paint takes longer, but all controls and animations remain functional.
