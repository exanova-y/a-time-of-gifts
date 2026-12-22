# A Time of Gifts

Painterly motion studies for *A Time of Gifts*. They follow Patrick Leigh Fermor's
walk at dusk, timed to a piano recording. The rendering code, source images,
music and numbered example videos were moved here from the `garden` site repo.

Layout:
```
.
├── AGENTS.md          Code guidelines for people and agents
├── CHANGELOG.md       Dated changes to the studies
├── CONTEXT.md         Takeaways: initial state, goal state, obstacle, scale
├── examples/          Rendered studies, numbered in order of creation
├── originals/         Full-size source paintings for each shot
├── src/assets/        ambient.mp3 (the piano score) and dusk/ inputs
├── .dusk/             Untracked cache: ComfyUI, models, depth maps, builds
└── scripts/
    ├── aerial/        Native CUDA 3D camera and magpies over 29's valley
    ├── dusk*.py, dusk*.sh, dusk*.json   CPU pipeline, ComfyUI graphs, cuts
    ├── gpu/           CUDA renderers (Python + CuPy, .cu kernels)
    ├── journey/       Native CUDA cut of the seven-shot film
    ├── london/        Native CUDA study of shot 01, London
    ├── magpies/       Native CUDA magpie and station studies
    ├── pan/           Native CUDA pan from 29 to the magpies
    └── relief/        Five textured landscapes and 3D magpies
```
`src/assets/` keeps the same path as in `garden`, so the scripts run unchanged.

Setup:
- `git lfs pull` once after cloning. Videos, images and the MP3 are stored in Git LFS.
- Run every command from the repo root. Python scripts carry inline
  dependencies, so `uv run scripts/<name>.py` installs what each one needs.
- `.dusk/` holds the ComfyUI install, Wan and Video Depth Anything weights and
  cached depth maps (about 26 GB). `../garden/.dusk` links here so the
  ComfyUI servers started from `garden` keep their paths.
  On a new machine, run `bash scripts/dusk.sh` and follow the Video Depth
  Anything steps below.

The interactive Dusk preview page (`src/dusk.njk`, `src/js/dusk*.js`) stays in `garden`, because the site builds it.

### Dusk 2026 pipeline

**Use reference video for movement and changing light. Use a sourced painting
or photograph for the scene’s appearance.** Work on one shot at a time.
Decide what should move, what should stay fixed and which properties of the
reference to transfer. Keep camera motion, subject motion and lighting on
separate controls so a change to one can leave the others intact.

| Control | How the current studies use it | Code |
| --- | --- | --- |
| Motion vectors | Estimate forward and backward optical flow between frames. Use the displacement at each pixel to retime footage or carry brushstrokes with moving objects. | [Motion](scripts/dusk_motion.py), [CUDA painter](scripts/gpu/dusk.py) |
| Depth | Estimate relative depth with Video Depth Anything. Use the median across frames for stable camera parallax and per-frame depth for brush size. | [Camera](scripts/dusk_camera.py), [CUDA painter](scripts/gpu/dusk.py) |
| Rotation | Set camera yaw, pitch, roll and zoom per shot. Independently turn each stroke toward the local edge tangent so it follows the shape it paints. | [Camera pose](scripts/dusk_camera.py), [Edge direction](scripts/dusk_brush.py) |
| Surface relief | Estimate fine slopes from the painting’s texture. Vary the light angle to make different ridges of pigment catch highlights. | [Pigment](scripts/dusk_oil.py) |
| Illumination | Compare smoothed video brightness with the opening frame. Use the changes to modulate a moving patch of sunlight, keeping fine lake ripples separate. | [Oil relighting](scripts/dusk_oil.py), [Sky and valley light](scripts/dusk_light.py) |

These controls live in separate studies. A shared representation for all
fields is still a proposal. The camera paths and sun direction are authored
for each shot. Optical flow measures apparent motion in the image.

Start with [27](examples/27-dusk-rainbow-oil.mp4) for relighting a fixed painting,
[29](examples/29-dusk-gpu-camera.mp4) for changing the viewpoint, or
[33](examples/33-dusk-gpu-strokes.mp4) for keeping strokes attached to each
moving landscape through a dissolve.

#### 01 London · [compare 52 and 53](examples/53-dusk-thames.html)

The opening seven seconds include the full overlap with shot 02 in cut 51.
The camera stays fixed. Wan guides the Thames current, snow gusts and local
light. Study 24 supplies the timing of the mist lifting. The brush colours
come from [the London photograph](originals/dusk-london.png).

On the GB10 with the Video Depth Anything setup below, start
`bash scripts/dusk.sh` once and run `bash scripts/london/render.sh` in another
terminal. The first run installs the editable `dusk-london` workflow and
queues it in ComfyUI. After editing and saving it, run
`uv run --no-project python scripts/london/reference.py` to replace the cached
reference, then render again. Keep the workflow output at 120 frames, 24 fps.

```sh
# Each control ranges from 0 to 1. Defaults are CAMERA=0 MOTION=1 LIGHT=1.
OUTPUT=.dusk/london/lighting.mp4 MOTION=0 bash scripts/london/render.sh
```

Run `bash scripts/london/render.sh --height` for [53](examples/53-dusk-thames.mp4).
It reuses 52’s cached fields. Broad waves lift the painted Thames and fine
ripples redirect the lamplight inside the river mask. The camera, snow and
score match [52](examples/52-dusk-london.mp4). Keep both videos beside the
comparison page. Drag the divider or select a study to fill the frame.

Run `bash scripts/london/render.sh --river` for [54](examples/54-dusk-river.mp4).
This clears the photographed water before painting. The wave surface reflects
the skyline and lamps, then receives fresh brushstrokes and the same snow.
[Compare 53 and 54](examples/53-dusk-thames.html?compare=54) with both MP4s
beside the player.

```
scripts/london/
├── reference.py   ComfyUI graph and queue
├── fields.py      Stabilization, flow, depth and light
├── pigment.cuh    Edge-following brushwork
├── height.cuh     River height, surface normals and reflections
├── river.cuh      Shoreline mask and newly painted river for 54
├── snow.cuh       Snowfall at different depths
├── thames.cuh     Water, camera and relighting
├── main.cu        CUDA renderer
└── render.sh      Build, score and encode
```

### Dusk film

[69](examples/69-dusk-massif.mp4) is the mountain shot alone. Strokes grow
to fit the open slope around them, up to 42 pixels wide, and stay small near
ridges and reeds. Run `uv run scripts/relief/massif.py` with clip 21 and the
depth setup below. Edit `SMALL`, `LARGE` and `ROOM` for the range of sizes.

[68](examples/68-dusk-midpoints.mp4) uses the second shot's grass strokes
as the meadow changes colour. The sky passes through six levels of stroke
midpoints between the two paintings. Run
`uv run scripts/relief/moon.py --midpoints` with the inputs for 65.

[66](examples/66-dusk-long-dawn.mp4) gives the meadow and sky eight bass
pulses while each stroke keeps its speed. Run `uv run scripts/relief/moon.py --long`.

[65](examples/65-dusk-painted-dawn.mp4) grows the meadow in strokes that
shift from the colours of the reeds to those of the grass. Horizontal
strokes turn the purple sky turquoise before the mountains appear. Run
`uv run scripts/relief/moon.py --paint` with clips 02 and 21 and the depth
setup below. Use `--meadow` for [64](examples/64-dusk-daybreak.mp4), the
first pass with individual blades.

[63](examples/63-dusk-moon.mp4) holds the moonlit reeds until the first
trio leaves. Run `uv run scripts/relief/moon.py --widths 5 32` to set the
sky brush range in pixels. This uses shot 02 and the depth setup below.

[62](examples/62-dusk-broad-sky.mp4) gives the opening sky of 60 broader
marks. Run `uv run scripts/relief/counterturn.py --sky` for the full cut.
[Compare 60 on the left and 62 on the right](examples/62-dusk-broad-sky.jpg).

[67](examples/67-dusk-swell.mp4) is 61 with a new dissolve from the rainbow
lake into the surf. The wave is painted from the water upward, on strokes
that climb and lean right into the crest. Run `uv run scripts/relief/swell.py`.
Edit `LEAN`, `STRETCH` and `SPEED` for the arcs.

[61](examples/61-dusk-backlit.mp4) keeps 58's flight and gives the birds
50's emerald plumage. The painting lights them: each patch of it is a lamp
at its own depth, and the outer feathers glow when the light is behind. Run
`uv run scripts/relief/backlit.py` with the same inputs as 57.

[60](examples/60-dusk-counterduet.mp4) combines 58's counterturns with
59's circling pairs. The moonlit birds start in silhouette. Light passes
through the outer feathers as they turn. Run
`uv run scripts/relief/counterturn.py --duet` with the same inputs as 57.

[59](examples/59-dusk-duet.mp4) follows each trio with two magpies circling
each other. The pair enters at 7.8, 19.4 and 27.2 seconds. The wings catch
cool light over the reeds and surf, then gold over the valley. Run
`uv run scripts/relief/render.py --duet` with the same inputs as 57.

[58](examples/58-dusk-counterturn.mp4) keeps 57's landscapes and birds. The
flight reverses as each painting arrives, and each painting has its own axis
of rotation, turning against the curve of the path. Run
`uv run scripts/relief/counterturn.py`. Edit `ROUTE` for the path and `TURNS`
for the axes.

[57](examples/57-dusk-relief.mp4) follows three magpies through the five
landscapes of [33](examples/33-dusk-gpu-strokes.mp4). In 33 depth guides
brushwork and some camera moves. In 57 the camera and birds share a 3D
coordinate system with each landscape. Each mesh covers the visible surface
of its shot, so keep the camera close to the source viewpoint.

With 33's source clips and Video Depth Anything setup below, run
`uv run scripts/relief/render.py` on the GB10. Add `--meshes` to export
one static landscape per shot to `.dusk/relief/` instead. Keep each OBJ
beside its MTL and PNG. The birds animate separately in the film.

```
scripts/relief/
├── render.py    Depth, camera, OBJ export and 33's stroke dissolves
├── mesh.cu      CUDA rasterization, visibility and feather transmission
├── magpies.py   Bodies, articulated wings and piano-timed flight
├── counterturn.py  Counterturns and film assembly
├── sky.py       CUDA sky strokes and masks for the moon and reeds
├── moon.py      Moon shot and piano timing for the first transition
├── massif.py    Mountain shot with strokes sized to the open slope for 69
├── growth.cu    Grass growth, changing pigments and horizontal sky strokes
├── midpoint.cu  Local brush matching and recursive sky midpoints
├── backlit.py   50's plumage lit by the painting for 61
├── swell.py     Climbing strokes from the lake into the surf for 67
└── duet.py      Paired orbits and lighting for 59 and 60
```

[56](examples/56-dusk-magpies-clouds.mp4) plays 29's five landscapes. In the
last, the camera circles left around the valley in 3D and lifts over the
clouds as the magpies fly through. Run `bash scripts/aerial/render.sh` on the
GB10 to rebuild it from 29. Edit `circle` in `scripts/aerial/camera.cuh` to
change the camera path.

```
scripts/aerial/
├── depth.py     Relief of the valley from video depth
├── camera.cuh   Painter's view and the camera path
├── clouds.cuh   Brush marks, cloud banks and far summits
├── view.cuh     Ground, sky, cloud and feather passes
├── flock.hpp    Study 50's flight placed in space
├── main.cu      Frame loop
└── render.sh    Build, score and encode
```

[55](examples/55-dusk-magpies-pan.mp4) plays 29's five landscapes, then pans
left from the valley to the magpies in 50. Run `bash scripts/pan/render.sh`
on the GB10 to rebuild it from those two videos. Set `depart` in
`scripts/pan/main.cu` to start the pan earlier or later.

### Dusk storyboard

Open [51 · A Time of Gifts](examples/51-dusk-a-time-of-gifts.html) to play the
seven-shot cut with excerpts. Select a thumbnail to jump to that chapter.
Keep the matching JPG and [48-second film](examples/51-dusk-a-time-of-gifts.mp4)
beside the HTML. The film alone has music and numbered chapters.

Run `bash scripts/journey/render.sh` on the GB10 to rebuild the film and
thumbnail strip from 33, 50 and the four original photographs. It uses
NVCC, FFmpeg and about 1 GB of temporary space.

```
scripts/journey/
├── render.sh, main.cu    source clips, score, chapters and export
├── paint.cuh             brushstroke dissolves
├── water.cuh             London and the Dutch quay
├── keep.cuh              the misty keep
└── bridge.cuh            Budapest tram and bridge
```

Open [35 · A Time of Gifts](examples/35-dusk-a-time-of-gifts.html) locally
with its [89-second MP4](examples/35-dusk-a-time-of-gifts.mp4) in the same
folder. Select shot 05 for the Dutch meadow, 13 for the sunlit platform
or 18 for Budapest. The [three-page PDF](examples/35-dusk-a-time-of-gifts.pdf)
includes the excerpts and shot directions.

Open [34 · A Time of Gifts](examples/34-dusk-a-time-of-gifts.html) locally.
Choose **Play with Canto Ostinato** for the 62-second study or select a still.
Use the arrow keys to move between shots, Space to pause and Esc to return.
The [two-page PDF](examples/34-dusk-a-time-of-gifts.pdf) keeps the pin links.
Book links refer to `~/Downloads/a-time-of-gifts.pdf` on this machine.

### Dusk video tests

#### Video index

The videos in `examples/` are numbered by file creation time. Re-rendering
an existing cut keeps its number. The slow and quick cuts ran in parallel.

| Study | With Canto Ostinato | Silent |
| --- | --- | --- |
| Reeds test | — | [01](examples/01-dusk-reeds.mp4) |
| Meadow reveal test | — | [02](examples/02-dusk-meadow.mp4) |
| First sequence | [04](examples/04-dusk-ostinato.mp4) | [03](examples/03-dusk-sequence.mp4) |
| Impressionist | [06](examples/06-dusk-impressionist.mp4) | [05](examples/05-dusk-impressionist-silent.mp4) |
| Slow | [10](examples/10-dusk-ostinato-slow.mp4) | [07](examples/07-dusk-ostinato-slow-silent.mp4) |
| Quick | [09](examples/09-dusk-ostinato-quick.mp4) | [08](examples/08-dusk-ostinato-quick-silent.mp4) |
| Extended | [12](examples/12-dusk-ostinato-extended.mp4) | [11](examples/11-dusk-ostinato-extended-silent.mp4) |
| Fine | [14](examples/14-dusk-ostinato-fine.mp4) | [13](examples/13-dusk-ostinato-fine-silent.mp4) |
| GPU quick | [15](examples/15-dusk-gpu-quick.mp4) | — |
| GPU fine | [16](examples/16-dusk-gpu-fine.mp4) | — |
| GPU field | [17](examples/17-dusk-gpu-field.mp4) | — |
| GPU walk | [18](examples/18-dusk-gpu-walk.mp4) | — |
| Meadow wind preview from the Wan walk | — | [19](examples/19-dusk-wan-meadow-wind.mp4) |
| Alpine meadow sprint from the photograph | — | [20](examples/20-dusk-wan-alpine-run.mp4) |
| Veo 3.1 alpine meadow sprint | — | [21](examples/21-dusk-veo-alpine-run.mp4) |
| Wan rainbow sweep with composited sunlight | — | [22](examples/22-dusk-wan-rainbow-sweep.mp4) |
| Veo 3.1 rainbow sweep | — | [23](examples/23-dusk-veo-rainbow-sweep.mp4) |
| Veo 3.1 rainbow with lake mist, take 2 | — | [24](examples/24-dusk-veo-rainbow-mist.mp4) |
| GPU cut with the Veo meadow and rainbow | [25](examples/25-dusk-gpu-veo.mp4) | — |
| Faster Veo cut with full-length waves | [26](examples/26-dusk-veo-faster.mp4) | — |
| Rainbow in oils, isolated light sweep | — | [27](examples/27-dusk-rainbow-oil.mp4) |
| Full cut with the rainbow in oils | [28](examples/28-dusk-gpu-oil.mp4) | — |
| Camera follows the light and retreats from the wave | [29](examples/29-dusk-gpu-camera.mp4) | — |
| Same camera moves with the wave in reverse | [30](examples/30-dusk-gpu-reverse.mp4) | — |
| Six-second wave comparison, forward on the left | — | [31](examples/31-dusk-wave-comparison.mp4) |
| Glazed dusk and brushstrokes ordered by depth | [32](examples/32-dusk-gpu-glaze.mp4) | — |
| Dissolves where each stroke keeps one scene's colour | [33](examples/33-dusk-gpu-strokes.mp4) | — |
| A Time of Gifts, 18-shot storyboard | [35](examples/35-dusk-a-time-of-gifts.mp4) | — |
| Magpies over the road, CPU | [36](examples/36-dusk-magpies.mp4) | — |
| Magpies over the road, CUDA | [37](examples/37-dusk-magpies-cuda.mp4) | — |
| The walk with the road flock | [38](examples/38-dusk-a-time-of-gifts.html) | — |
| Magpies at the station | [39](examples/39-dusk-magpies-station.mp4) | — |
| The walk with the station flock | [40](examples/40-dusk-a-time-of-gifts.html) | — |
| Station passengers walking under the sweeping halos | [41](examples/41-dusk-magpies-halos.mp4) | — |
| Station magpies entering from shadow | [42](examples/42-dusk-magpies-canopy.mp4) | — |
| Canopy shadows without feather rim lighting | [43](examples/43-dusk-magpies-no-rim.mp4) | — |
| Wingbeats timed to the piano | [44](examples/44-dusk-magpies-rhythm.mp4) | — |
| Walking passengers with the rhythmic flock | [45](examples/45-dusk-magpies-passengers.mp4) | — |
| Two flaps and a glide at half speed | [46](examples/46-dusk-magpies-half-time.mp4) | — |
| Double-time wingbeats with walking passengers | [47](examples/47-dusk-magpies-double-time.mp4) | — |
| Five flaps, five counts of gliding, native CUDA C++ | [48](examples/48-dusk-magpies-five-and-five.mp4) | — |
| Flaps on 1, 3 and 5 with the same five-count glide | [49](examples/49-dusk-magpies-half-rate.mp4) | — |
| Same rhythm with the camera fixed at the opening height | [50](examples/50-dusk-magpies-locked.mp4) | — |
| A Time of Gifts, seven shots | [51](examples/51-dusk-a-time-of-gifts.mp4) | [Shot index](examples/51-dusk-a-time-of-gifts.html) |
| 01 London, snow and reflected light | [52](examples/52-dusk-london.mp4) | [Photo](originals/dusk-london.png) |
| 01 London, height field on the Thames | [53](examples/53-dusk-thames.mp4) | [Compare](examples/53-dusk-thames.html) |
| 01 London, fully replaced water | [54](examples/54-dusk-river.mp4) | [Compare](examples/53-dusk-thames.html?compare=54) |
| Landscapes from 29, pan left to the magpies in 50 | [55](examples/55-dusk-magpies-pan.mp4) | — |
| 3D turn over the valley in 29 as magpies fly through the clouds | [56](examples/56-dusk-magpies-clouds.mp4) | — |
| Three magpies through five landscapes rebuilt from 33's sources | [57](examples/57-dusk-relief.mp4) | — |
| Magpies reverse with each landscape and spin against their path | [58](examples/58-dusk-counterturn.mp4) | — |
| Three magpies followed by a circling pair in changing light | [59](examples/59-dusk-duet.mp4) | — |
| Counterturns and circling pairs with translucent wings | [60](examples/60-dusk-counterduet.mp4) | — |
| 58's counterturns with 50's plumage, lit by each painting | [61](examples/61-dusk-backlit.mp4) | — |
| 61 with the surf painted upward from the rainbow lake | [67](examples/67-dusk-swell.mp4) | — |
| Broader strokes in the first sky of 60 | [62](examples/62-dusk-broad-sky.mp4) | [Compare](examples/62-dusk-broad-sky.jpg) |
| Moonlit reeds with varied sky strokes | [63](examples/63-dusk-moon.mp4) | — |
| Grass growing before dawn | [64](examples/64-dusk-daybreak.mp4) | — |
| Meadow and turquoise sky in brushstrokes | [65](examples/65-dusk-painted-dawn.mp4) | — |
| Eight pulses from moonlight to mountains | [66](examples/66-dusk-long-dawn.mp4) | — |
| Mountains alone with varied, broader strokes | [69](examples/69-dusk-massif.mp4) | — |
| Meadow brushwork and recursive sky midpoints | [68](examples/68-dusk-midpoints.mp4) | — |

The five [individual shots](examples/dusk-shots/) use a separate 01–05
sequence in [playback order](examples/dusk-shot-index.jpg).

#### Magpie studies

Run `bash scripts/magpies/render.sh --locked` for [study 50](examples/50-dusk-magpies-locked.mp4).
Use `--half-rate` for [study 49](examples/49-dusk-magpies-half-rate.mp4) with the downward tilt.
Omit the flag for [study 48](examples/48-dusk-magpies-five-and-five.mp4).
It builds a native renderer in `.dusk/native/` with NVCC, cuFFT and libpng.
Set `FFMPEG` to an executable or put FFmpeg on PATH. The GB10 also has a
fallback binary available through `uv` and `imageio-ffmpeg`.

```
scripts/
├── magpies/
│   ├── render.sh, main.cu, device.cuh      build, frame loop and GPU memory
│   ├── flight.hpp                         paths and ten-count piano phrases
│   ├── feathers.hpp, plumage.cuh          bird geometry and rasterization
│   ├── concourse.hpp, gait.hpp, station.cuh   station and walkers
│   └── wind.cuh, light.cuh                fluid projection and compositing
└── gpu/  flow.cu, lens.cu, platform.cu    kernels shared with earlier studies
```

Run `CUPY_ACCELERATORS=cub uv run scripts/gpu/magpies.py --double-time` from
the project root on the GB10 for [study 47](examples/47-dusk-magpies-double-time.mp4).
Use `--half-time` for 46 or `--passengers` for the original rhythm with walkers in 45.
Use `--halos` for the same walkers with 41’s original flock timing.
Use `--rhythm` for 44, `--no-rim` for 43, `--canopy` for 42, `--station` for 39
or omit the flag for 37.
`uv run scripts/dusk_magpies.py` renders the CPU study, 36.

#### Render the studies

On the NVIDIA GB10, run `bash scripts/dusk.sh`. First launch installs ComfyUI
and downloads about 18 GB of Wan 2.2 weights. It uses the site's field image
unless you put a full-size JPEG at `.dusk/field.jpg` before setup.
Open [ComfyUI](http://127.0.0.1:8188) and select
`dusk` in Workflows. The launcher copies [the graph](scripts/dusk.json) once
and preserves edits saved in ComfyUI. Keep the server running.

In another terminal, queue two silent 1024 × 640 drafts with the same seed.
The first uses the saved prompt. The second asks for a meadow reveal. Once both
finish, compare six frames from each five-second clip.

```sh
uv run scripts/dusk.py both --seed 413
uv run scripts/dusk-review.py .dusk/output/tests/*.mp4
```

Use `reeds` or `meadow` instead of `both` for one render, optionally with
`--prompt "…"`. The runner reads the saved graph's settings. Run structural
changes directly in ComfyUI. Clips and `.dusk/review.jpg` stay local.

```text
scripts/
├── dusk.sh          Install and start ComfyUI
├── dusk.json        Editable Wan workflow
├── dusk-veo.sh      Start a separate ComfyUI server for Veo
├── dusk-veo.json    Editable Veo 3.1 meadow walk and five-second trim
├── dusk-alpine.py   Set up the alpine run for Wan and Veo
├── dusk-sweep.py    Animate the rainbow hillside and time the passing sunlight
├── dusk.py          Queue shots through the local API
├── dusk-review.py   Check duration and compare frames
├── dusk-scenes.py   Queue the four scenes after Meadow
├── dusk_motion.py   Camera travel and brush transitions
├── dusk_camera.py   Project each shot along its own camera path
├── dusk_light.py    Glaze the sky, follow reed stems and light the valley
├── dusk_glaze.py    Reveal each painted landscape from far to near
├── dusk_dissolve.py Keep both landscapes playing and apart through a dissolve
├── dusk_weather.py  Moving cloud layers and sweeping light
├── dusk_oil.py      Relight the painted rainbow with Veo mist and reflections
├── dusk_paint.py    Track and renew impressionist strokes
├── dusk_brush.py    Draw curved strokes with individual bristles
├── dusk_score.py    Time the washes to the recorded piano parts
├── dusk_retime.py   Speed up video 25 around the wave passage
├── dusk-cut.py      Assemble the sequence and music preview
├── gpu/dusk.py      Render the music cuts with CUDA and video depth
├── gpu/magpies.py   Render a single flock study
├── gpu/canopy.py    Stage the incoming birds and shade their feathers
├── gpu/cadence.py   Time the wingbeats to the piano
├── gpu/concourse.py Reconstruct the station behind the photographed passengers
├── gpu/gait.py      Set walking paths, joint positions and clothing
├── gpu/passengers.py Build the passenger meshes and sample the shutter
├── gpu/platform.cu  Project passengers and shadows onto the platform
├── gpu/lens.py      Move the two flare rings across the station
└── gpu/strokes.py   Dissolve cut 29 one stroke at a time
```

For the 15-second cut, place the four PNGs in `.dusk/ComfyUI/input/` as
`dusk-grass.png`, `dusk-rainbow.png`, `dusk-surf.png` and `dusk-river.png`.
Run `uv run scripts/dusk-scenes.py` once for all four or append a scene name
to rerender its saved graph. When the queue finishes, run
`uv run scripts/dusk-cut.py`. It uses `examples/02-dusk-meadow.mp4` and the
latest render of each scene. Find the silent sequence, listening copy and
three-second shots in `examples/`. Use `--start` to change the music cue
in seconds and `--out` to save another cut separately. To adjust camera
targets or brush timing, edit `FOCUS` or `OVERLAP` in `dusk_motion.py` and
rerun only the cut. Each transition spans twice `OVERLAP` frames.

Run `uv run scripts/dusk-cut.py --impressionist` to repaint the cached shots
continuously with strokes arriving from all directions.

For the music-timed version, run `uv run scripts/dusk-cut.py --cycles 2`
for the 19.33-second cut or `--cycles 1` for the 9.67-second cut. Both use
the measured bass attacks in `src/assets/ambient.mp3` starting at 1:46.63.
Each wash begins halfway through a scene and finishes halfway through the
next. Upper-register accents guide its pace, brush width and transparency.

Run `uv run scripts/dusk-cut.py --extended` for the 27.13-second cut.
The rainbow and mountain valley each get four piano cycles. Sunlight
sweeps over the cottages, and only the transition into the waves keeps
the camera push. The other scenes use foreground motion for a sense of
stepping forward.

Run `uv run scripts/dusk-cut.py --fine` for the 31-second study. The moonlit
reeds last two piano cycles and the painted meadow follows for four.
In the rainbow scene the brushes
shrink to 32% of their usual size, with extra strokes along contours.
Watch [the cut](examples/14-dusk-ostinato-fine.mp4), use the
[silent copy](examples/13-dusk-ostinato-fine-silent.mp4), or
[compare the rainbow frames](examples/dusk-rainbow-comparison.jpg).

The [numbered shot index](examples/dusk-shot-index.jpg) follows playback
order from 01 Moonlit reeds through 02 Painted meadow, 03 Rainbow hillside,
04 Breaking wave and 05 Mountain valley.

#### Veo 3.1 meadow study

With ComfyUI installed and `dusk-grass.png` in its input folder, run
`bash scripts/dusk-veo.sh`. Open the [Veo workflow](http://127.0.0.1:8189/?workflows=veo)
and sign in to Comfy. The separate server leaves the offline Wan queue
on port 8188 alone. Running the partner node sends the cropped painting
and prompt to the service and uses [Comfy credits](https://docs.comfy.org/tutorials/partner-nodes/pricing).
Check the displayed cost before running. The graph requests six silent
seconds at 720p and saves the first five to `.dusk/veo-output/meadow/`.

#### Alpine meadow sprint

Place the 736 × 548 photograph at `.dusk/ComfyUI/input/dusk-alpine.png`.
With the local Wan server running, use
`uv run --no-project scripts/dusk-alpine.py --queue-wan` for a five-second
896 × 672 clip in `.dusk/output/run/`. The editable graph is named
`dusk-alpine-run`. Omit `--queue-wan` to install both graphs without rendering.
The [Veo version](http://127.0.0.1:8189/?workflows=alpine) uses the
separate server above and a 16:9 crop. Only a manual run there uses credits.

#### Rainbow sweep

With `dusk-rainbow.png` in the local ComfyUI input folder, run
`uv run scripts/dusk-sweep.py --queue-wan`. Edit `dusk-rainbow-sweep` in
ComfyUI for subsequent takes. After the queue finishes, run
`uv run scripts/dusk-sweep.py --finish .dusk/sweep.mp4` to add a five-second
pass of sunlight and low mist to the latest take. Running the script without
options prepares both graphs, including the [Veo version](http://127.0.0.1:8189/?workflows=sweep),
without submitting a job.

### Dusk on the GB10

Run `uv run scripts/gpu/dusk.py` from the repo root to render the
[quick cut](examples/15-dusk-gpu-quick.mp4). Use `--cut slow`, `--cut extended`
or `--cut fine` for longer cuts. The script reuses the five source clips
above and the existing piano timing. CuPy compiles the CUDA kernels on
first use. Depth maps and silent renders stay in `.dusk/`. Compare the
[fine cut](examples/16-dusk-gpu-fine.mp4) with the
[quick cut and depth maps](examples/dusk-gpu-depth.jpg). Brighter areas are closer.

For the revised [meadow and hillside cut](examples/17-dusk-gpu-field.mp4),
run `uv run scripts/gpu/dusk.py --cut field`. It keeps the 31-second piano
timing. Shot two uses the left 656 × 410 pixels starting at (0, 2) of
the original 736 × 414 `dusk-grass.png`. The saved ComfyUI grass workflow
crops before video generation. Run `uv run scripts/dusk-scenes.py grass`
to regenerate that clip and wait for it to finish before assembling the cut.

For [the walk](examples/18-dusk-gpu-walk.mp4), keep ComfyUI running and
queue both tracking shots with `uv run scripts/dusk-scenes.py walk`.
Once the queue finishes, run `uv run scripts/gpu/dusk.py --cut walk`.
The meadow and rainbow clips come from `.dusk/output/walk/`. The other
three shots use the same sources as the field cut. Wan supplies the forward
steps through the cropped meadow and soft outdoor light in both shots.
The rainbow take uses a depth map to move across the water toward the cottages.

Run `uv run scripts/gpu/dusk.py --cut veo` for [the Veo cut](examples/25-dusk-gpu-veo.mp4).
It pairs the alpine meadow (21) with the second rainbow take (24) on the
same piano timeline. Both shots keep their own camera motion. The renderer
crops 64 pixels from each side of the 720p clips to fit the 16:10 frame.

Run `uv run scripts/dusk-cut.py --faster` to make [video 26](examples/26-dusk-veo-faster.mp4)
from video 25. It keeps all 744 frames and varies their playback speed to
fit 23.21 seconds of the original piano recording. The waves and their
two dissolves run at 24 fps from 11.65 to 19.40 seconds.

Run `uv run scripts/gpu/dusk.py --cut oil` to make the [five-second study](examples/27-dusk-rainbow-oil.mp4)
and [31-second piano cut](examples/28-dusk-gpu-oil.mp4). Shot three uses
[a new oil painting](originals/dusk-deluge.png) inspired by Turner's
[*The Morning after the Deluge*](https://shop.tate.org.uk/jmw-turner-light-and-colour-goethes-theory/turner1401.html).
Video 24 supplies the changing cloud light, mist and ripples.

With study 27 in `examples/`, run `uv run scripts/gpu/dusk.py --cut camera`
or `uv run scripts/gpu/dusk.py --cut reverse`. Both versions follow the
rainbow light left and up, pull back from the crest, and turn left with
the valley clouds. Only the wave footage runs backward in the second cut.
Compare [the two waves](examples/31-dusk-wave-comparison.mp4) side by side.

Run `uv run scripts/gpu/dusk.py --cut glaze` for [video 32](examples/32-dusk-gpu-glaze.mp4).
It uses the camera paths, forward-breaking wave and piano from 29. Each
dissolve lays down distant strokes first and reaches half coverage on the
bass note. The opening sky fades from blue-violet to apricot. A slow band
of sunlight follows the clouds to the left across the final valley.

Run `uv run scripts/gpu/strokes.py` for [video 33](examples/33-dusk-gpu-strokes.mp4).
It repaints 29, but each mark in a dissolve takes its colour from one landscape.
Marks switch by respawning, sky first and broad strokes before fine ones, and
the incoming landscape's marks paint on top. The switch spreads over about
three seconds of each two-cycle (3.9 s) dissolve, half done on the bass note.
Marks ahead of the front arrive as a glaze. Both clips keep playing, slowed
to cover their dissolves, where 29 held them still. Add `--count 170 --out <folder>` to
test the first dissolve.

On a fresh CUDA 13 machine, install the pinned
[Video Depth Anything Small](https://github.com/DepthAnything/Video-Depth-Anything)
code and weights once before rendering.

```sh
vda=.dusk/Video-Depth-Anything
git init "$vda"
git -C "$vda" fetch --depth=1 https://github.com/DepthAnything/Video-Depth-Anything \
  4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C "$vda" checkout --detach FETCH_HEAD
curl -fL https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth \
  -o .dusk/video_depth_anything_vits.pth
```

