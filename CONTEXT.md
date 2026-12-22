# Dusk motion studies

### Broad strokes on the mountains (69)

- **Initial state** — The slopes in 65 were covered in fine marks of one size.
- **Goal state** — Mix broad and small strokes where the colour barely changes.
- **Obstacle** — Broad marks smear ridges and reeds. Cap each width at 55% of
  the distance to the nearest change of colour, and thin the fine marks that
  would bury the broad ones.
- **Scale** — Strokes span 5–42 pixels. Mean change between frames over the
  hills was 8.3 levels, against 8.4 with the original brush.

### From moonlit reeds to mountain brushwork (68)

- **Initial state** — 66 drew a separate layer of grass and horizontal sky
  strokes before revealing the second painting.
- **Goal state** — Let the meadow keep its own marks while the sky takes
  on the brushwork of the slopes over eight bass pulses.
- **Obstacle** — Matching afresh every frame makes a brush change partners.
  CUDA keeps a nearby mark from the same brush layer for its lifetime.
  Six bisections give 64 intervals of width, length, angle and curvature.
  At halfway the strokes lean horizontal and the turquoise takes light
  and shade from both shots.
- **Scale** — 280 frames at 1024 × 640 rendered and encoded in 53.98 s on
  the GB10. CPU time was 109.85 s user and 56.32 s system.

### Surf rising from the lake (67)

- **Initial state** — Every dissolve arrived sky first and worked down, with
  incoming marks already in their final directions.
- **Goal state** — From the rainbow lake to the surf, paint the water upward
  on slightly curved strokes that turn into the wave.
- **Obstacle** — A mark draws itself from tail to head, so its direction
  sets which way it paints. Marks at the front point up, lean up to 0.95 rad
  right with height, grow 80% longer and travel 2.2 px a frame. They relax to
  the wave's edge directions within a third of the dissolve. The arrival
  order now runs bottom to top with the middle ahead.
- **Scale** — One dissolve of about 80 frames. The GB10 rendered and
  encoded 744 frames in 84.32 s. At 4 px a frame and 120% extra length the
  strokes read as motion blur across the whole frame.
- **Open question** — `swell.py` swaps `render.Strokes` and `render.Separate`
  by name. `render.frames` should take the painter and dissolve as arguments
  once it is no longer being edited in parallel.

### First light in the meadow (64–66)

- **Initial state** — The reeds and the moon changed together.
- **Goal state** — Grow the meadow first, then take the purple sky through
  turquoise to the mountains.
- **Obstacle** — Stretching the whole timeline slows each brush. In 66
  the colour change takes eight bass pulses while each grass stroke takes
  about 0.74 pulses and each horizontal sky stroke takes 0.60.
- **Scale** — With cached depth, the GB10 rendered and encoded 280 frames
  in 42.74 s for 64, 44.94 s for 65 and 56.95 s for 66. CPU time for 66
  was 110.95 s user and 57.67 s system.

### Moonlit sky (62–63)

- **Initial state** — The first sky in 60 had small marks and dissolved
  into the meadow before the trio finished crossing.
- **Goal state** — Hold the moon for one flight and mix broad strokes with
  shorter accents.
- **Obstacle** — Large strokes can cover the moon and reed tips. Protect
  them with a soft mask and seed each sky stroke at birth to avoid flicker.
- **Scale** — 62 used up to 2.7× the original width. In 63 the sky brushes
  span 5–32 pixels. On the GB10 the 187-frame single shot took 22.89 s
  including encoding, with 55.64 s of user CPU and 27.33 s of system CPU.

### Backlit plumage on the counterturns (61)

- **Initial state** — 58's birds had one fixed tint for every painting. 60's
  see-through wings turned grey, because coverage dropped without adding light.
- **Goal state** — 50's emerald vanes and glowing outer feathers on 58's flight.
- **Obstacle** — 59's light table put every source 500–1,900 pixels outside
  the frame, in saturated colours, at no distance. The moon is at (478, 132)
  and lavender. The valley's lake is white and 1.9 units away, level with the
  birds. Each 32-pixel cell of the painting is now a lamp at its mesh depth,
  weighted by the solid angle the bird sees. Highlights are restored up to
  9× because paint clips them.
- **Scale** — 640 lamps per frame. Wings keep at least 86% coverage. The GB10
  rendered and encoded 744 frames in 90.91 s while sharing the GPU, up from
  66.01 s with the light table.
- **Turns** — Kept 58's tumbles by choice. A trial of rolls tilted 14° off
  the beak cut tail-first flight from 18.7% of turn frames to 0%, but lost
  the somersaults and flat spins that give each landscape its character.
- **Open question** — Lamps cover only what the camera sees. The half of the
  world behind it gets the mean colour, which is wrong for the rainbow, whose
  sun must be behind the viewer. The glow is one flat colour per feather
  triangle. 50 drew a shaft and an inner vane on each feather.

### Counterturns and translucent wings (60)

- **Initial state** — 58 had counterturns. The timed pairs in 59 had
  opaque feathers and strong blue highlights under the moon.
- **Goal state** — Combine the turns and pairs with a darker opening and
  light coming through the outer wing feathers.
- **Obstacle** — Turning with the camera drift caused a 51° jump in one
  frame. Orient the birds along the spline before shifting the framing.
  CUDA varies coverage across the shutter samples so the body behind a
  feather stays opaque.
- **Scale** — Peak rotation fell to 23° per frame. The GB10 rendered and
  encoded 744 frames in 63.41 s with cached depth. CPU time across threads
  was 198.88 s user and 96.97 s system.

### Lit magpies and circling pair (59)

- **Initial state** — 57 used a fixed light and ended just after the third trio.
- **Goal state** — Give each landscape its own light and let a pair enter
  as each trio exits.
- **Obstacle** — The last orbit needed four bass pulses. Shorten the
  crossings and stage the paths relative to the moving camera. Sample local
  colour from the painting and add directional highlights to the feather edges.
- **Scale** — Three paired flights of 1½ turns each. The GB10 rendered
  and encoded 744 frames in 63.16 s with cached depth. CPU time across
  threads was 199.89 s user and 96.86 s system.

### Counter-rotating magpies (58)

- **Initial state** — 57's birds crossed in three passes and banked with the flight.
- **Goal state** — A new heading and axis of rotation for each landscape.
- **Obstacle** — A sharp change of direction kinks the path. A natural spline
  through the route keeps it smooth, and its curvature sets the sense of each spin.
- **Scale** — Eight full turns per bird, each 1.7 bass notes long and at most 19°
  per frame. The film renders in 65 s on the GB10.

### Three magpies across five landscapes (57)

- **Initial state** — 33 used depth for brushwork and camera offsets on the
  last three shots. Its dissolves kept the two sources separate.
- **Goal state** — Let the birds bank and pass behind terrain while keeping
  the same stroke changes and piano cues.
- **Obstacle** — Each clip shows one side of the landscape. Keep camera
  travel small. Hold lake and valley geometry steady under moving mist,
  and interpolate the reeds, grass and wave between depth estimates.
- **Scale** — Each shot has 81,920 triangles. CUDA draws the two surfaces
  during a dissolve and tests three shutter samples of the birds against
  both depths. The GB10 rendered and encoded 744 frames in 61.20 s with
  cached depth. The timed command used 197.83 s of CPU user time and
  98.36 s of system time across threads, including encoding.

### 3D turn into the clouds (56)

- **Initial state** — 55 slid sideways between two flat pictures.
- **Goal state** — One camera turning in space, with the magpies in the clouds.
- **Obstacle** — The painting ends at its frame. Its estimated depth is close to
  a tilted plane, so the frame is projected onto relief. Cloud banks and
  invented summits cover what was never painted.
- **Scale** — A 29° turn over 7.6 s, then a slow drift. All 977 frames render
  and encode in 9 s on the GB10.

### Pan to the magpies (55)

- **Initial state** — 29 and 50 used piano excerpts 46 seconds apart.
- **Goal state** — One camera move and one continuous recording.
- **Obstacle** — Neither picture extends past its frame. Mirroring the edges
  drew symmetrical trees, so the valley's right side fills the gap instead.
- **Scale** — An 83-frame pan. Starting the score at 124.042 s keeps 29's
  dissolves within about 50 ms of the bass and 50's first downbeat in place.

### Magpie rendering

Study 49 lands downstrokes on 1, 3 and 5 of ten and holds the crest in the bank.
Study 50 locks the crop at row 56 while passengers and halos move. The GB10
rendered and encoded 279 frames with audio in 1.86 s and 1.89 s respectively.

#### Native CUDA C++ in study 48

- **Initial state** — Study 47 painted feather polygons with OpenCV, then
  copied three full shutter samples to the GPU each frame.
- **Goal state** — Play five downstrokes and five counts of banking while
  the camera, passengers and music continue at the same speed.
- **Obstacle** — Parallel polygon writes can reorder overlapping feathers.
  An atomic maximum selects the last layer, then a separable blur resolves
  its colour. The renderer shares the platform, flare and flow kernels with 47.
- **Scale** — Six phrases, 30 downstrokes. On the GB10, rendering and encoding
  all 279 frames took 1.93 seconds with the binary already built. Study 47
  took 23.08 seconds with the earlier renderer and different wing timing.

Study 47 fits two downstroke pairs into each piano figure from 45, the second
halfway to the next downbeat. The passengers and camera keep their timing.

Studies 36–47 use `dusk_magpies.py` for paths and sound, `dusk_air.py` for
CPU air and `dusk_wings.py` for anatomy. In `scripts/gpu/`, `magpies.py`
combines `cadence.py`, `canopy.py`, `concourse.py` and `lens.py` with
the walkers from `gait.py`, `passengers.py` and `platform.cu`.

#### Wing timing and light

From 153.125 s, 44 uses pulses 1 and 3 of each five. Study 46 uses 1 and 5
every other figure (22.5 s on GB10). Holding phase in glides preserves tail
spread and feather colour. In 42 CUDA traces toward the sun from the wings,
using a canopy boundary estimated from the photo to shade the flock.

#### Station passengers

- **Initial state** — Study 41 cropped the photographed passengers at the shoulders.
- **Goal state** — Show the crowd walking through the station under the moving halos.
- **Obstacle** — Sampling a moving silhouette to remove the original flare left
  a second outline. The lens pass now estimates the flare from an empty view
  reconstructed from the same photograph. The camera tilts down over seven
  seconds to reveal the walkers’ feet.
- **Scale** — Eleven passengers follow separate paths in metres. Each leg
  holds its foot on the ground for 59% of the stride. CUDA projects the meshes
  and their shadows at twice the output resolution with three shutter samples.
  Study 41 keeps the original flight timing. Study 45 uses 44’s piano accents.

The flock follows scripted paths. Wingbeats feed the velocity field,
and a Fourier projection removes divergence before the next frame.
OpenCV draws the feather layers and CUDA composites three shutter samples.

Rendering 279 frames at 1024 × 640 with audio took 5.0 s for CPU study 36,
14.8 s for CUDA study 37 and 24.0 s for the original 41 on the GB10 machine.
With passengers, 41 took 24.31 s and 45 took 23.00 s on the GB10. The GPU
studies draw more detailed feathers, double both fluid grid dimensions
and supersample the silhouettes. The timings compare different workloads.

### A Time of Gifts

- **Initial state** — 51 scripted the waves. In 52 Wan obscured the far channel,
  so stretch 56 frames of flow there and retain all 120 up close. Smooth exposure
  separately from glints. In 53 wave slopes and brush contrast broke up the
  reflections, but the old water texture still showed through.
- **Goal state** — In 54 let the height field supply the entire moving surface.
- **Obstacle** — Brushes on land can pick up water colour. Clear the mask before
  loading them. Substituting a checkerboard for the river and changing the old
  ripple and relief inputs left all 168 raw frames identical.
- **Scale** — Wan took 329 s and CPU preparation with depth cached took 2.95 s.
  GB10 rendering and encoding took 1.08 s for 52, 1.30 s for 53 and 1.10 s for 54.

- **Initial state** — Study 40 had 18 shots and an earlier station flock.
- **Goal state** — Connect the London lamp with the imagined tram light
  in seven shots, keeping 50’s wings in time with the piano.
- **Obstacle** — A centered dissolve could freeze the platform. Use frames
  697–975 at native speed and blend within that span. Rank curved strokes
  by first contact, then feather the boundaries on the GPU.
- **Scale** — Study 51 took 5.33 seconds on the GB10 for 1,161 frames,
  including decoding, audio, chapters and thumbnails after compilation.

In study 35, the barges, the Dutch thaw and the Nijmegen steps follow
PDF pages 43, 46 and 49. The five painted shots use frames from render 33
between its dissolves. Budapest is the course of the Danube imagined on
PDF page 322 while the walker is still on the bridge at Esztergom.

Study 34 follows a single reflection from the Thames to the Danube. The thaw,
spring flowers and border crossing each get four piano cycles. For a filmed
version, vary the speed of nearby objects as the walker passes them and let
the distant skyline hold still. The pins are visual references for the study.

### CUDA and video depth

- **Initial state** — The CPU blended overlapping strokes one at a time.
- **Goal state** — Keep their order while using depth to separate surfaces.
- **Obstacle** — Parallel writes to the same pixel change translucent colours.
  Each 16 × 16 tile records strokes in a bit set. Each pixel visits those
  strokes in ascending order. Relative depth fades marks across silhouettes.
- **Scale** — The GB10 painted and encoded 232 frames in 5.28 seconds.
  The full cached run took 13.1 seconds with camera motion and audio.
  The compositor and optical flow still run on the CPU.

The 744-frame fine study took about 107 seconds end to end on the CPU.
The CPU and GPU runs used different cuts and frame counts. Both start
with the same piano timing, camera motion and weather layers. The GPU
path adds depth maps before painting. Both encode H.264 and then mux audio.

### Dusk rendering pipeline

In 32 the camera and score still follow 29. Painting after a blend would
carry marks from one scene into another. Each scene now has its own canvas.
A median of 13 incoming depth maps sets a stable order for 460 brush passes.
Ranking arrival times keeps half coverage on the bass beat. At that point
the four reveals covered 97.9–99.6% of the farthest quarter and at most
0.3% of the nearest. The 744-frame render took 65.75 s on the GB10 with
cached depth, including the CPU opening glaze, dissolves and audio.

The camera studies follow the dominant motion measured in each source.
The rainbow's bright area moves up and left while the valley cloud bank
crosses left. A median depth surface separates the apparent motion of near
and far features. Reversing the wave before the dissolves keeps the piano
and both neighbouring scenes moving forward. On the GB10 the two 744-frame
cuts took 37.73 and 39.64 s to compose and estimate depth, then 17.01 and
17.28 s to paint and encode.

The oil study starts with a stationary painted hillside. Changes in Veo
luminance modulate a moving opening in the clouds. Surface slopes estimated
from fine paint texture catch highlights, while the lake keeps Veo's ripples.
The brightest part of the sweep muted the rainbow, so a thin band of colour
follows the arc as the sun crosses it. The GB10 run took 34.28 s to prepare
the study, composition and depth, then 17.35 s to paint and encode 744 frames.

1. ComfyUI runs the Wan and Veo workflows. The second shot is named `grass`.
   Its starting frame is cropped before sampling. The `walk` clips live in
   a separate folder so the other cuts keep their camera moves.
2. The piano score sets scene times and brush transitions. Optical flow slows
   Wan's forward movement through the meadow. The rainbow take was nearly
   stationary, so its median depth map guides a push across the lake in
   `walk`. In `veo`, the lake stays framed as the light moves over the hill.
3. Video Depth Anything Small estimates relative distance in the composed
   sequence. OpenCV measures motion and local edge direction.
4. CUDA moves strokes with the footage, varies their width with depth and
   blends their bristles in order. A final pass restores highlights and grain.
5. FFmpeg encodes the frames at 24 fps and adds the original piano excerpt.

The earlier 232-frame CPU quick benchmark took 36.37 s for composition and
painting, with a warm Numba cache and encoding excluded. The 20-thread
strip experiment reduced that to 17.94 s. The cached GPU quick run above
includes encoding and uses a different brush implementation. These figures
exclude upstream Wan generation.

For the 744-frame walk on the GB10, setup, composition and depth took
26.98 s with the lake depth cached. Painting and encoding took 17.28 s
(43.1 fps). Across 89 frames in the finished meadow, the near-right grass
moved about 81 pixels to the right while the horizon moved only 3 pixels.

The 744-frame Veo cut took 26.59 s for composition and depth, then 16.94 s
to paint and encode (43.9 fps). The two 120-frame inputs retain their
vertical framing. Optical flow stretches both to fit the same piano cues.

## 2026-12-20

- **Initial state** — Each of the five landscapes lasted two ten-note piano
  cycles in the slow cut. The camera accelerated at every transition.
- **Goal state** — A step through the foreground, a steady horizon and a
  longer view of the sunlight and cloud movement.
- **Obstacle** — Stretching an entire transition would keep the two
  landscapes superimposed during the sun sweep. Keeping the wash at two
  cycles leaves time to see the light cross the hillside on its own.
- **Scale** — The extended cut uses 14 cycles measured from this recording.
  The timing in `scripts/dusk_score.py` is specific to the excerpt starting
  at 1:46.63. A different performance will need its own bass timings.

### Fine brush study

- **Initial state** — Large strokes softened the cottages under the rainbow.
- **Goal state** — Resolve the hillside as the sunlight passes over it.
- **Obstacle** — Shrinking strokes alone leaves gaps. An extra pass follows
  contours and differences between the painting and the source, inspired by
  [Hertzmann’s coarse-to-fine method](https://mrl.cs.nyu.edu/projects/npr/painterly/index.html).
- **Scale** — The fine cut uses 16 cycles, including four for the painted
  meadow (shot two, `grass` in the workflow). The opening moonlit reeds
  still use the original `02-dusk-meadow.mp4` file for two cycles.

### Stroke-level dissolves (video 33)

- **Initial state** — Dissolves blended the two landscapes before painting,
  so every mark carried an average colour and read as fog. The outgoing clip
  froze in the second half of each dissolve and the incoming clip in the first.
- **Goal state** — Each mark belongs to one landscape. The switch spans about
  three of the 3.9 seconds (two ten-note cycles) with both clips moving.
- **Obstacle** — A mark that changes landscape mid-life would average the two
  through its colour persistence, so it respawns instead. A large random key
  scattered the first marks like confetti; the arrival field now dominates and
  early marks are translucent. The wave lasts one beat, so its two dissolves
  touch and the scene flags must reset when a new dissolve begins.
- **Scale** — 744 frames in about 62 s on the GB10. Clips play at roughly
  60–80% of 29's speed to cover their dissolves.
