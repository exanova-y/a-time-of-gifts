"""Map the recorded piano pulse and upper-register attacks to the Dusk timeline."""

import av
import cv2
import numpy as np
from dusk_motion import BEAT, FOCUS, FPS, OVERLAP, lake_depth, shot, smooth

# Measured B-flat and A-flat bass attacks in this performance, five notes apart.
BASS = (
    106.665,
    107.630,
    108.600,
    109.570,
    110.535,
    111.490,
    112.475,
    113.430,
    114.395,
    115.380,
    116.350,
    117.310,
    118.270,
    119.230,
    120.200,
    121.180,
    122.150,
    123.120,
    124.080,
    125.050,
    126.015,
    126.985,
    127.941,
    128.895,
    129.873,
    130.871,
    131.811,
    132.817,
    133.791,
    134.767,
    135.731,
    136.699,
    137.651,
)
CUE = 106.63


def piano():
    with av.open("src/assets/ambient.mp3") as audio:
        rate = audio.streams.audio[0].codec_context.sample_rate
        samples = []
        for frame in audio.decode(audio=0):
            samples.append(frame.to_ndarray().mean(axis=0))
            if frame.time > BASS[-1] + 0.5:
                break
    return np.concatenate(samples), rate


def treble_attacks(anchors):
    samples, rate = piano()
    cycles = (len(anchors) - 1) // 2
    times = np.interp(np.arange(cycles * 10) / 5, np.arange(len(anchors)), anchors)
    window = np.hanning(round(0.14 * rate))
    frequencies = np.fft.rfftfreq(len(window), 1 / rate)
    band = (frequencies > 325) & (frequencies < 1050)

    def spectrum(t):
        i = round(t * rate)
        return abs(np.fft.rfft(samples[i : i + len(window)] * window))[band]

    attacks = np.array([spectrum(t) - spectrum(t - 0.15) for t in times])
    # Suppress pitches that repeat at the same position in every bass cycle.
    pattern = np.median(attacks.reshape(cycles, 10, -1), axis=0)
    excess = attacks - 0.8 * np.tile(pattern, (cycles, 1))
    strength = np.linalg.norm(excess.clip(min=0), axis=1)
    lo, hi = np.percentile(strength, [30, 95])
    return times, np.clip((strength - lo) / (hi - lo), 0, 1)


def score(cycles, units):
    beats = cycles * 2
    anchors = np.array(BASS[: units * beats + 1])
    frames = round((anchors[-1] - anchors[0]) * FPS)
    times = CUE + np.arange(frames) / FPS
    position = np.interp(times, anchors, np.arange(len(anchors)) / beats)
    # Both original studies used the same ten cycles to estimate the motif.
    notes, strength = treble_attacks(BASS[: max(21, len(anchors))])
    delta = times[:, None] - notes
    # A short attack and a longer decay keep the paint moving between piano notes.
    response = np.exp(-0.5 * (delta / np.where(delta < 0, 0.065, 0.155)) ** 2)
    melody = np.clip(response @ strength / 1.5, 0, 1)
    return position, melody


def progress(position, melody):
    # Let melodic accents advance the wash without moving its midpoint off the bass.
    velocity = 0.45 + 1.55 * melody**2
    distance = np.cumsum(velocity) - velocity / 2
    marks = np.interp([0, 0.5, 1], position, distance)
    return np.interp(distance, marks, [0, 0.5, 1])


def transition(frame, index, phase, melody, fine):
    from dusk_paint import schedule

    field = cv2.GaussianBlur(schedule(index, broad=True), (0, 0), 10)
    for tick, mix, note in zip(phase, progress(phase, melody), melody, strict=True):
        t = (float(tick) - 0.5) * BEAT
        edge = OVERLAP * float(np.tanh(t / OVERLAP))
        outgoing = frame(index - 1, min(t, edge), from_end=True)
        incoming = frame(index, max(t, edge))
        # A translucent wash advances once. Accents change the brush, never the exposure.
        p = float(mix)
        wet = 4 * p * (1 - p)
        alpha = p + 0.64 * wet * (0.5 - field)
        wash = wet * (0.65 + 0.35 * float(note))
        # Keep the wash broad at the midpoint, then resolve the finer contours.
        detail = fine[index - 1] * smooth((0.54 - p) / 0.5)
        detail += fine[index] * smooth((p - 0.46) / 0.5)
        yield cv2.blendLinear(outgoing, incoming, 1 - alpha, alpha), wash, detail


def musical_cut(paths, cut, depth_maps=None, camera=None, dissolve=transition):
    clips = list(zip(FOCUS, paths, strict=True))
    lake = lake_depth(dict(clips)["rainbow"], depth_maps) if cut == "walk" else None
    if cut == "veo":
        cut = "walk"  # Same score, with Veo's own camera and weather.
    extended = cut in ("extended", "fine", "field", "walk")
    long_scenes = {"rainbow", "river"} if extended else set()
    if cut in ("fine", "field", "walk"):
        long_scenes.add("grass")  # The painted meadow follows the moonlit reeds.
    lengths = [2 if name in long_scenes else 1 for name in FOCUS]
    fine = [cut == "fine" and name == "rainbow" for name in FOCUS]
    if cut in ("field", "walk"):
        fine = [{"grass": 0.56, "rainbow": 0.68}.get(name, 0) for name in FOCUS]
    position, melody = score(1 if cut == "quick" else 2, sum(lengths))

    def frame(i, offset, from_end=False):
        t = (BEAT if from_end else 0) + offset / lengths[i]
        if i == len(clips) - 1:
            t = min(BEAT - 1, t)
        if camera:
            return camera(*clips[i], t)
        return shot(*clips[i], t, extended=extended, treatment=cut, lake=lake)

    # Each wash still takes one unit. Extra time belongs to the landscape alone.
    start = 0
    for i, length in enumerate(lengths):
        if i:
            span = (position >= start - 0.5) & (position < start + 0.5)
            phase = position[span] - (start - 0.5)
            yield from dissolve(frame, i, phase, melody[span], fine)
        first = start + (0.5 if i else 0)
        last = start + length - (0.5 if i < len(clips) - 1 else 0)
        for tick in position[(position >= first) & (position < last)]:
            yield frame(i, float(tick - start) * BEAT), 0, fine[i]
        start += length
