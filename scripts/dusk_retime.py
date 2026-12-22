"""Retiming for the painted Veo cut. Keep every frame, including both surf washes."""

import av
import numpy as np
from dusk_score import BASS, CUE, FPS

SOURCE_FRAMES = 744


def timeline():
    # First and last frame boundaries of the two dissolves containing the wave.
    first, last = (int(np.ceil((BASS[i] - CUE) * FPS)) for i in (18, 26))
    # Move both wave midpoints six bass beats earlier by the same time offset.
    advance = np.mean([BASS[i] - BASS[i - 6] for i in (20, 24)])
    # Extend normal speed beyond each edge before smoothing the speed changes.
    ramp = FPS // 2
    left, right = (first - ramp) / FPS, (last + ramp) / FPS
    end = round((BASS[24] - BASS[0]) * FPS) / FPS
    source = [0, BASS[4] - CUE, BASS[12] - CUE, left, right, SOURCE_FRAMES / FPS]
    target = [0, BASS[2] - CUE, BASS[8] - CUE, left - advance, right - advance, end]
    seconds = np.interp(
        np.arange(SOURCE_FRAMES + 1), np.rint(np.array(source) * FPS), target
    )
    # Smooth frame lengths, holding the opening and closing rates at the edges.
    intervals = np.pad(np.diff(seconds), ramp, mode="edge")
    kernel = np.hanning(2 * ramp + 1)
    durations = np.convolve(intervals, kernel / kernel.sum(), mode="valid")
    return np.r_[0, np.cumsum(durations)]


def faster(source, output):
    with av.open(str(source)) as video, av.open(str(output), "w") as dest:
        original = video.streams.video[0]
        if original.frames != SOURCE_FRAMES or original.average_rate != FPS:
            raise ValueError("Expected the 31-second Veo cut at 24 fps")
        track = dest.add_stream_from_template(original)
        track.time_base = original.time_base
        times = np.rint(timeline() / float(original.time_base)).astype(np.int64)
        # The H.264 decoder starts two frames before the first presentation time.
        ticks = int(1 / (original.time_base * FPS))
        for packet in video.demux(original):
            if packet.pts is None:
                continue
            p, d = packet.pts // ticks, packet.dts // ticks + 2
            packet.pts = int(times[p])
            packet.dts = int(times[d]) - 2 * ticks
            packet.duration = int(times[d + 1] - times[d])
            packet.stream = track
            dest.mux(packet)
