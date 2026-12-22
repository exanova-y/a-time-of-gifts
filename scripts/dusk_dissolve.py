"""Keep two landscapes apart through each dissolve so strokes can choose one."""

import cv2

import dusk_camera
from dusk_glaze import ranks
from dusk_motion import BEAT, Y, smooth
from dusk_paint import schedule
from dusk_score import progress


def playing(scene, t):
    """Spread each clip over its dissolves as well, so neither landscape freezes."""
    # Beats per landscape in the Veo score; longer scenes take dissolves at half rate.
    half = BEAT / 2 / {"grass": 2, "rainbow": 2, "river": 2}.get(scene, 1)
    before = 0 if scene == "meadow" else half
    after = 0 if scene == "river" else half
    return (t + before) / (BEAT - (scene == "river") + before + after)


class Separate:
    def paint(self, view, *_):
        return view

    def reveal(self, frame, index, phase, melody, fine):
        field = cv2.GaussianBlur(schedule(index, broad=True), (0, 0), 10)
        # Sky first, then down the landscape, broken by the broad sweep.
        order = ranks(0.55 * field + 0.45 * Y)
        for tick, mix, note in zip(phase, progress(phase, melody), melody, strict=True):
            t = (float(tick) - 0.5) * BEAT
            outgoing = frame(index - 1, t, from_end=True)
            incoming = frame(index, t)
            p = float(mix)
            wet = 4 * p * (1 - p)
            wash = wet * (0.65 + 0.35 * float(note))
            detail = fine[index - 1] * smooth((0.54 - p) / 0.5)
            detail += fine[index] * smooth((p - 0.46) / 0.5)
            yield outgoing, incoming, wash, float(detail), p, order, index


def separate(paths, depth_maps):
    """Yield the camera cut as (outgoing, incoming, wash, fine, progress, order, dissolve).

    Outside a dissolve both images are the same, progress is -1 and dissolve is None.
    """
    dusk_camera.timing = playing  # Cut 29's timing froze each clip mid-dissolve.
    for item in dusk_camera.tracking_cut(paths, depth_maps, False, Separate()):
        if len(item) == 3:
            image, wash, fine = item
            item = image, image, wash, fine, -1.0, None, None
        yield item
