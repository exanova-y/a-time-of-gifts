# /// script
# requires-python = ">=3.13"
# dependencies = ["av", "numpy", "opencv-python-headless"]
# ///

"""Prepare shot 03 for both models, queue Wan or light its finished frames."""

import argparse
import shutil
from pathlib import Path

import av
import cv2
import numpy as np
from dusk import WORKFLOW, api_prompt, install, queue
from dusk_weather import foreground, mist, sunbreak

ROOT = Path(".dusk")
SOURCE = ROOT / "ComfyUI/input/dusk-rainbow.png"
VEO = ROOT / "veo-user/default/workflows/sweep/dusk-rainbow-veo.json"
WAN = WORKFLOW.with_name("dusk-rainbow-sweep.json")
PROMPT = (
    "A weather study in a living gouache painting. A single unbroken wide view from "
    "across a violet lake. The camera is completely still. A moving gap opens in "
    "fast flowing clouds. Warm sunlight sweeps steadily across the green hillside "
    "from left to right. The patch of sunlight starts on the lower left slope, "
    "glides to the tiny cottages beneath the rainbow, lingers over their pale roofs "
    "halfway through the shot, then travels to the far right. Cool indigo shadow "
    "follows behind it. The rainbow stays anchored in the same spot and glows "
    "briefly as the light passes. Translucent blue fog curls past the dark cliff "
    "and drifts low over the water. A soft golden reflection follows the lit grass "
    "in the ripples. Keep the original delicate fine brushwork, violet shadows and "
    "luminous blues, subtle soft edges throughout. Only the light, fog and water "
    "move."
)
NEGATIVE = (
    "camera movement, pan, zoom, camera shake, scene cut, flicker, strobe, lens "
    "flare, searchlight, glowing orb, additional rainbow, shifting land, changing "
    "buildings, people, boats, letters, text, photorealism, thick brushstrokes"
)


def wan(nodes):
    nodes[6]["widgets_values"] = [PROMPT]
    nodes[7]["widgets_values"] = [NEGATIVE]
    nodes[3]["widgets_values"][0] = 9613
    nodes[56]["widgets_values"][0] = SOURCE.name
    nodes[55]["widgets_values"] = [896, 672, 121, 1]
    nodes[58]["widgets_values"][0] = "sweep/rainbow"
    nodes[59]["widgets_values"] = [
        "## 03 · Rainbow sweep\n\nLight travels across the slope, pausing on the cottages. 120 frames at 24 fps."
    ]


def veo(nodes):
    nodes[1]["title"] = "03   /   Rainbow hillside"
    nodes[1]["widgets_values"][0] = SOURCE.name
    nodes[2]["title"] = "Hillside and lake   /   16:9"
    nodes[2]["widgets_values"] = [1024, 576, 0, 101]
    nodes[3]["title"] = "Veo 3.1   /   Sunlight crossing the valley"
    nodes[3]["widgets_values"][0] = PROMPT
    nodes[3]["widgets_values"][3] = NEGATIVE
    nodes[3]["widgets_values"][7] = 9613
    nodes[5]["title"] = "Rainbow sweep   /   5 s silent study"
    nodes[5]["widgets_values"][0] = "sweep/veo31-rainbow"


def illuminate(frame, u, x, y):
    density = mist(x, y, u * 0.71, 0.47)
    # Use the middle of the original sweep so the light stays in view.
    lit = sunbreak(frame, x, y, 0.26 + 0.47 * u, density)
    near = foreground("rainbow", lit, x, y, u * 0.8)
    return cv2.addWeighted(near, 0.68, lit, 0.32, 0)


def finish(target):
    source = max((ROOT / "output/sweep").glob("rainbow_*.mp4"), default=None)
    if not source:
        raise SystemExit("Wait for the Wan rainbow sweep to finish.")
    with av.open(str(source)) as video:
        stream = video.streams.video[0]
        if stream.frames != 120 or stream.average_rate != 24:
            raise SystemExit("Expected 120 frames at 24 fps.")
        width, height = stream.codec_context.width, stream.codec_context.height
        y, x = np.mgrid[:height, :width].astype("float32")
        x /= width
        y /= height
        with av.open(str(target), "w", options={"movflags": "+faststart"}) as output:
            track = output.add_stream("libx264", rate=24, options={"crf": "16"})
            track.codec_context.width, track.codec_context.height = width, height
            track.codec_context.pix_fmt = "yuv420p"
            for i, frame in enumerate(video.decode(video=0)):
                rgb = illuminate(frame.to_ndarray(format="rgb24"), i / 119, x, y)
                output.mux(
                    track.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24"))
                )
            output.mux(track.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--finish", type=Path, metavar="OUTPUT.mp4")
    mode.add_argument("--queue-wan", action="store_true")
    args = parser.parse_args()
    if args.finish:
        return finish(args.finish)
    if not SOURCE.exists():
        parser.error(f"Place the rainbow painting at {SOURCE}")
    (ROOT / "veo-input").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, ROOT / "veo-input" / SOURCE.name)
    install(VEO, "dusk-veo.json", veo)
    graph = install(WAN, "dusk.json", wan)
    print("Veo 3.1 workflow at http://127.0.0.1:8189/?workflows=sweep")
    print("Wan 2.2 workflow saved to", WAN)
    if args.queue_wan:
        payload = {
            "prompt": api_prompt(graph),
            "extra_data": {"extra_pnginfo": {"workflow": graph}},
        }
        print(queue(payload))


if __name__ == "__main__":
    main()
