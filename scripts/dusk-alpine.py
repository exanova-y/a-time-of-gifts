"""Install editable alpine sprint graphs. Only the local Wan job can be queued here."""

import argparse
import shutil
from pathlib import Path

from dusk import WORKFLOW, api_prompt, install, queue

ROOT = Path(".dusk")
SOURCE = ROOT / "ComfyUI/input/dusk-alpine.png"
VEO = ROOT / "veo-user/default/workflows/alpine/dusk-alpine-veo.json"
WAN = WORKFLOW.with_name("dusk-alpine-run.json")
PROMPT = (
    "First-person POV sprint through this wild alpine meadow. Already running fast "
    "from the first frame, the camera races forward at a runner's chest height, "
    "heading straight downhill into the sunlit green valley between the rounded hills. "
    "Tall silvery seed heads and yellow flowers rush toward the lens, whipping past "
    "the bottom and both sides in rapid succession, revealing fresh clumps of grass "
    "with every stride. Strong foreground parallax and natural motion blur at the edges. "
    "The camera bobs lightly with quick rhythmic footfalls, the horizon stays level. "
    "Wind sends waves across the grass from left to right. Faraway snow-streaked "
    "mountain ridges stay steady beneath the pale blue sky. Photorealistic daylight, "
    "original colors. One continuous fast forward tracking shot, fixed focal length, "
    "full speed until the final frame."
)
NEGATIVE = (
    "static viewpoint, slow motion, optical zoom, pan, drone, aerial flight, time lapse, "
    "violent shaking, rolling horizon, jump cut, flicker, morphing hills, visible runner, "
    "legs, feet, hands, people, animals, cars, road, trail, buildings, text, logo"
)


def wan(nodes):
    nodes[6]["widgets_values"] = [PROMPT]
    nodes[7]["widgets_values"] = [NEGATIVE]
    nodes[56]["widgets_values"][0] = SOURCE.name
    nodes[55]["widgets_values"] = [896, 672, 121, 1]
    nodes[3]["widgets_values"][0] = 4219
    nodes[58]["widgets_values"][0] = "run/alpine"
    nodes[59]["widgets_values"] = [
        (
            "## Alpine meadow · Wan 2.2\n\nFirst-person sprint at 24 fps. "
            "Preserve the 4:3 framing. Keep 120 of 121 frames."
        )
    ]


def veo(nodes):
    nodes[1]["title"] = "Alpine meadow   /   First frame"
    nodes[1]["widgets_values"][0] = SOURCE.name
    nodes[2]["widgets_values"] = [736, 414, 0, 64]
    nodes[3]["title"] = "Veo 3.1   /   Running through the meadow"
    nodes[3]["widgets_values"][0] = PROMPT
    nodes[3]["widgets_values"][3] = NEGATIVE
    nodes[5]["widgets_values"][0] = "run/veo31-alpine"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-wan", action="store_true")
    args = parser.parse_args()
    if not SOURCE.exists():
        parser.error(f"Place the alpine meadow photo at {SOURCE}")
    (ROOT / "veo-input").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, ROOT / "veo-input" / SOURCE.name)
    install(VEO, "dusk-veo.json", veo)
    graph = install(WAN, "dusk.json", wan)
    print("Veo 3.1 workflow available at http://127.0.0.1:8189/?workflows=alpine")
    print("Wan 2.2 workflow saved to", WAN)
    if args.queue_wan:
        print(
            queue(
                {
                    "prompt": api_prompt(graph),
                    "extra_data": {"extra_pnginfo": {"workflow": graph}},
                }
            )
        )


if __name__ == "__main__":
    main()
