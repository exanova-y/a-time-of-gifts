"""Produce a motion and lighting reference from the London photograph."""

import json
import shutil
import sys
from pathlib import Path
from time import sleep
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dusk import SERVER, WORKFLOW, api_prompt, install, queue

GRAPH = WORKFLOW.with_name("dusk-london.json")
CACHE = Path(".dusk/london")
IMAGE = Path("originals/dusk-london.png")


def configure(nodes):
    nodes[56]["widgets_values"][0] = IMAGE.name
    nodes[55]["widgets_values"] = [768, 480, 121, 1]
    nodes[3]["widgets_values"][:2] = [4531, "fixed"]
    nodes[58]["widgets_values"][0] = "london/thames"
    nodes[59]["widgets_values"][0] = (
        "## Dusk 01 · London\n\nLocked camera. Transfer only motion and changes "
        "in illumination to the original photograph. Save to london/thames."
    )
    nodes[6]["widgets_values"][0] = (
        "A locked tripod view of the snowy Thames at dusk. Cold currents run "
        "continuously across the foreground water. Long amber reflections from "
        "the gas lamps break into a hundred shifting gold fragments on small "
        "waves. A gust of thick falling snow drifts sideways, veiling the distant "
        "clock tower and softening its light. The nearest lantern glows through "
        "the swirling snow. A single continuous shot. Fixed architecture and horizon."
    )
    nodes[7]["widgets_values"][0] = (
        "camera movement, dolly, pan, zoom, shake, frozen water, still snow, "
        "boats, pedestrians, text, logos, cuts, distorted buildings, lightning"
    )


def get(endpoint):
    with urlopen(f"{SERVER}/{endpoint}", timeout=15) as response:
        return json.load(response)


def submit(graph, state):
    # Reattach after a disconnected client, but allow for a server restart.
    if state.exists():
        job = state.read_text().strip()
        active = {row[1] for group in get("queue").values() for row in group}
        if job in active or job in get(f"history/{job}"):
            return job
    job = queue(
        {
            "prompt": api_prompt(graph),
            "extra_data": {"extra_pnginfo": {"workflow": graph}},
        }
    )
    state.write_text(job)
    return job


def reference():
    CACHE.mkdir(exist_ok=True)
    shutil.copyfile(IMAGE, Path(".dusk/ComfyUI/input") / IMAGE.name)
    graph = install(GRAPH, "dusk.json", configure)
    state = CACHE / "job"
    job = submit(graph, state)
    print(f"ComfyUI · {job}", flush=True)
    while not (result := get(f"history/{job}").get(job)):
        sleep(3)
    if result["status"]["status_str"] != "success":
        state.unlink()
        raise RuntimeError(result["status"]["messages"][-1])
    files = result["outputs"]["58"]
    item = next(
        f for group in files.values() for f in group if f["filename"].endswith(".mp4")
    )
    path = Path(".dusk/output") / item["subfolder"] / item["filename"]
    print(path)
    temp = CACHE / "reference.tmp"
    shutil.copyfile(path, temp)
    temp.replace(CACHE / "reference.mp4")
    state.unlink()


if __name__ == "__main__":
    reference()
