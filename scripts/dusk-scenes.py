"""Queue Dusk's landscape shots, or use walk for just the two tracking shots."""

import argparse
import json
from uuid import uuid4

from dusk import WORKFLOW, api_prompt, queue

SCENES = {
    "grass": (
        "A gust bends the sunlit meadow in a wave from left to right. Clumps of tall "
        "blue and straw-yellow grass lean together, pause, then lift at different speeds. "
        "A second softer gust catches only the tips. The distant tree line is steady. "
        "Slow pink clouds above rolling hills. Locked camera, empty landscape, "
        "hand-painted gouache with long broken strokes of dry pigment."
    ),
    "rainbow": (
        "A rolling bank of blue fog races from the left cliff across the green "
        "hillside. A broad shaft of golden sunlight breaks through the moving mist and "
        "travels from left to right, illuminating the little cottages then the grass in "
        "a moving pool of light. Wind drives pale wisps of fog across the hillside. The "
        "soft rainbow shines above the mist. Time lapse of moving weather, luminous "
        "pastel landscape, deep violet water rippling in the foreground."
    ),
    "surf": (
        "A single translucent turquoise ocean swell rises close to the lens. The crest "
        "curls over in slow motion and breaks toward us, scattering tiny white droplets. "
        "Silky foam spreads across the foreground as the camera glides into the wave. "
        "Luminous mint, deep marine blue and lavender oil paint, textured painterly "
        "brushwork throughout. The frame is filled entirely by moving water."
    ),
    "river": (
        "Accelerated time lapse of clouds pouring across a mountain valley. Large low "
        "white clouds stream rapidly from the right over the dark ridges, billowing, "
        "curling and continually changing shape in the wind. Their shadows race across "
        "the valley floor. A winding golden river gleams through gaps in the moving "
        "clouds. The lake reflects the sun. Aerial view, deep blue mountains, silver "
        "haze, warm light. One continuous shot."
    ),
}


WALK = {
    "grass": (
        "Continuous forward dolly through an empty rolling meadow, from the very "
        "first frame. The camera travels steadily forward at eye level, flowing "
        "through tall grass toward the distant hills. Near grasses pass quickly "
        "below the frame. Trees recede to the right. The horizon stays level. "
        "Natural parallax, a subtle rise and fall in the camera path. Only grass, "
        "trees and sky. Soft realistic outdoor lighting, diffused evening sun, "
        "delicate warm highlights and cool shadows under the grass."
    ),
    "rainbow": (
        "Continuous forward tracking shot across the water toward the sunny "
        "hillside. The camera advances low and straight ahead, crossing the "
        "water’s edge and moving over green grass. The small cottages beneath "
        "the rainbow grow larger and clearer throughout the shot. Nearby ripples "
        "flow down out of view. Natural depth and parallax. Luminous painted "
        "landscape in soft realistic outdoor light after rain. Diffuse light "
        "through thinning cloud, cool soft shadows, constant gentle exposure."
    ),
}


def walking(scene):
    graph = workflow(scene)
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes[6]["widgets_values"][0] = WALK[scene]
    nodes[7]["widgets_values"][0] = (
        "static camera, stationary viewpoint, flat zoom, optical zoom, pan, drone, "
        "timelapse, windstorm, harsh spotlight, light beam, artificial gloss, "
        "flicker, jump cut, legs, shoes, people, animals, vehicles, letters, watermark"
    )
    nodes[3]["widgets_values"][:2] = [4219 if scene == "grass" else 8194, "fixed"]
    nodes[58]["widgets_values"][0] = f"walk/{scene}"
    graph["id"] = str(uuid4())
    return graph


def frame_grass(graph):
    # The left 656 pixels of the 736 × 414 painting fit the film without the lettering.
    nodes = {node["id"]: node for node in graph["nodes"]}
    nodes[56]["pos"] = [-370, 540]
    link = next(edge for edge in graph["links"] if edge[1:4] == [56, 0, 55])
    graph["last_node_id"] += 1
    graph["last_link_id"] += 1
    node, edge = graph["last_node_id"], graph["last_link_id"]
    link[1] = node
    nodes[56]["outputs"][0]["links"] = [edge]
    graph["links"].append([edge, 56, 0, node, 0, "IMAGE"])
    graph["nodes"].append(
        {
            "id": node,
            "type": "ImageCropV2",
            "mode": 0,
            "order": 4,
            "pos": [0, 540],
            "size": [320, 330],
            "flags": {},
            "inputs": [{"name": "image", "type": "IMAGE", "link": edge}],
            "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [link[0]]}],
            "properties": {"Node name for S&R": "ImageCropV2"},
            "widgets_values": [{"x": 0, "y": 2, "width": 656, "height": 410}],
        }
    )


def workflow(scene):
    path = WORKFLOW.with_name(f"dusk-{scene}.json")
    if not path.exists():
        graph = json.loads(WORKFLOW.read_text())
        nodes = {node["id"]: node for node in graph["nodes"]}
        nodes[56]["widgets_values"][0] = f"dusk-{scene}.png"
        nodes[6]["widgets_values"][0] = SCENES[scene]
        nodes[7]["widgets_values"][0] = (
            "frozen image, flat zoom, jump cut, camera shake, flicker, oversaturation, "
            "color blocks, people, vehicles, subtitles, letters, watermark"
        )
        if scene in ("rainbow", "river"):
            nodes[3]["widgets_values"][0] = 728 if scene == "rainbow" else 953
            nodes[7]["widgets_values"][0] += ", static clouds, still sky, frozen fog"
        if scene == "grass":
            frame_grass(graph)
            nodes[3]["widgets_values"][0] = 842
            nodes[7]["widgets_values"][0] += (
                ", airplane, aircraft, wings, buildings, machinery"
            )
        nodes[55]["widgets_values"] = [1024, 640, 81, 1]
        nodes[60]["widgets_values"] = [0, 80]
        nodes[58]["widgets_values"][0] = f"scenes/{scene}"
        nodes[59]["widgets_values"][0] = (
            f"## Dusk · {scene}\n\n72 frames for the shot plus eight for dissolves."
        )
        graph["id"] = str(uuid4())
        path.write_text(json.dumps(graph, indent=2))
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene", nargs="?", choices=[*SCENES, "all", "walk"], default="all"
    )
    args = parser.parse_args()
    scenes = {"all": SCENES, "walk": WALK}.get(args.scene, [args.scene])
    for scene in scenes:
        graph = walking(scene) if args.scene == "walk" else workflow(scene)
        payload = {
            "prompt": api_prompt(graph),
            "extra_data": {"extra_pnginfo": {"workflow": graph}},
        }
        print(scene, queue(payload))


if __name__ == "__main__":
    main()
