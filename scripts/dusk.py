"""Queue five-second tests from the editable Dusk workflow on local ComfyUI."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

SERVER = "http://127.0.0.1:8188"
WORKFLOW = Path(".dusk/ComfyUI/user/default/workflows/dusk.json")
MEADOW = (
    "A continuous low forward tracking shot through dark reeds at blue hour. "
    "Seed heads brush past the lens on both sides. The camera gently rises above "
    "the reeds and reveals a rolling water meadow. Pools of lavender light give "
    "way to dry furrows and a few patches of melting snow. A distant tree line "
    "and a small pale moon stay steady. Soft indigo light, fixed focal length."
)
# ComfyUI stores widgets by position in the visual file and by name in the API.
# The seed control and upload button are UI-only.
WIDGETS = {
    "UNETLoader": "unet_name weight_dtype",
    "CLIPLoader": "clip_name type device",
    "VAELoader": "vae_name",
    "LoadImage": "image _",
    "ImageCropV2": "crop_region",
    "CLIPTextEncode": "text",
    "ModelSamplingSD3": "shift",
    "KSampler": "seed _ steps cfg sampler_name scheduler denoise",
    "Wan22ImageToVideoLatent": "width height length batch_size",
    "VAEDecode": "",
    "ImageFromBatch": "batch_index length",
    "CreateVideo": "fps bit_depth color_space chroma_subsampling codec",
    "SaveVideo": "filename_prefix format format.codec format.codec.encoding codec",
}


def install(target, template, configure):
    if target.exists():
        return json.loads(target.read_text())
    graph = json.loads(Path(__file__).with_name(template).read_text())
    graph["id"] = str(uuid4())
    configure({node["id"]: node for node in graph["nodes"]})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph, indent=2))
    return graph


def api_prompt(workflow):
    links = {key: [str(src), slot] for key, src, slot, *_ in workflow["links"]}
    prompt = {}
    for node in workflow["nodes"]:
        kind = node["type"]
        if kind in ("MarkdownNote", "Note"):
            continue
        if kind not in WIDGETS or node["mode"] != 0:
            raise ValueError(
                f"Run workflows with custom or bypassed nodes in the UI ({kind})"
            )
        names = WIDGETS[kind].split()
        values = node.get("widgets_values", [])
        if len(values) > len(names):
            raise ValueError(f"Unsupported widget layout for {kind}. Run in the UI.")
        inputs = {k: v for k, v in zip(names, values) if k != "_"}
        for port in node["inputs"]:
            if port["link"] is not None:
                inputs[port["name"]] = links[port["link"]]
        prompt[str(node["id"])] = {"class_type": kind, "inputs": inputs}
    return prompt


def prepare(args, shot):
    graph = json.loads(args.workflow.read_text())
    nodes = {node["id"]: node for node in graph["nodes"]}
    if shot == "meadow" or args.prompt:
        nodes[6]["widgets_values"][0] = args.prompt or MEADOW
    if args.seed is not None:
        nodes[3]["widgets_values"][:2] = [args.seed, "fixed"]
    nodes[58]["widgets_values"][0] = f"tests/{shot}"
    prompt = api_prompt(graph)
    batch = prompt["60"]["inputs"]
    length = prompt["55"]["inputs"]["length"]
    if (
        batch["length"] != 120
        or prompt["57"]["inputs"]["fps"] != 24
        or not 0 <= batch["batch_index"] <= length - 120
    ):
        raise ValueError("Expected 120 output frames at 24 fps")
    return {"prompt": prompt, "extra_data": {"extra_pnginfo": {"workflow": graph}}}


def queue(payload):
    request = Request(
        f"{SERVER}/prompt",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=30) as r:
            return json.load(r)["prompt_id"]
    except HTTPError as error:
        raise SystemExit(error.read().decode()) from error
    except URLError as error:
        raise SystemExit(f"Start bash scripts/dusk.sh first. {error.reason}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", choices=["reeds", "meadow", "both"])
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--prompt", help="Replace the positive prompt for a single shot"
    )
    parser.add_argument("--workflow", type=Path, default=WORKFLOW)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prompt and args.shot == "both":
        parser.error("Use one shot with --prompt")
    if not args.workflow.exists():
        parser.error(
            "Start bash scripts/dusk.sh or specify --workflow scripts/dusk.json"
        )
    for shot in ["reeds", "meadow"] if args.shot == "both" else [args.shot]:
        payload = prepare(args, shot)
        if args.dry_run:
            print(json.dumps(payload["prompt"], indent=2))
        else:
            print(f"{shot} queued at {SERVER}/history/{queue(payload)}")


if __name__ == "__main__":
    main()
