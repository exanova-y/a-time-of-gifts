# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "av",
#     "imageio-ffmpeg",
#     "numba",
#     "numpy",
#     "opencv-python-headless",
# ]
# ///


"""Cut the Dusk sequence to the recorded piano or a three-second pulse."""

import argparse
import subprocess
from pathlib import Path

import av
from dusk_motion import BEAT, FOCUS, FPS, HEIGHT, WIDTH, render, shot
from imageio_ffmpeg import get_ffmpeg_exe

SCENES = tuple(FOCUS)
SHOT_NAMES = (
    "moonlit-reeds",
    "painted-meadow",
    "rainbow-hillside",
    "breaking-wave",
    "mountain-valley",
)
EXAMPLES = Path("examples")
VEO = {
    "grass": EXAMPLES / "21-dusk-veo-alpine-run.mp4",
    "rainbow": EXAMPLES / "24-dusk-veo-rainbow-mist.mp4",
}
FFMPEG = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
ENCODE = [
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-map_metadata",
    "-1",
    "-movflags",
    "+faststart",
]


def video_path(folder, filename):
    """Keep existing example numbers stable when a cut is rendered again."""
    if folder.resolve() != EXAMPLES.resolve():
        return folder / filename
    highest = 0
    for path in folder.glob("[0-9]*-*.mp4"):
        prefix, _, name = path.name.partition("-")
        if not prefix.isdigit():
            continue
        if name == filename:
            return path
        highest = max(highest, int(prefix))
    return folder / f"{highest + 1:02}-{filename}"


def sources(folder, cut=None):
    paths = [EXAMPLES / "02-dusk-meadow.mp4"]
    for name in SCENES[1:]:
        if cut == "veo" and name in VEO:
            paths.append(VEO[name])
            continue
        source = (
            folder.with_name("walk")
            if cut == "walk" and name in ("grass", "rainbow")
            else folder
        )
        latest = max(
            source.glob(f"{name}_*.mp4"), key=lambda p: p.stat().st_mtime, default=None
        )
        if not latest:
            raise SystemExit(
                f"Waiting for {name} in {source}. Check the ComfyUI queue."
            )
        paths.append(latest)
    for path in paths:
        frames = 120 if path == paths[0] or path in VEO.values() else 80
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.frames != frames or stream.average_rate != FPS:
                raise SystemExit(f"Expected {frames} frames at {FPS} fps in {path}")
    return paths


def encode(frames, output, crf=17):
    raw = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    command = [*FFMPEG, *raw, *ENCODE, "-crf", str(crf), str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame)
    if encoder.returncode:
        raise SystemExit("Sequence encoding failed")


def singles(paths, folder):
    folder.mkdir(parents=True, exist_ok=True)
    shots = zip(SCENES, paths, SHOT_NAMES, strict=True)
    for index, (name, path, label) in enumerate(shots, 1):
        frames = (shot(name, path, t) for t in range(BEAT))
        encode(frames, folder / f"{index:02}-{label}.mp4")


def soundtrack(video, output, start):
    with av.open(str(video)) as source:
        stream = source.streams.video[0]
        duration = float(stream.duration * stream.time_base)
    subprocess.run(
        [
            *FFMPEG,
            "-i",
            str(video),
            "-ss",
            str(start),
            "-i",
            "src/assets/ambient.mp3",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-t",
            str(duration),
            "-c:v",
            "copy",
            "-af",
            f"afade=t=in:d=0.15,afade=t=out:st={duration - 1.2}:d=1.2",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )


def gpu_options(description):
    parser = argparse.ArgumentParser(description=description)
    cuts = ["quick", "slow", "extended", "fine", "field", "walk", "veo", "oil"]
    cuts.extend(["camera", "reverse", "glaze"])
    parser.add_argument("--cut", choices=cuts, default="quick")
    parser.add_argument("--out", type=Path, default=EXAMPLES)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=Path(".dusk/output/scenes"))
    parser.add_argument("--out", type=Path, default=EXAMPLES)
    parser.add_argument(
        "--start", type=float, help="Music cue in seconds for fixed-length cuts"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--impressionist",
        action="store_true",
        help="Continuously repaint all five shots",
    )
    modes.add_argument(
        "--cycles",
        choices=(1, 2),
        type=int,
        help="Piano cycles per impressionist scene",
    )
    for cut, description in (
        ("extended", "Double the rainbow and valley in the slow cut"),
        ("fine", "Extend the second shot (meadow) and use finer rainbow strokes"),
        ("faster", "Shorten video 25 around the full-length wave"),
    ):
        modes.add_argument(
            f"--{cut}", action="store_const", dest="cut", const=cut, help=description
        )
    args = parser.parse_args()
    if (args.cycles or args.cut) and args.start is not None:
        parser.error("The measured cycle timings use a fixed music cue.")
    if args.start is None:
        args.start = 106.3
    return args


def faster_cut(folder):
    from dusk_retime import faster
    from dusk_score import CUE

    silent = Path(".dusk/dusk-veo-faster-silent.mp4")
    silent.parent.mkdir(exist_ok=True)
    faster(EXAMPLES / "25-dusk-gpu-veo.mp4", silent)
    output = video_path(folder, "dusk-veo-faster.mp4")
    soundtrack(silent, output, CUE)
    print(output)


def main():
    args = options()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cut == "faster":
        return faster_cut(args.out)
    paths = sources(args.scenes)
    if args.cycles or args.cut:
        from dusk_paint import impressionist
        from dusk_score import CUE, musical_cut

        name = args.cut or {1: "quick", 2: "slow"}[args.cycles]
        stem = f"dusk-ostinato-{name}"
        video = video_path(args.out, f"{stem}-silent.mp4")
        frames = musical_cut(paths, name)
        encode(impressionist(frames), video, crf=22)
        soundtrack(video, video_path(args.out, f"{stem}.mp4"), CUE)
        return
    if args.impressionist:
        from dusk_paint import impressionist, landscapes

        video = video_path(args.out, "dusk-impressionist-silent.mp4")
        encode(impressionist(landscapes(paths)), video, crf=22)
        soundtrack(video, video_path(args.out, "dusk-impressionist.mp4"), args.start)
        return
    video = video_path(args.out, "dusk-sequence.mp4")
    encode(render(paths), video)
    soundtrack(video, video_path(args.out, "dusk-ostinato.mp4"), args.start)
    singles(paths, args.out / "dusk-shots")
    print(f"Saved the sequence, music preview and individual shots in {args.out}")


if __name__ == "__main__":
    main()
