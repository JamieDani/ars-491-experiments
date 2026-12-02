"""Stitch the drawing timelapses into the two videos human-portrait plays.

  portraits_timelapse.mp4  from portraits/ (the portrait breakdowns), in file name
                           order: the first SKIP_SECONDS of each dropped, joined,
                           and sped up / slowed down to last about 20 s.
  timelapse.mp4            from videos/ (the mask parts), in the order the parts
                           are listed in mask_parts/parts.py: the first
                           SKIP_SECONDS of each dropped, then the middle half of
                           the rest cut out (for a 30 s video that keeps the
                           first and last 7.5 s, cutting the middle 15 s),
                           joined, and sped up to last about 40 s.

Both are made black and white.

Usage: python make_timelapse.py      (needs ffmpeg)
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mask_parts"))
from parts import PARTS  # noqa: E402

SKIP_SECONDS = 3.0  # dropped from the start of every video
FPS = 30
VIDEO_EXT = (".mp4", ".mov", ".m4v")

# out file: (folder, keep the middle? (CUT_START, CUT_END) or None, target seconds, frame size)
JOBS = {
    "portraits_timelapse.mp4": ("portraits", None, 20.0, (1280, 720)),
    "timelapse.mp4": ("videos", (0.25, 0.75), 40.0, (1328, 1080)),
}


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def videos(folder: str) -> list[str]:
    """The folder's videos: mask part names in PARTS order, everything else by file name."""
    path = os.path.join(HERE, folder)
    files = sorted(f for f in os.listdir(path) if f.lower().endswith(VIDEO_EXT))
    order = {p: i for i, p in enumerate(PARTS)}
    part_of = lambda f: os.path.splitext(f)[0].split(" ")[0]
    return [os.path.join(path, f) for f in sorted(files, key=lambda f: (order.get(part_of(f), len(order)), f))]


def build(out_name: str, folder: str, cut, target: float, size: tuple[int, int]) -> None:
    paths = videos(folder)
    if not paths:
        print(f"{out_name}: no videos in {folder}/, skipped")
        return
    w, h = size
    inputs, chains, labels, kept = [], [], [], 0.0
    for i, path in enumerate(paths):
        d = duration(path)
        skip = min(SKIP_SECONDS, d)
        rest = d - skip
        if cut:  # keep the start and end of the rest, cut the middle
            pieces = [(skip, skip + cut[0] * rest), (skip + cut[1] * rest, d)]
        else:
            pieces = [(skip, d)]
        inputs += ["-i", path]
        for j, (s, e) in enumerate(pieces):
            chains.append(f"[{i}:v]trim={s:.3f}:{e:.3f},setpts=PTS-STARTPTS,"
                          f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                          f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={FPS}[v{i}_{j}]")
            labels.append(f"[v{i}_{j}]")
        k = sum(e - s for s, e in pieces)
        kept += k
        print(f"  {os.path.basename(path):28s} {d:5.1f} s -> keep {k:5.1f} s")
    speed = kept / target  # > 1 speeds up, < 1 slows down
    graph = ";".join(chains) + f";{''.join(labels)}concat=n={len(labels)}:v=1:a=0[cat];" \
                               f"[cat]setpts=PTS/{speed:.5f},fps={FPS},hue=s=0[out]"
    out = os.path.join(HERE, out_name)
    subprocess.run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-an", out], check=True)
    print(f"{out_name}: {len(paths)} videos, {kept:.1f} s kept, {speed:.2f}x speed -> {duration(out):.1f} s")


def main() -> None:
    for out_name, job in JOBS.items():
        build(out_name, *job)


if __name__ == "__main__":
    main()
