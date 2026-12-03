"""ai-portrait: how the machine builds its picture of your face, step by step.

Once it finds your face it plays, in order:

  1. filters: every filter in MediaPipe's face landmark network, in order, from
     the first layer (edges, textures) to the last (a few abstract pixels), each
     shown as the square the network sees, laid over your face
  2. faces: strangers' faces from a face dataset (faces/, made by
     collect_faces.py) flash by with the face mesh over them: 10 looking
     straight, 10 up, 10 down, then left, left up, left down, right, right up,
     right down (the same order as human-portrait)
  3. boxes: the face and each feature it locates get a box and a label, one at
     a time
  4. mesh: the face mesh fills in from the edge of your face to the middle, one
     ring of triangles at a time, each triangle the average of the camera under it
  5. the final portrait: the MediaPipe lines with your painted thickness edits,
     in chalk; this stays

If your face leaves the frame, it starts over.

Usage:  python main.py
Keys:   R start over, H hide/show the camera, L stage labels on/off,
        F fullscreen, Q / Esc quit.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PORTRAIT = os.path.dirname(HERE)
sys.path.insert(0, PORTRAIT)


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grid = _load("portrait_grid", os.path.join(PORTRAIT, "main.py"))  # portrait/main.py: shared drawing code
feature_maps = grid.feature_maps
lines = grid.lines

# Every (layer, filter) in order: 16 + 32 + 64 + 128 + 128 = 368.
ALL_FILTERS = [(lv, f) for lv, (_, _, n) in enumerate(feature_maps.LEVELS) for f in range(n)]
FILTER_SECONDS = 0.08  # per filter: about 30 s for all of them
FACES_DIR = os.path.join(HERE, "faces")
FACE_SECONDS = 0.15  # each stranger's face is shown this long (90 faces: about 14 s)
BOX_SECONDS = 0.35  # one more box every this many seconds
N_BOXES = 1 + len(grid.FEATURES)  # the face, then each feature
RING_SECONDS = grid.RING_SECONDS  # one more ring of mesh triangles every this many seconds
HOLD_SECONDS = 1.5  # each finished stage stays this long before the next
LOST_SECONDS = 0.5  # face out of frame this long = start over

# When each stage ends, in seconds from when the face was found.
FILTERS_END = len(ALL_FILTERS) * FILTER_SECONDS


def load_faces() -> list[tuple[str, np.ndarray]]:
    """(direction, image): every face in faces/, in order, black and white with the mesh drawn on."""
    path = os.path.join(FACES_DIR, "faces.json")
    if not os.path.exists(path):
        raise SystemExit(f"No {path}; run collect_faces.py first")
    index = json.load(open(path))
    out = []
    for direction in index["directions"]:
        for e in index["faces"][direction]:
            img = grid.to_grey(cv2.imread(os.path.join(FACES_DIR, e["file"])))
            pts = np.asarray(e["landmarks"], np.float32)
            ink = np.zeros(img.shape[:2], np.uint8)
            cv2.polylines(ink, list(np.round(pts[grid.MESH]).astype(np.int32)), False, 255, 1, cv2.LINE_AA)
            lines.composite(img, ink.astype(np.float32) / 255.0)
            out.append((direction, img))
    return out


FACES = load_faces()
FACES_END = FILTERS_END + len(FACES) * FACE_SECONDS
BOXES_END = FACES_END + N_BOXES * BOX_SECONDS + HOLD_SECONDS
MESH_END = BOXES_END + grid.N_RINGS * RING_SECONDS + HOLD_SECONDS

CAMERA_INDEX = 4  # which camera to use (0 = the first)
WINDOW = "ai portrait"


class Machine:
    def __init__(self) -> None:
        self.tracker = grid.Tracker()
        self.vision = feature_maps.FeatureMaps()
        self.profiles = grid.widths.load_profiles()
        self.chalk = None
        self.show_camera, self.show_labels = True, False
        self.start = None  # when the face was found (None = no face yet)
        self.lost_at = None

    def on_key(self, key: int, now: float) -> None:
        if key == ord("r"):
            self.start = None

    def render(self, frame: np.ndarray, found, now: float) -> np.ndarray:
        h, w = frame.shape[:2]
        grey = grid.to_grey(frame)
        img = grey.copy() if self.show_camera else np.zeros_like(frame)
        face = self.tracker.update(found)
        if face is None:
            if self.lost_at is None:
                self.lost_at = now
            if now - self.lost_at >= LOST_SECONDS:
                self.start = None
            return img
        self.lost_at = None
        if self.start is None:
            self.start = now
        lm, pose = face
        pts = lm.astype(np.float32)
        yaw = float(pose[0])
        t = now - self.start

        if t < FILTERS_END:
            # 1. Every filter, in order. The network runs on the unmirrored
            # image, like MediaPipe; view() mirrors it back.
            level, filt = ALL_FILTERS[int(t / FILTER_SECONDS)]
            lm_raw = lm.copy()
            lm_raw[:, 0] = w - lm_raw[:, 0]
            self.vision.run(cv2.flip(frame, 1), lm_raw)
            img = self.vision.view(level, filt, (w, h), background=img)
            fh, fw, n = feature_maps.LEVELS[level]
            caption = f"layer {level + 1}/{len(feature_maps.LEVELS)}  filter {filt + 1} of {n}, {fw}x{fh} px"
        elif t < FACES_END:
            # 2. Strangers' faces, with the mesh, in rapid succession.
            direction, shot = FACES[int((t - FILTERS_END) / FACE_SECONDS)]
            img = shot if shot.shape[:2] == (h, w) else cv2.resize(shot, (w, h))
            img = img.copy()
            caption = f"looking {direction}"
        elif t < BOXES_END:
            # 3. Boxes and labels, one at a time.
            grid.detections(img, lm, pose, count=int((t - FACES_END) / BOX_SECONDS) + 1)
            caption = "what it finds"
        elif t < MESH_END:
            # 4. The mesh fills in from the edge of the face to the middle.
            ring = int((t - BOXES_END) / RING_SECONDS)
            grid.mesh_view(img, grey[..., 0], pts, lines.build_strokes(pts, yaw), yaw,
                           min(1.0, ring / (grid.N_RINGS - 1)))
            caption = "mesh"
        else:
            # 5. The final portrait: the edited lines in chalk.
            edited = np.zeros((h, w), np.uint8)
            lines.draw_lines(edited, pts, lines.build_strokes(pts, yaw), self.profiles, yaw)
            if self.chalk is None or self.chalk.size != (h, w):
                self.chalk = lines.Chalk(h, w)
            self.chalk.apply(img, edited, now)
            caption = "portrait"

        if self.show_labels:
            grid.label(img, caption)
        return img


if __name__ == "__main__":
    def run() -> None:
        grid.log("loading the network and the faces ...")
        app = Machine()
        grid.camera_loop(app, WINDOW, (grid.CAMERA_SIZE[0], grid.CAMERA_SIZE[1]), CAMERA_INDEX)

    grid.run_main(run, "ai portrait")
