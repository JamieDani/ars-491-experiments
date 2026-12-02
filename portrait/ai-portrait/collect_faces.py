"""Pick faces from a face photo dataset for ai-portrait's run of strangers' faces.
Used with AFLW2000-3D (kaggle.com/datasets/mohamedadlyi/aflw2000-3d), whose faces
are turned far enough; any folder of face photos works.

Runs MediaPipe on every photo, sorts the faces into the same nine directions as
human-portrait (straight, up, down, left, left up, ...) by head angle, and keeps
PER_DIRECTION faces for each: the ones closest to that direction. Angles are
measured from the dataset's typical face (its median yaw / pitch: posed photos
read about 9 degrees "down" to MediaPipe), and photos are also used mirrored (a
face turned right, flipped, is a face turned left), since few look up and to the
side. Each is saved
mirrored (like the camera), cropped around the face to the camera's shape, with
its landmarks:

    faces/<NN>_<direction>/<k>.jpg
    faces/faces.json        directions in order, and per face: file, yaw, pitch, landmarks

Usage: python collect_faces.py DATASET_DIR
  DATASET_DIR: the unzipped dataset (e.g. the AFLW2000 folder). Head angles are
  cached in DATASET_DIR/poses.json, so a rerun only redoes the picking.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mask_parts"))
import mask  # noqa: E402

OUT_DIR = os.path.join(HERE, "faces")
PER_DIRECTION = 10
# Same order and angles as human-portrait. (name, yaw, pitch): yaw + = their right, pitch + = up.
DIRECTIONS = [
    ("straight", 0, 0), ("up", 0, 20), ("down", 0, -20),
    ("left", -30, 0), ("left up", -30, 20), ("left down", -30, -20),
    ("right", 30, 0), ("right up", 30, 20), ("right down", 30, -20),
]
# A face counts for a direction if each angle is on the right side of these:
# turned = at least TURNED degrees that way, level = within LEVEL of 0.
TURNED = (12, 8)  # yaw, pitch
LEVEL = (6, 5)
OUT_SIZE = (1280, 720)  # the camera's size
FACE_HEIGHT = 0.62  # face height as a fraction of OUT_SIZE's height
MIN_FACE = 100  # pixels, forehead to chin: skip tiny faces


def scan(dataset: str) -> dict:
    cache = os.path.join(dataset, "poses.json")
    poses = json.load(open(cache)) if os.path.exists(cache) else {}
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(dataset) for f in fs
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    todo = [f for f in files if os.path.relpath(f, dataset) not in poses]
    if todo:
        print(f"finding faces in {len(todo)} photos ...")
        with mask.make_landmarker(video=False) as lmk:
            for i, path in enumerate(todo):
                img = cv2.imread(path)
                rec = None
                if img is not None and img.ndim == 3:
                    found = mask.detect(lmk, img, None)  # landmarks come back mirrored
                    if found is not None:
                        lm, (yaw, pitch, roll) = found
                        rec = {"yaw": yaw, "pitch": pitch, "roll": roll, "size": img.shape[1::-1],
                               "landmarks": np.round(lm, 2).tolist()}
                poses[os.path.relpath(path, dataset)] = rec
                if (i + 1) % 250 == 0:
                    print(f"  {i + 1}/{len(todo)}")
                    json.dump(poses, open(cache, "w"))
        json.dump(poses, open(cache, "w"))
    return poses


def fits(value: float, target: float, axis: int) -> bool:
    return abs(value) <= LEVEL[axis] if target == 0 else value * np.sign(target) >= TURNED[axis]


def crop(img: np.ndarray, lm: np.ndarray, flipped: bool) -> tuple[np.ndarray, np.ndarray]:
    """Mirror (like the camera; lm is already mirrored), then cut an OUT_SIZE frame
    around the face; returns it and the landmarks in it. flipped: use the photo
    unmirrored instead (the face turned the other way)."""
    if flipped:
        lm = lm.copy()
        lm[:, 0] = img.shape[1] - lm[:, 0]
    else:
        img = cv2.flip(img, 1)
    w, h = OUT_SIZE
    face_h = np.linalg.norm(lm[10] - lm[152])
    k = FACE_HEIGHT * h / face_h
    center = (lm[:468].min(0) + lm[:468].max(0)) / 2
    m = np.array([[k, 0, w / 2 - k * center[0]], [0, k, h / 2 - k * center[1]]])
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, lm @ m[:, :2].T + m[:, 2]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    dataset = sys.argv[1]
    poses = scan(dataset)
    faces = {k: v for k, v in poses.items() if v and np.linalg.norm(np.subtract(v["landmarks"][10], v["landmarks"][152])) >= MIN_FACE}
    print(f"{len(poses)} photos, {len(faces)} usable faces")
    off_yaw = float(np.median([v["yaw"] for v in faces.values()]))
    off_pitch = float(np.median([v["pitch"] for v in faces.values()]))
    print(f"typical face: yaw {off_yaw:+.1f}, pitch {off_pitch:+.1f} (angles measured from this)")
    # Every face, and every face mirrored: (key, flipped, yaw, pitch)
    pool = [(k, f, (v["yaw"] - off_yaw) * (-1 if f else 1), v["pitch"] - off_pitch)
            for k, v in faces.items() for f in (False, True)]

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    index = {"source": os.path.basename(os.path.normpath(dataset)),
             "directions": [], "faces": {}}
    used = set()
    for n, (name, yaw, pitch) in enumerate(DIRECTIONS, start=1):
        cands = [c for c in pool if fits(c[2], yaw, 0) and fits(c[3], pitch, 1)]
        # Closest to the direction's angle first (the most clearly turned that way);
        # unflipped before flipped when equal. Each photo is used once.
        cands.sort(key=lambda c: (np.hypot(c[2] - yaw, c[3] - pitch), c[1]))
        picked = []
        for c in cands:
            if c[0] not in used and len(picked) < PER_DIRECTION:
                picked.append(c)
                used.add(c[0])
        folder = f"{n:02d}_{name.replace(' ', '_')}"
        os.makedirs(os.path.join(OUT_DIR, folder))
        entries = []
        for i, (key, flipped, fyaw, fpitch) in enumerate(picked):
            img = cv2.imread(os.path.join(dataset, key))
            out, lm = crop(img, np.asarray(faces[key]["landmarks"]), flipped)
            file = f"{folder}/{i + 1:02d}.jpg"
            cv2.imwrite(os.path.join(OUT_DIR, file), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            entries.append({"file": file, "from": key, "flipped": flipped, "yaw": round(fyaw, 1),
                            "pitch": round(fpitch, 1), "landmarks": np.round(lm, 2).tolist()})
        index["directions"].append(name)
        index["faces"][name] = entries
        angles = ", ".join(f"{e['yaw']:+.0f}/{e['pitch']:+.0f}" for e in entries)
        flips = sum(e["flipped"] for e in entries)
        print(f"  {name:11s} {len(cands):4d} candidates, kept {len(picked)} ({flips} mirrored)  (yaw/pitch: {angles})")
    json.dump(index, open(os.path.join(OUT_DIR, "faces.json"), "w"))
    print(f"saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
