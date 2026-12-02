"""The face parts that get hand-drawn separately, and where the photos are.

Each part is drawn on its own so that, when the mask is put on a live face,
every part can be moved / scaled to its own landmarks instead of stretching
one drawing over the whole face.

"right" / "left" are the person's own right / left. The photos are mirrored
(like a mirror), so the person's left is also the left of the image.

landmarks: MediaPipe face mesh indices the part covers. They set the crop on
each sheet and are what the part gets lined up to later.
mirror: the part whose drawings are flipped to make this part's drawings for
the head turned the other way (the photos only turn right).
photos: which set of face_angles photos the sheet uses ("neutral" if not given).
base / state: for eye and mouth states. A part with base "eye_right" is another
drawing of the right eye, used instead of it when the live eye is closer to
this state (judged by comparing how open it is with the photos).
"""

from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO_DIR = os.path.join(HERE, "..", "face_angles", "photos")
PARTS_DIR = os.path.join(HERE, "parts")

PARTS: dict[str, dict] = {
    "eyebrow_right": {
        "landmarks": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 193],  # 193: where the inner edge meets the nose
        "mirror": "eyebrow_left",
        "draw": "right eyebrow, including its inner edge running down to the nose bridge",
    },
    "eyebrow_left": {
        "landmarks": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276, 417],
        "mirror": "eyebrow_right",
        "draw": "left eyebrow, including its inner edge running down to the nose bridge",
    },
    "eye_right": {
        "landmarks": [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        "mirror": "eye_left",
        "draw": "right eye (upper lid line)",
    },
    "eye_left": {
        "landmarks": [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249],
        "mirror": "eye_right",
        "draw": "left eye (upper lid line)",
    },
    "cheekbone_right": {
        "landmarks": [127, 116, 123, 117, 118, 119, 120, 121, 47],
        "mirror": "cheekbone_left",
        "draw": "right cheekbone: temple -> cheekbone -> toward the nose, stopping under the tear duct",
    },
    "cheekbone_left": {
        "landmarks": [356, 345, 352, 346, 347, 348, 349, 350, 277],
        "mirror": "cheekbone_right",
        "draw": "left cheekbone: temple -> cheekbone -> toward the nose, stopping under the tear duct",
    },
    "nose": {
        "landmarks": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 64, 294, 48, 278, 49, 279],
        "mirror": "nose",
        "draw": "nose: tip circle and the < > on each nostril wing",
    },
    "lips": {
        "landmarks": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
        "mirror": "lips",
        "draw": "lips: upper border, cupid's bow, tubercle V, lower border, upper lip fill lines",
    },
    "jaw_right": {
        "landmarks": [93, 132, 58, 172, 136, 150, 149, 176, 148],
        "mirror": "jaw_left",
        "draw": "right jaw: below the ear -> jaw corner -> chin corner",
    },
    "jaw_left": {
        "landmarks": [323, 361, 288, 397, 365, 379, 378, 400, 377],
        "mirror": "jaw_right",
        "draw": "left jaw: below the ear -> jaw corner -> chin corner",
    },
    "chin": {
        "landmarks": [148, 176, 149, 150, 152, 377, 400, 378, 379, 175, 199],
        "mirror": "chin",
        "draw": "chin: the flat line along the bottom of the chin",
    },
}

# Eye and mouth states. The face_angles expression photos pair them up: the
# "eyes-half_mouth-half" photos give the half states, "eyes-closed_mouth-wide"
# the closed / open ones. The neutral parts above are eyes open, mouth closed.
LIP_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
HALF, CLOSED = "eyes-half_mouth-half", "eyes-closed_mouth-wide"
for _side in ("right", "left"):
    _other = "left" if _side == "right" else "right"
    _eye = PARTS[f"eye_{_side}"]["landmarks"]
    PARTS[f"eye_{_side}_half"] = {
        "landmarks": _eye, "mirror": f"eye_{_other}_half", "photos": HALF,
        "base": f"eye_{_side}", "state": "half",
        "draw": f"{_side} eye, HALF CLOSED (upper lid line)",
    }
    PARTS[f"eye_{_side}_closed"] = {
        "landmarks": _eye, "mirror": f"eye_{_other}_closed", "photos": CLOSED,
        "base": f"eye_{_side}", "state": "closed",
        "draw": f"{_side} eye, CLOSED (lid line)",
    }
PARTS["lips_half"] = {
    "landmarks": PARTS["lips"]["landmarks"] + LIP_INNER, "mirror": "lips_half", "photos": HALF,
    "base": "lips", "state": "half",
    "draw": "lips, mouth HALF OPEN: outer border plus the inner lip edge",
}
PARTS["lips_open"] = {
    "landmarks": PARTS["lips"]["landmarks"] + LIP_INNER, "mirror": "lips_open", "photos": CLOSED,
    "base": "lips", "state": "open",
    "draw": "lips, mouth WIDE OPEN: outer border plus the inner lip edge",
}

# Sheet grid: rows top -> bottom, columns left -> right. Matches the head:
# looking up is the top row, turning further right is further right.
ROWS = [20, 0, -20]  # pitch
COLS = [0, 15, 30, 45]  # yaw (turned to the person's right)

FACE_TOP, FACE_BOTTOM = 10, 152  # for padding relative to face size


def angle_label(yaw: int, pitch: int) -> str:
    v = "level" if pitch == 0 else (f"up{pitch}" if pitch > 0 else f"down{-pitch}")
    h = "center" if yaw == 0 else f"right{yaw}"
    return f"{v}_{h}"


def photo_set(part: str) -> str:
    return PARTS[part].get("photos", "neutral")


def load_photos(expression: str = "neutral", required: bool = True) -> list[dict] | None:
    """The 12 photos of one expression in sheet order (row by row), each with
    its landmarks. None if some are missing and required is False."""
    with open(os.path.join(PHOTO_DIR, "poses.json")) as f:
        poses = json.load(f)
    by_angle = {
        (p["target_yaw"], p["target_pitch"]): (name, p)
        for name, p in poses.items()
        if p.get("expression", "neutral") == expression
    }
    out = []
    for pitch in ROWS:
        for yaw in COLS:
            if (yaw, pitch) not in by_angle:
                if not required:
                    return None
                raise SystemExit(f"No {expression} photo for {angle_label(yaw, pitch)} in {PHOTO_DIR}; "
                                 "run face_angles/capture.py")
            name, p = by_angle[(yaw, pitch)]
            if "landmarks" not in p:
                raise SystemExit(f"{name} has no landmarks in poses.json; retake it with face_angles/capture.py")
            out.append({
                "photo": name,
                "label": angle_label(yaw, pitch),
                "yaw": yaw,
                "pitch": pitch,
                "landmarks": p["landmarks"],
            })
    return out
