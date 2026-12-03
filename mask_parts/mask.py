"""Live hand-drawn mask: puts the split drawings from parts/<part>/drawn/ on
your face through the webcam.

Every frame:
  1. MediaPipe FaceLandmarker finds the 478 face landmarks and the head angle.
  2. The angle picks the nearest drawn angle (yaw -45..45 in 15s, pitch -20 / 0 / 20).
     Turns to the right use each part's own drawings. Turns to the left use the
     opposite part's drawing flipped (e.g. eyebrow_right flipped for
     eyebrow_left), since only right turns were photographed.
  3. Eyes and lips with extra state drawings (eye_right_half, lips_open, ...)
     pick the state closest to how open your eye / mouth is right now,
     compared with how open it was in the photo each state was drawn on.
  4. Each part is moved / rotated / scaled so the landmarks it was drawn over
     (stored with the drawing) land on the same landmarks on your face.

The display is mirrored like the photos, so the drawings match it.

Usage:
  python mask.py               webcam
  python mask.py --image P     preview on a still photo (saved next to it as *_masked.png)

Keys: H hide/show camera (mask on black), D debug info, S stop-motion on/off,
F fullscreen, Q / Esc quit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from parts import PARTS, PARTS_DIR, PHOTO_DIR

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

CAMERA_INDEX = 0
CAMERA_SIZE = (1280, 720)  # same as face_angles/capture.py
DETECT_WIDTH = 640

LANDMARK_SMOOTHING = 0.5  # 0 = raw, closer to 1 = steadier but laggier
POSE_SMOOTHING = 0.6
ANGLE_HYSTERESIS = 3.0  # degrees past the halfway point before switching drawings
STATE_HYSTERESIS = 0.15  # how far past halfway (fraction of the gap) before an eye / mouth state switches
MASK_FPS = 10  # drawings switch at most this often; stop-motion mode also holds position
STOP_MOTION = False  # start in stop-motion mode (toggle with S)

WINDOW = "mask"
DOT_COLOR, DOT_RADIUS = (0, 220, 255), 3  # landmark dots on photo pieces (same yellow as the sheet guides)

# Mirror twins among the landmarks the parts use: the left/right part lists are
# in matching order, and the nose / lips / chin pairs are listed here. Points
# on the center line (not listed) are their own twin. Checked against the
# straight-on photo: each point's reflection lands nearest its twin.
_CENTER_PAIRS = {
    98: 327, 129: 358, 64: 294, 48: 278, 49: 279,  # nose
    61: 291, 185: 409, 40: 270, 39: 269, 37: 267,  # lips, upper
    146: 375, 91: 321, 181: 405, 84: 314,  # lips, lower
    148: 377, 176: 400, 149: 378, 150: 379,  # chin
    78: 308, 191: 415, 80: 310, 81: 311, 82: 312,  # inner lips, upper
    95: 324, 88: 318, 178: 402, 87: 317,  # inner lips, lower
}
TWIN: dict[int, int] = {}
for _a, _b in list(_CENTER_PAIRS.items()) + [
    pair
    for name, spec in PARTS.items()
    if spec["mirror"] != name and name.endswith("_right")
    for pair in zip(spec["landmarks"], PARTS[spec["mirror"]]["landmarks"])
]:
    TWIN[_a], TWIN[_b] = _b, _a


def twin(i: int) -> int:
    return TWIN.get(i, i)


# How open an eye / the mouth is: (top, bottom, corner, corner) landmarks;
# openness = top-bottom gap / corner-to-corner width.
OPENNESS = {
    "eye_right": (159, 145, 33, 133),
    "eye_left": (386, 374, 263, 362),
    "lips": (13, 14, 61, 291),
}


def openness(lm: np.ndarray, group: str) -> float | None:
    if group not in OPENNESS:
        return None
    t, b, c1, c2 = OPENNESS[group]
    width = np.linalg.norm(lm[c1] - lm[c2])
    return float(np.linalg.norm(lm[t] - lm[b]) / width) if width > 1e-6 else None


def base_of(part: str) -> str:
    return PARTS[part].get("base", part)


# ---------------------------------------------------------------- drawings


class Variant:
    """One drawing of one part at one head angle, ready to place."""

    def __init__(self, rgba: np.ndarray, src: np.ndarray, ids: list[int], source: str, open_: float | None):
        self.rgb = rgba[..., :3].astype(np.float32)
        self.alpha = rgba[..., 3].astype(np.float32) / 255.0
        self.src = src.astype(np.float64)  # landmark points in this PNG's pixels
        self.ids = ids  # the live landmark each src point lines up with
        self.source = source
        self.open = open_  # how open the eye / mouth was in the photo it was drawn on
        ys, xs = np.nonzero(self.alpha > 0.5)  # outline of the visible part (for borders)
        x0, x1, y0, y1 = (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1) if len(xs) else (0, 0, 0, 0)
        self.box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def load_drawn(part: str) -> list[dict] | None:
    folder = os.path.join(PARTS_DIR, part, "drawn")
    path = os.path.join(folder, "index.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        index = json.load(f)
    out = []
    for e in index["angles"]:
        if e["empty"]:
            continue
        rgba = cv2.imread(os.path.join(folder, e["file"]), cv2.IMREAD_UNCHANGED)
        out.append({**e, "rgba": rgba, "lm": np.asarray(e["landmarks"], np.float64)})
    return out


PHOTO_FEATHER = 0.0  # photo crops: soft edge, as a fraction of the crop's shorter side (0 = hard edge)


def feathered_rect(h: int, w: int) -> np.ndarray:
    """Alpha for a photo crop: opaque inside, fading to 0 at the border."""
    f = max(1.0, PHOTO_FEATHER * min(h, w))
    ramp = lambda n: np.clip(np.minimum(np.arange(n) + 0.5, n - np.arange(n) - 0.5) / f, 0, 1)
    return np.outer(ramp(h), ramp(w))


def load_photo_crops(part: str) -> list[dict] | None:
    """The reference photo crops of a part (the cells of its sheet.png), in the
    same form as load_drawn: so the photos can be placed on the face like drawings."""
    folder = os.path.join(PARTS_DIR, part)
    path = os.path.join(folder, "layout.json")
    sheet = cv2.imread(os.path.join(folder, "sheet.png"))
    if not os.path.exists(path) or sheet is None:
        return None
    with open(path) as f:
        layout = json.load(f)
    k = layout["scale"]  # cell pixels per photo pixel
    out = []
    for i, cell in enumerate(layout["cells"], start=1):
        x, y, w, h = cell["rect"]
        rgba = cv2.cvtColor(sheet[y : y + h, x : x + w], cv2.COLOR_BGR2BGRA)
        alpha = feathered_rect(h, w)
        # Where the crop ran past the photo's edge the sheet is plain background: leave it out.
        photo_path = os.path.join(PHOTO_DIR, cell["photo"])
        photo = cv2.imread(photo_path) if os.path.exists(photo_path) else None  # face_angles/photos is optional
        if photo is not None:
            ph, pw = photo.shape[:2]
            px = cell["crop_origin"][0] + (np.arange(w) + 0.5) / k
            py = cell["crop_origin"][1] + (np.arange(h) + 0.5) / k
            alpha *= np.outer((py >= 0) & (py < ph), (px >= 0) & (px < pw))
        rgba[..., 3] = (alpha * 255).astype(np.uint8)
        out.append({"yaw": cell["yaw"], "pitch": cell["pitch"], "file": f"sheet.png cell {i:02d} {cell['label']}",
                    "rgba": rgba, "lm": np.asarray(cell["landmarks"], np.float64)})
    return out


def load_variants(source: str = "drawn") -> dict[str, dict[tuple[int, int], Variant]]:
    """source: "drawn" (the hand drawings) or "photos" (the reference photo crops of each sheet)."""
    loader = {"drawn": load_drawn, "photos": load_photo_crops}[source]
    drawn = {p: loader(p) for p in PARTS}
    variants: dict[str, dict[tuple[int, int], Variant]] = {}
    for part, spec in PARTS.items():
        ids = spec["landmarks"]
        v: dict[tuple[int, int], Variant] = {}
        for e in drawn[part] or []:  # own drawings: straight ahead and right turns
            v[(e["yaw"], e["pitch"])] = Variant(e["rgba"], e["lm"][ids], ids, f"{part}/{e['file']}",
                                                 openness(e["lm"], base_of(part)))
        mirror = spec["mirror"]
        mids = PARTS[mirror]["landmarks"]
        for e in drawn[mirror] or []:  # opposite part flipped: left turns
            key = (-e["yaw"], e["pitch"])
            if key in v:
                continue  # yaw 0 is already drawn for this part
            w = e["rgba"].shape[1]
            src = e["lm"][mids].copy()
            src[:, 0] = w - src[:, 0]
            # Openness is measured on the source part (e.g. the left eye for a
            # flipped eye_left drawing), which is the eye it really shows.
            v[key] = Variant(cv2.flip(e["rgba"], 1), src, [twin(i) for i in mids],
                             f"{mirror}/{e['file']} flipped", openness(e["lm"], base_of(mirror)))
        if v:
            variants[part] = v
        else:
            print(f"  {part}: no drawings yet, skipped")
    return variants


def nearest(keys, yaw: float, pitch: float) -> tuple[int, int]:
    return min(keys, key=lambda k: (k[0] - yaw) ** 2 + (k[1] - pitch) ** 2)


class AngleChooser:
    """Nearest drawn angle, with a little stickiness so it doesn't flicker on a border."""

    def __init__(self, keys):
        self.keys = sorted(set(keys))
        self.current: tuple[int, int] | None = None

    def update(self, yaw: float, pitch: float) -> tuple[int, int]:
        best = nearest(self.keys, yaw, pitch)
        if self.current is None or best == self.current:
            self.current = best
        else:
            d = lambda k: math.hypot(k[0] - yaw, k[1] - pitch)
            if d(self.current) - d(best) > ANGLE_HYSTERESIS:
                self.current = best
        return self.current


# ---------------------------------------------------------------- placing


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 least-squares rotation + uniform scale + translation taking src to dst."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    a = (s * d).sum()
    b = (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum()
    n = (s**2).sum()
    if n < 1e-9:
        return np.array([[1, 0, mu_d[0] - mu_s[0]], [0, 1, mu_d[1] - mu_s[1]]])
    c, sn = a / n, b / n
    m = np.array([[c, -sn, 0.0], [sn, c, 0.0]])
    m[:, 2] = mu_d - m[:, :2] @ mu_s
    return m


def paste(frame: np.ndarray, var: Variant, m: np.ndarray) -> None:
    """Warp the drawing by m and alpha-blend it onto frame, only inside its bounding box."""
    fh, fw = frame.shape[:2]
    h, w = var.alpha.shape
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ m.T
    x0, y0 = np.floor(corners.min(0)).astype(int)
    x1, y1 = np.ceil(corners.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, fw), min(y1, fh)
    if x1 <= x0 or y1 <= y0:
        return
    mm = m.copy()
    mm[:, 2] -= (x0, y0)
    size = (x1 - x0, y1 - y0)
    a = cv2.warpAffine(var.alpha, mm, size, flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
    rgb = cv2.warpAffine(var.rgb, mm, size, flags=cv2.INTER_LINEAR, borderValue=0)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - a) + rgb * a).astype(np.uint8)


class Mask:
    def __init__(self, source: str = "drawn"):
        self.source = source
        self.variants = load_variants(source)
        if not self.variants:
            raise SystemExit("No drawings found. Run split_drawings.py first." if source == "drawn"
                             else "No sheets found. Run make_sheets.py first.")
        all_keys = {k for v in self.variants.values() for k in v}
        self.chooser = AngleChooser(all_keys)
        # One slot per face part; eyes / lips list their state drawings too.
        self.groups: dict[str, list[str]] = {}
        for part in self.variants:
            self.groups.setdefault(base_of(part), []).append(part)
        self.state: dict[str, str] = {}  # group -> part currently shown

    def pick_state(self, group: str, angle, landmarks: np.ndarray) -> str:
        parts = self.groups[group]
        live = openness(landmarks, group)
        if len(parts) == 1 or live is None:
            return parts[0]
        refs = {}
        for part in parts:
            v = self.variants[part]
            ref = v[angle if angle in v else nearest(v, *angle)].open
            if ref is not None:
                refs[part] = ref
        if not refs:
            return parts[0]
        best = min(refs, key=lambda p: abs(refs[p] - live))
        cur = self.state.get(group)
        if cur in refs and cur != best:
            gap = abs(refs[best] - refs[cur])
            if abs(refs[cur] - live) - abs(refs[best] - live) < STATE_HYSTERESIS * gap:
                best = cur  # not clearly past halfway yet
        self.state[group] = best
        return best

    def placements(self, landmarks: np.ndarray, yaw: float, pitch: float):
        """[(part, variant, 2x3 matrix)] for the current face."""
        angle = self.chooser.update(yaw, pitch)
        out = []
        for group in self.groups:
            part = self.pick_state(group, angle, landmarks)
            v = self.variants[part]
            var = v[angle if angle in v else nearest(v, *angle)]  # e.g. a part not drawn at every angle
            out.append((part, var, similarity(var.src, landmarks[var.ids])))
        if self.source == "photos":
            # Photo crops are opaque and overlap: biggest (jaw, cheeks) underneath,
            # small features (eyes, lips) on top.
            out.sort(key=lambda e: -abs(np.linalg.det(e[2][:, :2])) * e[1].alpha.size)
        return angle, out

    @staticmethod
    def draw(frame: np.ndarray, placements, dots: bool = False, dot_color=DOT_COLOR,
             border: int = 0, border_color=(255, 255, 255)) -> None:
        """dots: also mark each piece's landmarks, like the sheet guides (sheet_guides.png).
        border: line width of a straight frame around each piece (0 = none)."""
        for _, var, m in placements:
            paste(frame, var, m)
            if border:
                corners = np.c_[var.box, np.ones(4)] @ m.T
                cv2.polylines(frame, [np.round(corners).astype(np.int32)], True, border_color, border, cv2.LINE_AA)
            if dots:
                for x, y in np.c_[var.src, np.ones(len(var.src))] @ m.T:
                    cv2.circle(frame, (int(round(x)), int(round(y))), DOT_RADIUS, dot_color, -1, cv2.LINE_AA)


# ---------------------------------------------------------------- tracking


def ensure_model() -> str:
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)
    return MODEL_PATH


def head_pose(matrix) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees, yaw + = your right, pitch + = up. Same as face_angles/capture.py."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    fwd, right = r[:, 2], r[:, 0]
    yaw = -math.degrees(math.atan2(fwd[0], fwd[2]))
    pitch = math.degrees(math.atan2(fwd[1], math.hypot(fwd[0], fwd[2])))
    roll = math.degrees(math.atan2(right[1], right[0]))
    return yaw, pitch, roll


def make_landmarker(video: bool):
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
    )


def detect(landmarker, raw_bgr: np.ndarray, ts: int | None):
    """Detect on the unmirrored frame. Returns (landmarks in mirrored pixels, (yaw, pitch, roll)) or None."""
    h, w = raw_bgr.shape[:2]
    small = cv2.resize(raw_bgr, (DETECT_WIDTH, round(h * DETECT_WIDTH / w))) if w > DETECT_WIDTH else raw_bgr
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(image) if ts is None else landmarker.detect_for_video(image, ts)
    if not res.face_landmarks or not res.facial_transformation_matrixes:
        return None
    lm = np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float64)
    lm[:, 0] = (1.0 - lm[:, 0]) * w
    lm[:, 1] *= h
    return lm, head_pose(res.facial_transformation_matrixes[0])


def debug_overlay(img, placements, angle, pose) -> None:
    y = 30
    for s in [f"head yaw {pose[0]:+.0f} pitch {pose[1]:+.0f} roll {pose[2]:+.0f}",
              f"drawing angle yaw {angle[0]:+d} pitch {angle[1]:+d}"] + [
              f"{part}: {var.source}" for part, var, _ in placements]:
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        y += 20
    for part, var, m in placements:  # where each part's anchor points land
        pts = np.c_[var.src, np.ones(len(var.src))] @ m.T
        for x, yy in pts:
            cv2.circle(img, (int(x), int(yy)), 2, (0, 255, 255), -1)


# ---------------------------------------------------------------- run


def run_image(path: str) -> None:
    mask = Mask()
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Can't read {path}")
    with make_landmarker(video=False) as lmk:
        found = detect(lmk, cv2.flip(frame, 1), None)  # the image is treated as already mirrored
    if found is None:
        raise SystemExit("No face found in the image.")
    lm, pose = found
    angle, placements = mask.placements(lm, pose[0], pose[1])
    Mask.draw(frame, placements)
    out = os.path.splitext(path)[0] + "_masked.png"
    cv2.imwrite(out, frame)
    print(f"head yaw {pose[0]:+.1f} pitch {pose[1]:+.1f} -> drawings at yaw {angle[0]:+d} pitch {angle[1]:+d}")
    print(f"saved {out}")


def run_camera() -> None:
    mask = Mask()
    landmarker = make_landmarker(video=True)
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    if not cap.isOpened():
        raise SystemExit("Could not open the camera (check System Settings > Privacy & Security > Camera).")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    show_camera, debug, stop_motion, fullscreen = True, False, STOP_MOTION, False
    lm_s = pose_s = None
    held = None  # (angle, placements) shown until the next mask tick
    next_tick = 0.0
    last_ts, t0 = -1, time.monotonic()
    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                continue
            now = time.monotonic()
            frame = cv2.flip(raw, 1)
            ts = max(int((now - t0) * 1000), last_ts + 1)
            last_ts = ts
            found = detect(landmarker, raw, ts)

            view = frame if show_camera else np.zeros_like(frame)
            if found is None:
                lm_s = pose_s = held = None
            else:
                lm, pose = found
                pose = np.array(pose)
                lm_s = lm if lm_s is None else LANDMARK_SMOOTHING * lm_s + (1 - LANDMARK_SMOOTHING) * lm
                pose_s = pose if pose_s is None else POSE_SMOOTHING * pose_s + (1 - POSE_SMOOTHING) * pose

                tick = now >= next_tick
                if tick:
                    next_tick = now + 1.0 / MASK_FPS
                if held is None or tick:
                    # Pick drawings (at most MASK_FPS times a second).
                    held = mask.placements(lm_s, pose_s[0], pose_s[1])
                elif not stop_motion:
                    # Same drawings, but follow the face every frame.
                    angle, prev = held
                    held = (angle, [(p, var, similarity(var.src, lm_s[var.ids])) for p, var, _ in prev])
                angle, placements = held
                Mask.draw(view, placements)
                if debug:
                    debug_overlay(view, placements, angle, pose_s)

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("h"):
                show_camera = not show_camera
            elif key == ord("d"):
                debug = not debug
            elif key == ord("s"):
                stop_motion = not stop_motion
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="preview the mask on a still (mirrored) photo instead of the webcam")
    args = ap.parse_args()
    run_image(args.image) if args.image else run_camera()
