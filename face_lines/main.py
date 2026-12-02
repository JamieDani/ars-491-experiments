"""Draw lines on the face from MediaPipe FaceLandmarker points.

Every line is a list of landmark indices in LINES below; add more there.
Indices follow MediaPipe's face mesh (478 points). "R" / "L" mean the person's
own right / left side.

Line thickness comes from WIDTH_PROFILES in widths.py. To paint new edits, set
EDIT_MODE = True (or run `python main.py --edit`) for the toolbar and brush
(see editor.py).

Keys: C = chalk texture on/off, I = show landmark index numbers,
      P = show all landmark dots, Q / Esc = quit.
Edit mode adds: T = thicken brush, N = thin brush, [ / ] = brush size,
      F = freeze frame, Z = undo, E = export thickness edits, H = hide toolbar.
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import widths
from editor import Editor

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

CAMERA_INDEX = 0
CAMERA_SIZE = (1280, 720)
DETECT_WIDTH = 640  # detection runs on a downscaled copy
SMOOTHING = 0.4  # 0 = raw landmarks, closer to 1 = steadier but laggier

LINE_COLOR = (238, 242, 245)  # BGR, a slightly warm chalk white
LINE_THICKNESS = 3  # normal line width; painted thickness edits multiply this

# Thickness painting toolbar and brush. Off = just show the lines, using the
# saved edits in widths.WIDTH_PROFILES. `python main.py --edit` turns it on too.
EDIT_MODE = False

# Chalk pastel texture (C toggles it). Sizes are in pixels at CAMERA_SIZE.
CHALK = True
CHALK_OPACITY = 0.92
CHALK_WOBBLE = 1.2  # how far strokes drift off the true line
CHALK_WOBBLE_SIZE = 14.0  # how long each drift is (bigger = gentler waves)
CHALK_ROUGHNESS = 0.7  # ragged, powdery stroke edges
CHALK_GRAIN = 0.75  # 0..1, how much the paper grain breaks up the edges
CHALK_GAPS = 0.45  # 0..1, specks missing from the middle of strokes
CHALK_BOIL_FPS = 0.0  # >0 makes the texture shimmer like hand-drawn animation

# Hatching (parallel fill lines) inside the lips and brows.
HATCH_SPACING = 0.015  # gap between lines, x forehead-to-chin distance
HATCH_THICKNESS = 2

# A side's lines are hidden once the head turns this far away from it (degrees).
HIDE_SIDE_YAW = 35.0

# Named landmarks. R = person's right, L = person's left.
EAR_BOTTOM_R, EAR_BOTTOM_L = 93, 323  # jaw line just below the ear
JAW_CORNER_R, JAW_CORNER_L = 172, 397  # bottom corner (angle) of the jaw
CHIN_R, CHIN_L = 148, 377  # ends of the flat bottom of the chin
BROW_INNER_TOP_R, BROW_INNER_TOP_L = 107, 336  # top corner at the inner end
BROW_INNER_BOTTOM_R, BROW_INNER_BOTTOM_L = 55, 285  # bottom corner at the inner end
BROW_ARCH_R, BROW_ARCH_L = 105, 334  # highest point of the arch
BROW_TAIL_R, BROW_TAIL_L = 46, 276  # outermost, lowest point of the tail
CHEEKBONE_R, CHEEKBONE_L = 116, 345  # high point of the cheekbone
TEMPLE_R, TEMPLE_L = 127, 356  # temple, at the edge of the face
MID_BRIDGE_R, MID_BRIDGE_L = 196, 419  # sets the direction of the cheekbone's inner line
TEAR_DUCT_R, TEAR_DUCT_L = 133, 362  # inner eye corners; the inner line stops below these
UPPER_LID_R = [TEAR_DUCT_R, 173, 157, 158, 159, 160, 161, 246, 33]  # MediaPipe's upper eyelid
UPPER_LID_L = [TEAR_DUCT_L, 398, 384, 385, 386, 387, 388, 466, 263]
MOUTH_CORNER_R, MOUTH_CORNER_L = 61, 291  # outer corners of the lips
LOWER_LIP_OUTER = [MOUTH_CORNER_R, 146, 91, 181, 84, 17, 314, 405, 321, 375, MOUTH_CORNER_L]
# Where the lips meet (inside edges), right corner -> left corner.
UPPER_LIP_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
BOW_PEAK_R, BOW_PEAK_L = 37, 267  # the two peaks of the cupid's bow
TUBERCLE = 13  # middle of the upper lip's bottom edge (point of the V)
LIP_TOP_CENTER = 0  # middle of the upper lip's top edge (between the bow peaks)
# Tubercle V size. The V's arms aren't landmarks; they're measured from the tip:
# each arm goes out sideways by TUBERCLE_HALF_WIDTH x mouth width and up by
# TUBERCLE_HEIGHT x upper lip height. Narrower / taller = sharper angle.
TUBERCLE_HALF_WIDTH = 0.2
TUBERCLE_HEIGHT = 0.25

NOSE_TIP = 1
NOSE_WING_R, NOSE_WING_L = 129, 358  # outer edge of each nostril wing (the chevrons' points)
NASION = 168  # top of the nose between the eyes
# The brow's inner edge continues straight down until it's level with these
# points (each side of the nose where the bridge begins).
BRIDGE_TOP_R, BRIDGE_TOP_L = 193, 417
NOSE_TIP_RADIUS = 0.08  # x nose width
# Nose edge chevrons ("<" and ">"), pointing outward from each wing. Each arm
# goes inward by NOSE_CHEVRON_DEPTH and up/down by NOSE_CHEVRON_HEIGHT, both x nose width.
NOSE_CHEVRON_DEPTH = 0.12
NOSE_CHEVRON_HEIGHT = 0.18

# Face height reference (used to scale the hatching), and it doesn't shrink
# when the head turns.
FOREHEAD_TOP, CHIN_BOTTOM = 10, 152

# Each line: (name, side, landmark indices, closed, curved). The name is how
# thickness edits find the line (keep it the same if you change the points).
# side is "R", "L" or None (always drawn). Lines go straight from point to point
# unless curved, which draws a smooth curve through the points instead.
LINES: list[tuple[str, str | None, list[int], bool, bool]] = [
    # Jaw: ear -> jaw corner -> chin, each side.
    ("jaw_R", "R", [EAR_BOTTOM_R, JAW_CORNER_R, CHIN_R], False, False),
    ("jaw_L", "L", [EAR_BOTTOM_L, JAW_CORNER_L, CHIN_L], False, False),
    # Flat chin line.
    ("chin", None, [CHIN_R, CHIN_L], False, False),
    # Eyebrows, each side:
    #   inner top corner -> arch peak (straight)
    ("brow_top_R", "R", [BROW_INNER_TOP_R, BROW_ARCH_R], False, False),
    ("brow_top_L", "L", [BROW_INNER_TOP_L, BROW_ARCH_L], False, False),
    #   arch peak -> outer bottom tail (curve)
    ("brow_arch_R", "R", [BROW_ARCH_R, 63, BROW_TAIL_R], False, True),
    ("brow_arch_L", "L", [BROW_ARCH_L, 293, BROW_TAIL_L], False, True),
    #   bottom edge, tail -> inner bottom corner (curve following the arch)
    ("brow_bottom_R", "R", [BROW_TAIL_R, 53, 52, 65, BROW_INNER_BOTTOM_R], False, True),
    ("brow_bottom_L", "L", [BROW_TAIL_L, 283, 282, 295, BROW_INNER_BOTTOM_L], False, True),
    #   inner end: one straight line from the top corner, through the bottom
    #   corner, continuing down to the nose bridge. Built by brow_to_nose_strokes().
    # Upper vermilion border: mouth corner -> cupid's bow peak, each side.
    ("lip_top_R", "R", [MOUTH_CORNER_R, BOW_PEAK_R], False, False),
    ("lip_top_L", "L", [MOUTH_CORNER_L, BOW_PEAK_L], False, False),
    # Cupid's bow: straight across between the two peaks.
    ("cupids_bow", None, [BOW_PEAK_R, BOW_PEAK_L], False, False),
    # Lower vermilion border: one curve, corner to corner along the bottom lip.
    ("lip_bottom", None, LOWER_LIP_OUTER, False, True),
    # Cheekbones, each side: temple -> cheekbone -> toward the middle of the nose bridge.
    #   (the cheekbone -> nose bridge part is built by cheek_to_nose_strokes())
    ("cheek_temple_R", "R", [TEMPLE_R, CHEEKBONE_R], False, False),
    ("cheek_temple_L", "L", [TEMPLE_L, CHEEKBONE_L], False, False),
    # Eyes, each side: MediaPipe's own upper eyelid contour (the top half of its
    # FACEMESH_RIGHT_EYE / FACEMESH_LEFT_EYE), tear duct -> outer corner,
    # straight segments between its points like MediaPipe draws it.
    ("upper_lid_R", "R", UPPER_LID_R, False, False),
    ("upper_lid_L", "L", UPPER_LID_L, False, False),
    # Tubercle V: built by tubercle_stroke(), since its arm ends are measured.
]

WINDOW = "face lines"
EDITOR_KEYS = {
    ord("t"): "thicken",
    ord("n"): "thin",
    ord("["): "smaller",
    ord("]"): "bigger",
    ord("f"): "freeze",
    ord("z"): "undo",
    ord("e"): "export",
}


def ensure_model() -> str:
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)
    return MODEL_PATH


def head_yaw(matrix: np.ndarray) -> float:
    """Yaw in degrees from the face transformation matrix; + = turned to the
    person's own right. Same convention as face_angles/capture.py."""
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    fwd = r[:, 2] / np.linalg.norm(r[:, 2])
    return -math.degrees(math.atan2(fwd[0], fwd[2]))


def side_visible(side: str | None, yaw: float) -> bool:
    if side == "R":  # turning right swings the right side away
        return yaw < HIDE_SIDE_YAW
    if side == "L":
        return yaw > -HIDE_SIDE_YAW
    return True


def smooth_curve(p: np.ndarray, steps: int = 8) -> np.ndarray:
    """Catmull-Rom curve through every point in p (open, ends included)."""
    p = np.vstack([p[0], p, p[-1]])  # repeat the ends so the curve reaches them
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(
            0.5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
        )
    out.append(p[-2][None])
    return np.vstack(out)


def build_strokes(pts: np.ndarray, yaw: float) -> list[widths.Stroke]:
    """Every visible line as (name, points, closed)."""
    strokes = []
    for name, side, idx, closed, curved in LINES:
        if side_visible(side, yaw):
            strokes.append((name, smooth_curve(pts[idx]) if curved else pts[idx], closed))
    strokes.append(tubercle_stroke(pts))
    strokes += brow_to_nose_strokes(pts, yaw)
    strokes += cheek_to_nose_strokes(pts, yaw)
    strokes += nose_strokes(pts, yaw)
    return strokes


def draw_lines(img: np.ndarray, pts: np.ndarray, strokes: list[widths.Stroke], profiles: dict[str, np.ndarray], yaw: float) -> None:
    """Draw everything onto `img`, a one-channel ink layer (255 = full ink)."""
    draw_fills(img, pts, yaw)
    for name, line, closed in strokes:
        widths.draw_stroke(img, line, closed, profiles.get(name), LINE_THICKNESS)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def circle_points(center: np.ndarray, radius: float, n: int = 48) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center + radius * np.column_stack([np.cos(a), np.sin(a)])


def hatch(img: np.ndarray, poly: np.ndarray, direction: np.ndarray, spacing: float, anchor: np.ndarray) -> None:
    """Fill the polygon with parallel lines running along `direction`. The lines
    are spaced from `anchor` (a face point) so they move with the face instead
    of sliding across it."""
    h_img, w_img = img.shape[:2]
    x0, y0 = np.floor(poly.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(poly.max(axis=0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w_img), min(y1, h_img)
    if x1 <= x0 or y1 <= y0 or spacing < 1:
        return
    origin = np.array([x0, y0], dtype=np.float32)
    local = poly - origin
    s = 16  # sub-pixel precision (4 bits)

    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.round(local * s).astype(np.int32)], 255, cv2.LINE_AA, 4)

    v = unit(direction)
    n = np.array([-v[1], v[0]])
    proj = local @ n
    a = float((anchor - origin) @ n)
    center = local.mean(axis=0)
    length = (x1 - x0) + (y1 - y0)
    lines = np.zeros_like(mask)
    for k in range(int(np.ceil((proj.min() - a) / spacing)), int(np.floor((proj.max() - a) / spacing)) + 1):
        base = center + n * (a + k * spacing - float(center @ n))
        p1 = tuple(np.round((base - v * length) * s).astype(int))
        p2 = tuple(np.round((base + v * length) * s).astype(int))
        cv2.line(lines, p1, p2, 255, HATCH_THICKNESS, cv2.LINE_AA, 4)

    roi = img[y0:y1, x0:x1]
    np.maximum(roi, (lines.astype(np.uint16) * mask // 255).astype(np.uint8), out=roi)


def brow_outline(pts: np.ndarray, inner_top: int, arch: int, mid: int, tail: int, bottom: list[int]) -> np.ndarray:
    """Closed brow shape matching the drawn outline."""
    return np.vstack([
        pts[[inner_top]],
        smooth_curve(pts[[arch, mid, tail]]),
        smooth_curve(pts[[tail] + bottom])[1:],
    ])


def draw_fills(img: np.ndarray, pts: np.ndarray, yaw: float) -> None:
    spacing = HATCH_SPACING * float(np.linalg.norm(pts[FOREHEAD_TOP] - pts[CHIN_BOTTOM]))

    # Upper lip: lines run up and down the face (vertical when the head is upright).
    # The lower lip has no fill lines.
    across = pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R]
    up = np.array([across[1], -across[0]])
    anchor = pts[TUBERCLE]
    upper = np.vstack([pts[[MOUTH_CORNER_R, BOW_PEAK_R, BOW_PEAK_L, MOUTH_CORNER_L]], pts[UPPER_LIP_INNER[::-1]]])
    hatch(img, upper, up, spacing, anchor)

    # Brows: lines parallel to each brow's inner edge.
    for side, top, bottom, arch, mid, tail, under in (
        ("R", BROW_INNER_TOP_R, BROW_INNER_BOTTOM_R, BROW_ARCH_R, 63, BROW_TAIL_R, [53, 52, 65]),
        ("L", BROW_INNER_TOP_L, BROW_INNER_BOTTOM_L, BROW_ARCH_L, 293, BROW_TAIL_L, [283, 282, 295]),
    ):
        if not side_visible(side, yaw):
            continue
        outline = brow_outline(pts, top, arch, mid, tail, under + [bottom])
        hatch(img, outline, pts[bottom] - pts[top], spacing, pts[top])


def cheek_to_nose_strokes(pts: np.ndarray, yaw: float) -> list[widths.Stroke]:
    """From the cheekbone, aimed at the middle of the nose bridge, but stopping
    once it's directly below the tear duct (inner eye corner)."""
    out = []
    across = unit(pts[TEAR_DUCT_L] - pts[TEAR_DUCT_R])  # left-right axis of the face
    for side, cheek, bridge, tear in (
        ("R", CHEEKBONE_R, MID_BRIDGE_R, TEAR_DUCT_R),
        ("L", CHEEKBONE_L, MID_BRIDGE_L, TEAR_DUCT_L),
    ):
        if not side_visible(side, yaw):
            continue
        a, d = pts[cheek], pts[bridge] - pts[cheek]
        step = float(d @ across)  # sideways distance to the bridge point
        if abs(step) < 1e-6:
            continue
        t = float(np.clip((pts[tear] - a) @ across / step, 0.0, 1.0))
        out.append((f"cheek_nose_{side}", np.array([a, a + d * t]), False))
    return out


def brow_to_nose_strokes(pts: np.ndarray, yaw: float) -> list[widths.Stroke]:
    """The brow's inner edge (top corner -> bottom corner), extended in the same
    straight line down to the nose bridge, so it reads as one line."""
    out = []
    for side, top, bottom, bridge in (
        ("R", BROW_INNER_TOP_R, BROW_INNER_BOTTOM_R, BRIDGE_TOP_R),
        ("L", BROW_INNER_TOP_L, BROW_INNER_BOTTOM_L, BRIDGE_TOP_L),
    ):
        if not side_visible(side, yaw):
            continue
        a, d = pts[top], pts[bottom] - pts[top]
        dd = float(d @ d)
        if dd < 1e-6:
            continue
        # Furthest along the line we go: where it passes closest to the bridge
        # point, but never shorter than the brow's own inner edge.
        t = max(1.0, float((pts[bridge] - a) @ d) / dd)
        out.append((f"brow_inner_{side}", np.array([a, a + d * t]), False))
    return out


def nose_strokes(pts: np.ndarray, yaw: float) -> list[widths.Stroke]:
    """Circle on the nose tip, and a "<" / ">" on each edge of the nose."""
    wing_r, wing_l = pts[NOSE_WING_R], pts[NOSE_WING_L]
    width = np.linalg.norm(wing_l - wing_r)
    out = [("nose_tip", circle_points(pts[NOSE_TIP], NOSE_TIP_RADIUS * width), True)]

    up = unit(pts[NASION] - pts[NOSE_TIP])
    for side, wing, other in (("R", wing_r, wing_l), ("L", wing_l, wing_r)):
        if not side_visible(side, yaw):
            continue
        inward = unit(other - wing) * NOSE_CHEVRON_DEPTH * width
        rise = up * NOSE_CHEVRON_HEIGHT * width
        out.append((f"nose_wing_{side}", np.array([wing + inward + rise, wing, wing + inward - rise]), False))
    return out


def tubercle_stroke(pts: np.ndarray) -> widths.Stroke:
    """Short, sharp V pointing down at the middle of the upper lip's bottom edge."""
    tip = pts[TUBERCLE]
    across = pts[MOUTH_CORNER_L] - pts[MOUTH_CORNER_R]  # follows head tilt
    up = pts[LIP_TOP_CENTER] - tip
    side = across * TUBERCLE_HALF_WIDTH
    rise = up * TUBERCLE_HEIGHT
    return ("tubercle", np.array([tip - side + rise, tip, tip + side + rise]), False)


class Chalk:
    """Turns a clean ink layer into chalk pastel strokes: wobbly lines with
    rough edges and gaps where the paper grain doesn't catch the chalk. The
    texture is made once per frame size; with CHALK_BOIL_FPS it cycles through a
    few versions, like redrawn animation frames."""

    VARIANTS = 3

    def __init__(self, h: int, w: int) -> None:
        self.size = (h, w)
        rng = np.random.default_rng(491)
        self.variants = [self._make(rng, h, w) for _ in range(self.VARIANTS if CHALK_BOIL_FPS > 0 else 1)]

    @staticmethod
    def _noise(rng: np.random.Generator, h: int, w: int, sigma: float) -> np.ndarray:
        n = rng.standard_normal((h, w)).astype(np.float32)
        if sigma > 0:
            n = cv2.GaussianBlur(n, (0, 0), sigma)
        return n / (n.std() + 1e-6)

    def _make(self, rng, h, w):
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_x = gx + self._noise(rng, h, w, CHALK_WOBBLE_SIZE) * CHALK_WOBBLE + self._noise(rng, h, w, 0.6) * CHALK_ROUGHNESS
        map_y = gy + self._noise(rng, h, w, CHALK_WOBBLE_SIZE) * CHALK_WOBBLE + self._noise(rng, h, w, 0.6) * CHALK_ROUGHNESS
        # Paper tooth: 1 = a bump that catches chalk, 0 = a pit it skips.
        tooth = np.clip(0.5 + 0.3 * (0.65 * self._noise(rng, h, w, 0.7) + 0.35 * self._noise(rng, h, w, 2.5)), 0, 1)
        fine = np.clip(0.5 + 0.35 * self._noise(rng, h, w, 0.5), 0, 1)
        return map_x, map_y, tooth, fine

    def apply(self, frame: np.ndarray, ink: np.ndarray, t: float) -> None:
        x, y, bw, bh = cv2.boundingRect(ink)
        if bw == 0:
            return
        pad = int(CHALK_WOBBLE * 3 + CHALK_ROUGHNESS * 3) + 3
        h, w = ink.shape
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), min(x + bw + pad, w), min(y + bh + pad, h)
        i = int(t * CHALK_BOIL_FPS) % len(self.variants) if CHALK_BOIL_FPS > 0 else 0
        map_x, map_y, tooth, fine = (a[y0:y1, x0:x1] for a in self.variants[i])

        a = cv2.remap(ink, map_x, map_y, cv2.INTER_LINEAR).astype(np.float32) / 255.0
        a = cv2.GaussianBlur(a, (0, 0), 0.6)  # powdery edge
        thresh = CHALK_GRAIN * (1.0 - tooth)  # pits need more pressure to take chalk
        a = np.clip((a - thresh) / (1.0 - thresh + 1e-3), 0, 1)
        a *= 1.0 - CHALK_GAPS * (1.0 - fine) ** 2
        composite(frame[y0:y1, x0:x1], a * CHALK_OPACITY)


def composite(frame: np.ndarray, alpha: np.ndarray) -> None:
    """Blend LINE_COLOR into frame (BGR) wherever alpha (0..1) says."""
    a = alpha[..., None]
    frame[:] = (frame * (1.0 - a) + np.array(LINE_COLOR, np.float32) * a).astype(np.uint8)


def draw_debug(img: np.ndarray, pts: np.ndarray, numbers: bool) -> None:
    for i, (x, y) in enumerate(np.round(pts).astype(int)):
        cv2.circle(img, (x, y), 1, (0, 200, 255), -1)
        if numbers:
            cv2.putText(img, str(i), (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 0), 1, cv2.LINE_AA)


def main() -> None:
    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
    )
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    if not cap.isOpened():
        raise SystemExit("Could not open the camera (check System Settings > Privacy & Security > Camera).")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    edit_mode = EDIT_MODE or "--edit" in sys.argv[1:]
    editor = Editor(widths.load_profiles())
    if edit_mode:
        cv2.setMouseCallback(WINDOW, editor.on_mouse)
    show_points = show_numbers = False
    chalk_on, chalk = CHALK, None
    smoothed = None
    held = None  # (frame, landmarks, yaw) while frozen
    last_ts = -1
    t0 = last_frame = time.monotonic()

    try:
        while True:
            ok, raw = cap.read()
            if not ok:
                continue
            h, w = raw.shape[:2]
            small = cv2.resize(raw, (DETECT_WIDTH, round(h * DETECT_WIDTH / w))) if w > DETECT_WIDTH else raw
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            ts = max(int((time.monotonic() - t0) * 1000), last_ts + 1)
            last_ts = ts
            res = landmarker.detect_for_video(image, ts)

            now = time.monotonic()
            dt, last_frame = now - last_frame, now

            frame = cv2.flip(raw, 1)  # mirror view
            face = None  # (landmarks, yaw)
            if res.face_landmarks:
                pts = np.array([(lm.x, lm.y) for lm in res.face_landmarks[0]], dtype=np.float32)
                pts[:, 0] = (1.0 - pts[:, 0]) * w  # mirror x to match the view
                pts[:, 1] *= h
                smoothed = pts if smoothed is None else SMOOTHING * smoothed + (1 - SMOOTHING) * pts
                yaw = head_yaw(res.facial_transformation_matrixes[0]) if res.facial_transformation_matrixes else 0.0
                face = (smoothed, yaw)
            else:
                smoothed = None

            # Freeze: keep showing the frame from when Freeze was pressed.
            if editor.frozen:
                if held is None:
                    held = (frame, face)
                frame, face = held[0].copy(), held[1]
            else:
                held = None

            if face is not None:
                pts, yaw = face
                strokes = build_strokes(pts, yaw)
                amount = editor.brush_amount(dt) if edit_mode else 0.0
                if amount:
                    widths.brush(editor.profiles, strokes, editor.cursor, editor.radius, amount)

                ink = np.zeros((h, w), np.uint8)
                draw_lines(ink, pts, strokes, editor.profiles, yaw)
                if chalk_on:
                    if chalk is None or chalk.size != (h, w):
                        chalk = Chalk(h, w)
                    chalk.apply(frame, ink, time.monotonic() - t0)
                else:
                    composite(frame, ink.astype(np.float32) / 255.0)
                if show_points or show_numbers:
                    draw_debug(frame, pts, show_numbers)

            if edit_mode:
                if editor.export_requested:
                    editor.export_requested = False
                    editor.flash(widths.export(editor.profiles, HERE), 5.0)
                editor.draw(frame)
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("i"):
                show_numbers = not show_numbers
            elif key == ord("p"):
                show_points = not show_points
            elif key == ord("c"):
                chalk_on = not chalk_on
            elif edit_mode and key in EDITOR_KEYS:
                editor.press(EDITOR_KEYS[key])
            elif edit_mode and key == ord("h"):
                editor.visible = not editor.visible
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
