"""portrait: a 2 x 3 grid of mirrors of you, each a different way of drawing / seeing the face.

  top row
    left    what the model finds: a box and label around your face and each
            feature the landmark model locates (eyes, irises, brows, nose, ...)
    middle  the same lines with your painted thickness edits (face_lines/widths.py)
            and the chalk pastel texture
    right   the hand-drawn mask (mask_parts): your drawings, picked by head angle
            and by how open your eyes / mouth are
  bottom row
    left    machine vision (feature_maps.py): your face as one filter inside
            MediaPipe's landmark network sees it. Every second it steps to the
            next depth, from the first layers (edges, textures) to the last (a few
            abstract pixels) and back, 1 2 3 4 5 4 3 2 1 ..., and shows a random
            filter from that depth.
    middle  MediaPipe lines (face_lines): plain, even-width straight lines,
            over the full face mesh (all 478 landmarks, joined up), each mesh
            triangle filled with the average of the camera under it. When the
            angle changes the fill spreads back in from the edge of the face.
    right   photo collage: the same mask, but made of the reference photo crops
            the drawing sheets were made from (mask_parts/parts/<part>/sheet.png),
            each part picked by head angle / eye and mouth openness and placed
            over the same part of your live face. When the angle changes they
            all come off and are laid back on one by one.

One camera and one MediaPipe FaceLandmarker feed everything. The drawing code is
imported from ../face_lines and ../mask_parts, so edits there (new thickness
edits, new drawings) show up here too.

Usage:
  python main.py               run human-portrait and ai-portrait at once, in two windows
  python main.py --image P     preview the grid on a still photo (saved next to it as *_portrait.png)

Keys: H hide/show the camera (drawings on black), L labels on/off,
F fullscreen, Q / Esc quit.
"""

from __future__ import annotations

import faulthandler
import importlib.util
import os
import platform
import random
import sys
import threading
import time
import traceback

BOTH = [("human", "human-portrait"), ("ai", "ai-portrait")]  # (label, folder) of the apps run_both() starts


def _relay(name: str, proc) -> None:
    """Show one app's messages in this console, marked with its name."""
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)


def run_both() -> int:
    """Run human-portrait and ai-portrait at the same time, each in its own window
    (and its own process, so each has its own camera and CPU core). Their messages
    show here marked [human] / [ai]. Closing one window leaves the other running;
    Ctrl+C stops both. Returns 1 if either stopped with an error."""
    import subprocess

    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    procs = []
    for name, folder in BOTH:
        proc = subprocess.Popen([sys.executable, "-u", os.path.join(here, folder, "main.py")], cwd=here, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=_relay, args=(name, proc), daemon=True).start()
        procs.append((name, folder, proc))
    print(f"Started {' and '.join(n for n, _, _ in procs)} in two windows. Ctrl+C here stops both.", flush=True)
    try:
        for _, _, proc in procs:
            proc.wait()
    except KeyboardInterrupt:
        for _, _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, _, proc in procs:
            proc.wait()
    time.sleep(0.2)  # let the last messages through
    failed = [(n, f) for n, f, p in procs if p.returncode not in (0, None)]
    for name, folder in failed:
        print(f"[{name}] stopped with an error: see above and error_log_{folder}.txt", flush=True)
    return 1 if failed else 0


if __name__ == "__main__" and sys.argv[1:2] != ["--image"]:
    sys.exit(run_both())

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# One log per app (error_log_human-portrait.txt, error_log_ai-portrait.txt, ...), so they don't overwrite each other.
ERROR_LOG = os.path.join(HERE, f"error_log_{os.path.basename(os.path.dirname(os.path.abspath(sys.argv[0])))}.txt")
STALL_SECONDS = 10.0  # report where the program is stuck after this long without progress


def log(msg: str) -> None:
    """Progress messages in the console window (shown live, not buffered)."""
    print(f"[portrait {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Watchdog:
    """If the program stops making progress (a frozen, "Not responding" window),
    prints what it was doing and exactly which line it's stuck on."""

    def __init__(self) -> None:
        self.stage, self.last, self.warned = "starting up", time.monotonic(), False
        threading.Thread(target=self._watch, daemon=True).start()

    def step(self, stage: str) -> None:
        self.stage, self.last, self.warned = stage, time.monotonic(), False

    def _watch(self) -> None:
        while True:
            time.sleep(1.0)
            stuck = time.monotonic() - self.last
            if stuck > STALL_SECONDS and not self.warned:
                self.warned = True
                log(f"STUCK: nothing has happened for {stuck:.0f} s while {self.stage}.")
                log("Where the program is stuck (send this to whoever is helping you):")
                frame = sys._current_frames().get(threading.main_thread().ident)
                if frame is not None:
                    print("".join(traceback.format_stack(frame)), file=sys.stderr, flush=True)


faulthandler.enable()  # a crash inside a native library (OpenCV, MediaPipe, LiteRT) prints where it happened
WATCHDOG = Watchdog()
log(f"Python {platform.python_version()} on {platform.platform()}, OpenCV {cv2.__version__}, NumPy {np.__version__}")
log("loading ...")

sys.path[:0] = [os.path.join(ROOT, "face_lines"), os.path.join(ROOT, "mask_parts")]
for _folder, _file in (("face_lines", "main.py"), ("mask_parts", "mask.py")):
    if not os.path.exists(os.path.join(ROOT, _folder, _file)):
        raise SystemExit(f"Missing {os.path.join(ROOT, _folder)}: portrait needs the face_lines and mask_parts "
                         "folders next to the portrait folder (clone the whole repo).")

import feature_maps  # noqa: E402  portrait/feature_maps.py
import mask  # noqa: E402  mask_parts/mask.py
import widths  # noqa: E402  face_lines/widths.py


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lines = _load("face_lines_main", os.path.join(ROOT, "face_lines", "main.py"))  # face_lines/main.py

CAMERA_INDEX = 0  # the grid; ai-portrait and human-portrait set their own (CAMERA_INDEX in their main.py)
CAMERA_SIZE = (1280, 720)
SMOOTHING = 0.5  # landmark smoothing shared by all three: 0 = raw, closer to 1 = steadier but laggier
POSE_SMOOTHING = 0.6
WINDOW = "portrait"
WINDOW_WIDTH = 1920  # starting window width; the grid scales to fit
LABELS = ["what the model finds", "edited + chalk", "hand drawn"]

# Top left: a box and label around each thing the landmark model locates, like
# an object detector. (name, landmark indices); "right" / "left" are your own.
FEATURES = [
    ("right eyebrow", mask.PARTS["eyebrow_right"]["landmarks"][:10]),
    ("left eyebrow", mask.PARTS["eyebrow_left"]["landmarks"][:10]),
    ("right eye", mask.PARTS["eye_right"]["landmarks"]),
    ("left eye", mask.PARTS["eye_left"]["landmarks"]),
    ("right iris", list(range(468, 473))),
    ("left iris", list(range(473, 478))),
    ("nose", mask.PARTS["nose"]["landmarks"][2:]),  # from below the bridge
    ("lips", mask.PARTS["lips"]["landmarks"]),
    ("right cheek", [50, 101, 36, 205, 187, 123, 117, 118, 119]),
    ("left cheek", [280, 330, 266, 425, 411, 352, 346, 347, 348]),
    ("chin", mask.PARTS["chin"]["landmarks"]),
]
BOX_COLOR = (255, 255, 255)
BOX_PAD = 6  # pixels around each feature's landmarks
BOX_FONT = 0.7
BOX_THICK = 2
MESH_INK = 0.35  # bottom middle: how bright the mesh is next to the lines (0..1)
MESH = np.array([(c.start, c.end) for c in mask.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION])


def _triangles(edges: np.ndarray) -> np.ndarray:
    """The mesh's triangles: every 3 landmarks that are all joined to each other."""
    adj: dict[int, set[int]] = {}
    for a, b in edges:
        adj.setdefault(int(a), set()).add(int(b))
        adj.setdefault(int(b), set()).add(int(a))
    tris = {tuple(sorted((int(a), int(b), c))) for a, b in edges for c in adj[int(a)] & adj[int(b)]}
    return np.array(sorted(tris), np.int32)


def _rings(tris: np.ndarray) -> np.ndarray:
    """How many triangles in from the edge of the mesh each triangle is, scaled
    0 (outer edge) .. 1 (middle of the face)."""
    oval = mask.vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL
    outline = {v for c in oval for v in (c.start, c.end)}  # the face's outer edge
    ring = np.full(len(tris), -1)
    reached, depth = set(outline), 0
    while (ring < 0).any():
        new = [i for i in range(len(tris)) if ring[i] < 0 and reached & set(tris[i].tolist())]
        if not new:
            break
        ring[new] = depth
        for i in new:
            reached |= set(tris[i].tolist())
        depth += 1
    ring[ring < 0] = depth
    return ring / max(ring.max(), 1)


TRIANGLES = _triangles(MESH)  # (854, 3)
RINGS = _rings(TRIANGLES)
# Bottom middle: each triangle filled with the average of the camera under it.
# When the head angle changes they're cleared and fill back in from the outside
# of the face to the middle, one ring of triangles every this many seconds.
RING_SECONDS = 0.15
N_RINGS = len(np.unique(RINGS))

# Machine-vision panel: which depth level (0 = shallowest of feature_maps.LEVELS)
# is shown each step, and how long each step lasts. Loops forever; each step
# shows one random filter from that depth.
DEPTH_SEQUENCE = [0, 1, 2, 3, 4, 3, 2, 1]
DEPTH_SECONDS = 1.0

# Photo collage: when the head angle changes, the pieces are cleared and laid
# back on one at a time (biggest first), one every this many seconds.
PIECE_SECONDS = 0.07
PHOTO_DOT_COLOR = (255, 255, 255)  # the landmark dots on the photo pieces
PHOTO_BORDER = 2  # width of the white frame around each photo piece (0 = none)


def label(img: np.ndarray, s: str) -> None:
    cv2.putText(img, s, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)


def tag(img: np.ndarray, x0: int, y0: int, y1: int, text: str, below: bool = False) -> None:
    """A detector-style name tab on a box's top (or bottom) edge."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, BOX_FONT, BOX_THICK)
    ty = y1 + th + base + 4 if below else y0 - base - 3
    top = ty - th - 3
    cv2.rectangle(img, (x0 - 1, top), (x0 + tw + 6, ty + base), BOX_COLOR, -1)
    cv2.putText(img, text, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, BOX_FONT, (0, 0, 0), BOX_THICK, cv2.LINE_AA)


def detections(img: np.ndarray, lm: np.ndarray, pose, count: int | None = None) -> None:
    """Top left: boxes and labels on the face and each feature the model finds.
    count: only the first this many (the face, then FEATURES in order)."""
    boxes = [(lm[:468].min(0), lm[:468].max(0), f"face  yaw {pose[0]:+.0f}  pitch {pose[1]:+.0f}", False)]
    for name, ids in FEATURES:
        p = lm[ids]
        boxes.append((p.min(0) - BOX_PAD, p.max(0) + BOX_PAD, name,
                      "iris" in name or "cheek" in name or name == "chin"))
    boxes = [(*np.floor(a).astype(int), *np.ceil(b).astype(int), name, below) for a, b, name, below in boxes[:count]]
    for x0, y0, x1, y1, _, _ in boxes:  # all boxes first, so no box line crosses a label
        cv2.rectangle(img, (x0, y0), (x1, y1), BOX_COLOR, BOX_THICK, cv2.LINE_AA)
    for x0, y0, x1, y1, name, below in boxes:
        tag(img, x0, y0, y1, name, below)


def mesh_fill(img: np.ndarray, src: np.ndarray, pts: np.ndarray, progress: float) -> np.ndarray:
    """Fill each mesh triangle on img with the average of src under it. progress
    0..1: how far the fill has spread from the outside of the face to the middle."""
    h, w = img.shape[:2]
    tri = np.round(pts[TRIANGLES]).astype(np.int32)  # (n, 3, 2)
    show = np.nonzero(RINGS <= progress * 1.0001)[0]  # the triangles filled so far (returned)
    if not len(show):
        return show
    # Only work in the box around the face.
    x0, y0 = np.clip(tri[show].reshape(-1, 2).min(0), 0, [w, h])
    x1, y1 = np.clip(tri[show].reshape(-1, 2).max(0) + 1, 0, [w, h])
    if x1 <= x0 or y1 <= y0:
        return show
    # Label image: which triangle each pixel belongs to (0 = none).
    labels = np.zeros((y1 - y0, x1 - x0), np.uint16)
    off = np.array([x0, y0], np.int32)
    for i in show:
        cv2.fillConvexPoly(labels, tri[i] - off, int(i) + 1)
    n = len(TRIANGLES) + 1
    flat = labels.ravel()
    roi = src[y0:y1, x0:x1]
    count = np.maximum(np.bincount(flat, minlength=n), 1)
    if roi.ndim == 2:  # one channel (grey): one sum
        lut = (np.bincount(flat, weights=roi.ravel(), minlength=n) / count).astype(np.uint8)[:, None]
    else:
        lut = np.stack([np.bincount(flat, weights=roi[..., c].ravel(), minlength=n) / count
                        for c in range(roi.shape[2])], 1).astype(np.uint8)
    inside = labels > 0
    img[y0:y1, x0:x1][inside] = lut[labels[inside]]
    return show


def mesh_view(img: np.ndarray, grey1: np.ndarray, pts: np.ndarray, strokes, yaw: float, progress: float) -> None:
    """Bottom middle: the mesh triangles filled (from the outside in, up to
    progress 0..1) with the average of grey1 (one-channel camera) under them,
    the filled triangles' edges, and the plain MediaPipe lines on top."""
    h, w = img.shape[:2]
    filled = mesh_fill(img, grey1, pts, progress)
    plain = np.zeros((h, w), np.uint8)
    mesh = np.round(pts[TRIANGLES[filled]]).astype(np.int32)  # only the filled triangles' edges
    cv2.polylines(plain, list(mesh), True, int(255 * MESH_INK), 1, cv2.LINE_AA)
    lines.draw_lines(plain, pts, strokes, {}, yaw)  # no profiles = even width
    lines.composite(img, plain.astype(np.float32) / 255.0)


def to_grey(frame: np.ndarray) -> np.ndarray:
    """The camera in black and white (still 3 channels)."""
    return cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def grey_photo_mask() -> "mask.Mask":
    """The reference photo pieces (mask_parts sheets) as a Mask, in black and white."""
    photos = mask.Mask(source="photos")
    for v in photos.variants.values():
        for var in v.values():
            var.rgb = np.repeat(cv2.cvtColor(var.rgb, cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
    return photos


def follow(held, lm_s):
    """Same mask pieces as last tick, moved to where the face is now."""
    angle, prev = held
    return angle, [(p, var, mask.similarity(var.src, lm_s[var.ids])) for p, var, _ in prev]


class Tracker:
    """Smoothed landmarks and head pose, shared by all the views."""

    def __init__(self) -> None:
        self.lm = self.pose = None

    def update(self, found):
        """found: mask.detect()'s result or None. Returns (landmarks, pose) smoothed, or None."""
        if found is None:
            self.lm = self.pose = None
            return None
        lm, pose = found
        pose = np.array(pose)
        self.lm = lm if self.lm is None else SMOOTHING * self.lm + (1 - SMOOTHING) * lm
        self.pose = pose if self.pose is None else POSE_SMOOTHING * self.pose + (1 - POSE_SMOOTHING) * pose
        return self.lm, self.pose


class CameraError(Exception):
    """The camera can't be opened or stopped sending pictures (message says what to check)."""


CAMERA_WAIT = 5.0  # seconds to wait for a picture before giving up on a camera


def camera_help(index: int) -> str:
    if sys.platform == "win32":
        privacy = ("Windows: Settings > Privacy & security > Camera: turn on 'Camera access' and\n"
                   "    'Let desktop apps access your camera'.")
    elif sys.platform == "darwin":
        privacy = "Mac: System Settings > Privacy & Security > Camera: allow the Terminal / app you run this from."
    else:
        privacy = "Check that your user can use the camera (e.g. is in the 'video' group)."
    return ("Things to check:\n"
            "  - Close other apps that may be using the camera (Zoom, Teams, Discord, OBS, the Camera app,\n"
            "    a browser tab with a video call). Only one app can use it at a time.\n"
            f"  - {privacy}\n"
            f"  - Wrong camera? Change CAMERA_INDEX (now {index}) in this version's main.py.")


def open_camera(index: int) -> cv2.VideoCapture:
    """Open the camera and wait for its first picture, trying each camera driver
    in turn. On Windows, DirectShow first: OpenCV's default (Media Foundation) can
    hang or give no picture on some cameras."""
    if sys.platform == "win32":
        backends = [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)]
    else:
        backends = [("default driver", cv2.CAP_ANY)]
    tried = []
    for name, api in backends:
        log(f"opening camera {index} ({name}) ...")
        WATCHDOG.step(f"opening camera {index} with {name}")
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            tried.append(f"{name}: could not open camera {index}")
            cap.release()
            continue
        if api == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # MJPG: full size at full speed on DirectShow
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        start, frame = time.monotonic(), None
        while time.monotonic() - start < CAMERA_WAIT:
            WATCHDOG.step(f"waiting for the first picture from camera {index} ({name})")
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            frame = None
            time.sleep(0.05)
        if frame is not None:
            log(f"camera {index} is on ({name}, {frame.shape[1]} x {frame.shape[0]})")
            return cap
        tried.append(f"{name}: camera {index} opened but sent no picture for {CAMERA_WAIT:.0f} s")
        cap.release()
    raise CameraError(f"Could not get a picture from camera {index}.\nTried:\n"
                      + "".join(f"  - {t}\n" for t in tried) + camera_help(index))


def camera_loop(app, window: str, window_size: tuple[int, int], camera: int = CAMERA_INDEX) -> None:
    """Run app.render(mirrored frame, found, now) on the webcam until Q / Esc.
    Keys: H app.show_camera, L app.show_labels, F fullscreen, anything else to
    app.on_key(key) if it has one."""
    log("starting MediaPipe face landmarker ...")
    WATCHDOG.step("starting MediaPipe face landmarker")
    landmarker = mask.make_landmarker(video=True)
    index = camera
    cap = open_camera(index)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *window_size)
    fullscreen = False
    last_ts, t0 = -1, time.monotonic()
    lost_since = None  # when the camera stopped sending pictures
    frames = 0
    try:
        while True:
            WATCHDOG.step("reading a picture from the camera")
            ok, raw = cap.read()
            if not ok or raw is None:
                cv2.waitKey(1)  # keep the window responsive while waiting
                lost_since = lost_since or time.monotonic()
                if time.monotonic() - lost_since > CAMERA_WAIT:
                    raise CameraError(f"Camera {index} stopped sending pictures (unplugged, or another app took it?).\n"
                                      + camera_help(index))
                time.sleep(0.01)
                continue
            lost_since = None
            WATCHDOG.step("drawing a frame")
            now = time.monotonic() - t0
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts
            found = mask.detect(landmarker, raw, ts)  # landmarks in mirrored pixels, (yaw, pitch, roll)
            cv2.imshow(window, app.render(cv2.flip(raw, 1), found, now))
            frames += 1
            if frames == 1:
                log("running. Keys: Q / Esc quit, F fullscreen, H hide camera, L labels.")

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("h"):
                app.show_camera = not app.show_camera
            elif key == ord("l"):
                app.show_labels = not app.show_labels
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key != 255 and hasattr(app, "on_key"):
                app.on_key(key, now)
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


class Portrait:
    """Draws the six panels for one camera frame."""

    def __init__(self) -> None:
        self.vision = feature_maps.FeatureMaps()
        self.step = None  # machine vision: (step number, filter shown)
        self.drawn = mask.Mask()
        self.photos = grey_photo_mask()  # the photo pieces in black and white, like the camera
        self.held_photos = None  # photo collage: same as held
        self.reveal = True  # lay the pieces on one by one (off for single-image previews)
        self.reveal_start = 0.0  # photo collage: when the pieces started being laid on again
        self.profiles = widths.load_profiles()
        self.chalk = None
        self.lm_s = self.pose_s = None
        self.held = None  # hand-drawn mask: (angle, placements), re-picked at mask.MASK_FPS
        self.next_tick = 0.0
        self.show_camera, self.show_labels = True, False

    def render(self, frame: np.ndarray, found, now: float) -> np.ndarray:
        """frame: the mirrored camera image. found: mask.detect()'s result or None."""
        h, w = frame.shape[:2]
        # The camera shows in black and white, and so do the photo pieces (see __init__).
        # (The models still get the color frame.)
        grey = to_grey(frame)
        base = grey if self.show_camera else np.zeros_like(frame)
        panels = [base.copy(), base.copy(), base.copy()]
        step = int(now / DEPTH_SECONDS)
        depth = DEPTH_SEQUENCE[step % len(DEPTH_SEQUENCE)]
        vision = base.copy()
        collage = base.copy()
        meshed = base.copy()
        if found is None:
            self.lm_s = self.pose_s = self.held = self.held_photos = None
        else:
            lm, pose = found
            pose = np.array(pose)
            self.lm_s = lm if self.lm_s is None else SMOOTHING * self.lm_s + (1 - SMOOTHING) * lm
            self.pose_s = pose if self.pose_s is None else POSE_SMOOTHING * self.pose_s + (1 - POSE_SMOOTHING) * pose
            lm_s, pose_s = self.lm_s, self.pose_s
            yaw = float(pose_s[0])
            pts = lm_s.astype(np.float32)

            # Top left: what the model finds.
            detections(panels[0], lm_s, pose_s)

            # Top middle: the lines with the thickness edits, in chalk.
            strokes = lines.build_strokes(pts, yaw)
            edited = np.zeros((h, w), np.uint8)
            lines.draw_lines(edited, pts, strokes, self.profiles, yaw)
            if self.chalk is None or self.chalk.size != (h, w):
                self.chalk = lines.Chalk(h, w)
            self.chalk.apply(panels[1], edited, now)

            # Right: the hand-drawn mask. Drawings are re-picked at most
            # MASK_FPS times a second and follow the face every frame.
            # Bottom right: the same, with the reference photo crops.
            if self.held is None or now >= self.next_tick:
                self.next_tick = now + 1.0 / mask.MASK_FPS
                self.held = self.drawn.placements(lm_s, pose_s[0], pose_s[1])
                old = self.held_photos
                self.held_photos = self.photos.placements(lm_s, pose_s[0], pose_s[1])
                if old is None or old[0] != self.held_photos[0]:  # new angle (or face just found): start over
                    self.reveal_start = now
            else:
                self.held = follow(self.held, lm_s)
                self.held_photos = follow(self.held_photos, lm_s)
            mask.Mask.draw(panels[2], self.held[1])
            laid = int((now - self.reveal_start) / PIECE_SECONDS) if self.reveal else None  # pieces on so far
            mask.Mask.draw(collage, self.held_photos[1][:laid], dots=True, dot_color=PHOTO_DOT_COLOR,
                           border=PHOTO_BORDER)

            # Bottom middle: the mesh, each triangle the average of the camera
            # under it (filling in from the outside after an angle change), with
            # the mesh edges and the plain MediaPipe lines on top.
            ring = int((now - self.reveal_start) / RING_SECONDS)  # rings filled so far, minus one
            progress = min(1.0, ring / (N_RINGS - 1)) if self.reveal else 1.0
            mesh_view(meshed, grey[..., 0], pts, strokes, yaw, progress)

            # Bottom left: the landmark network's feature maps. It runs on the
            # unmirrored image, like MediaPipe; view() mirrors it back.
            lm_raw = lm_s.copy()
            lm_raw[:, 0] = w - lm_raw[:, 0]
            self.vision.run(cv2.flip(frame, 1), lm_raw)
            if self.step is None or self.step[0] != step:  # new step: pick a filter
                self.step = (step, random.choice(self.vision.active_filters(depth)))
            vision = self.vision.view(depth, self.step[1], (w, h), background=base)

        bottom = [vision, meshed, collage]
        if self.show_labels:
            for img, s in zip(panels, LABELS):
                label(img, s)
            fh, fw, n = feature_maps.LEVELS[depth]
            filt = f"filter {self.step[1] + 1} of {n}" if self.step else f"{n} filters"
            label(bottom[1], "MediaPipe lines + mesh")
            label(bottom[2], "reference photos")
            label(bottom[0], f"machine vision  depth {depth + 1}/{len(feature_maps.LEVELS)}  {filt}, {fw}x{fh} px")
        return np.vstack([np.hstack(panels), np.hstack(bottom)])


def run_image(path: str) -> None:
    """Preview on a still photo (treated as already mirrored); saves *_portrait.png next to it."""
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Can't read {path}")
    portrait = Portrait()
    portrait.show_labels = True
    portrait.reveal = False
    with mask.make_landmarker(video=False) as lmk:
        found = mask.detect(lmk, cv2.flip(frame, 1), None)
    if found is None:
        raise SystemExit("No face found in the image.")
    out = os.path.splitext(path)[0] + "_portrait.png"
    cv2.imwrite(out, portrait.render(frame, found, 0.0))
    print(f"saved {out}")


def report(message: str) -> None:
    """Print a problem clearly and save it to ERROR_LOG."""
    bar = "=" * 72
    text = f"{bar}\nportrait stopped with a problem:\n\n{message.rstrip()}\n{bar}\n"
    print("\n" + text, file=sys.stderr, flush=True)
    try:
        with open(ERROR_LOG, "w", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  Python {platform.python_version()} on "
                    f"{platform.platform()}, OpenCV {cv2.__version__}\n  command: {' '.join(sys.argv)}\n\n{text}")
        print(f"(Saved to {ERROR_LOG})", file=sys.stderr, flush=True)
    except OSError:
        pass


def run_main(main, name: str) -> None:
    """Run main(); if anything goes wrong, say what in plain words (and save it)."""
    log(f"{name}: starting")
    try:
        main()
        log(f"{name}: closed")
    except KeyboardInterrupt:
        log(f"{name}: stopped (Ctrl+C)")
    except CameraError as e:
        report(str(e))
        sys.exit(1)
    except SystemExit as e:
        if e.code not in (None, 0):
            report(str(e.code))
            sys.exit(1)
    except Exception:
        report(f"Unexpected error while {WATCHDOG.stage}:\n\n{traceback.format_exc()}")
        sys.exit(1)


if __name__ == "__main__":  # (python main.py without --image runs both apps: run_both() at the top)
    run_main(lambda: run_image(sys.argv[2]), "portrait (image)")
