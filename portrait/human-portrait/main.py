"""human-portrait: how a person made the mask, replayed on your face.

It asks you to look in nine directions, in this order:

    look straight, look up, look down,
    look left, look left up, look left down,
    look right, look right up, look right down

Each time you hold the pose, the reference photos taken at that angle (the
crops the drawing sheets were made from) are laid on your face one by one,
then cleared for the next prompt. After the ninth, two timelapses play: the
portrait breakdowns being drawn (portraits_timelapse.mp4, about 20 s), then the
mask parts being drawn (timelapse.mp4, about 40 s; both made by
make_timelapse.py from portraits/ and videos/), and
then the finished hand-drawn mask stays on your face. If your face leaves the frame at any point, it starts over.

"left" / "right" are your own left / right, which on this mirrored screen is the
same side of the screen.

Usage:  python main.py
Keys:   R start over, H hide/show the camera, L step counter on/off,
        F fullscreen, Q / Esc quit.
"""

from __future__ import annotations

import importlib.util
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
mask = grid.mask

# (prompt, yaw, pitch): yaw + = your right, pitch + = up. These are angles the
# reference photos were taken at, so each prompt shows the photos from there.
STEPS = [
    ("look straight", 0, 0),
    ("look up", 0, 20),
    ("look down", 0, -20),
    ("look left", -30, 0),
    ("look left up", -30, 20),
    ("look left down", -30, -20),
    ("look right", 30, 0),
    ("look right up", 30, 20),
    ("look right down", 30, -20),
]
TOLERANCE = (12, 10)  # degrees (yaw, pitch). Straight: within this of 0. Turned: at least the target minus this.
HOLD_SECONDS = 0.3  # hold the pose this long before the photos go on
PIECE_SECONDS = grid.PIECE_SECONDS  # one photo piece laid on every this many seconds
SHOW_SECONDS = 1.0  # all pieces stay on this long before the next prompt
LOST_SECONDS = 0.5  # face out of frame this long = start over (short blips are ignored)

# Played between the last prompt and the mask, in this order: (phase name, file).
VIDEOS = [
    ("portraits", os.path.join(HERE, "portraits_timelapse.mp4")),
    ("timelapse", os.path.join(HERE, "timelapse.mp4")),
]

CAMERA_INDEX = 5  # which camera to use (0 = the first)
WINDOW = "human portrait"
PROMPT_SCALE = 2.0


def matches(pose, yaw: float, pitch: float) -> bool:
    for value, target, tol in zip(pose[:2], (yaw, pitch), TOLERANCE):
        ok = abs(value) <= tol if target == 0 else value * np.sign(target) >= abs(target) - tol
        if not ok:
            return False
    return True


class Video:
    """Plays a video file in real time: frame(t) is the frame t seconds in, or None once it's over."""

    def __init__(self, path: str) -> None:
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"Can't open {path}; run make_timelapse.py first")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.rewind()

    def rewind(self) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.index, self.last = -1, None

    def frame(self, t: float):
        target = int(t * self.fps)
        if target >= self.count:
            return None
        while self.index < target:
            if not self.cap.grab():
                return None
            self.index += 1
            if self.index == target:
                self.last = self.cap.retrieve()[1]
        return self.last


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """img scaled to fit w x h, centered on black."""
    k = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y : y + small.shape[0], x : x + small.shape[1]] = small
    return out


def prompt(img: np.ndarray, text: str) -> None:
    """Big centered text near the bottom."""
    h, w = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, PROMPT_SCALE, 4)
    org = ((w - tw) // 2, h - 60)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, PROMPT_SCALE, (0, 0, 0), 12, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, PROMPT_SCALE, (255, 255, 255), 4, cv2.LINE_AA)


class Human:
    def __init__(self) -> None:
        self.tracker = grid.Tracker()
        self.photos = grid.grey_photo_mask()
        self.drawn = mask.Mask()
        self.videos = {name: Video(path) for name, path in VIDEOS}
        self.show_camera, self.show_labels = True, False
        self.restart(0.0)

    def restart(self, now: float) -> None:
        self.step = 0  # index into STEPS; len(STEPS) = the final mask
        self.phase = "prompt"  # prompt -> build -> (next step) ... -> portraits -> timelapse -> final
        self.since = None  # when the current pose started matching
        self.start = now  # when the current build started
        self.held = None  # (angle, placements), re-picked at mask.MASK_FPS
        self.next_tick = 0.0
        self.lost_at = None

    def on_key(self, key: int, now: float) -> None:
        if key == ord("r"):
            self.restart(now)

    def pieces(self, lm, yaw: float, pitch: float, source, now: float):
        """Placements from source (the photos or the drawings), re-picked at MASK_FPS."""
        if self.held is None or now >= self.next_tick:
            self.next_tick = now + 1.0 / mask.MASK_FPS
            self.held = source.placements(lm, yaw, pitch)
        else:
            self.held = grid.follow(self.held, lm)
        return self.held[1]

    def play(self, name: str, now: float) -> None:
        self.phase, self.start = name, now
        self.videos[name].rewind()

    def render(self, frame: np.ndarray, found, now: float) -> np.ndarray:
        img = grid.to_grey(frame) if self.show_camera else np.zeros_like(frame)
        face = self.tracker.update(found)
        if face is None:
            if self.lost_at is None:
                self.lost_at = now
            if now - self.lost_at >= LOST_SECONDS and (self.step, self.phase) != (0, "prompt"):
                self.restart(now)
            if self.phase == "prompt":
                prompt(img, STEPS[self.step][0])
            return img
        self.lost_at = None
        lm, pose = face

        if self.phase == "prompt":
            text, yaw, pitch = STEPS[self.step]
            if not matches(pose, yaw, pitch):
                self.since = None
            elif self.since is None:
                self.since = now
            elif now - self.since >= HOLD_SECONDS:
                self.phase, self.start, self.held = "build", now, None
            if self.phase == "prompt":
                prompt(img, text)

        if self.phase == "build":
            _, yaw, pitch = STEPS[self.step]
            placed = self.pieces(lm, yaw, pitch, self.photos, now)  # the photos taken at this prompt's angle
            laid = int((now - self.start) / PIECE_SECONDS) + 1
            mask.Mask.draw(img, placed[:laid], dots=True, dot_color=grid.PHOTO_DOT_COLOR, border=grid.PHOTO_BORDER)
            if now - self.start >= len(placed) * PIECE_SECONDS + SHOW_SECONDS:
                self.step += 1
                self.phase, self.since, self.held = "prompt", None, None
                if self.step == len(STEPS):
                    self.play(VIDEOS[0][0], now)

        if self.phase in self.videos:
            shot = self.videos[self.phase].frame(now - self.start)
            if shot is not None:
                img = fit(shot, img.shape[1], img.shape[0])
            else:  # this video is over: the next one, or the mask
                names = [n for n, _ in VIDEOS]
                i = names.index(self.phase) + 1
                if i < len(names):
                    self.play(names[i], now)
                    img = fit(self.videos[self.phase].frame(0.0), img.shape[1], img.shape[0])
                else:
                    self.phase = "final"

        if self.phase == "final":
            mask.Mask.draw(img, self.pieces(lm, pose[0], pose[1], self.drawn, now))

        if self.show_labels:
            grid.label(img, self.phase if self.phase in (*self.videos, "final") else f"{self.step + 1} / {len(STEPS)}")
        return img


if __name__ == "__main__":
    def run() -> None:
        grid.log("loading the drawings, photos and timelapses ...")
        app = Human()
        grid.camera_loop(app, WINDOW, (grid.CAMERA_SIZE[0], grid.CAMERA_SIZE[1]), CAMERA_INDEX)

    grid.run_main(run, "human portrait")
