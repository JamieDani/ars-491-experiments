"""What MediaPipe's face landmark network "sees": its feature maps, live.

MediaPipe's FaceLandmarker runs a neural network (face_landmarks_detector.tflite,
inside face_landmarker.task) on a 256 x 256 crop of the face. Every layer of that
network runs a set of learned filters over the layer before, and each filter
makes a feature map: an image of where it found what it looks for. Early layers
are big maps of edges and textures; each stage halves the size and doubles the
number of filters, until the maps are a few pixels of pure abstraction just
before the network outputs the 478 landmarks.

MediaPipe doesn't expose these, so this runs the same model file a second time
with TensorFlow Lite (ai-edge-litert), on the same crop MediaPipe would make,
and keeps every layer's output. view() shows one filter's map at a time,
placed back over the face.
"""

from __future__ import annotations

import math
import os
import zipfile

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))
TASK_PATH = os.path.join(os.path.dirname(HERE), "mask_parts", "models", "face_landmarker.task")
MODEL_NAME = "face_landmarks_detector.tflite"

INPUT_SIZE = 256
CROP_SCALE = 1.5  # crop side = this x the landmarks' bounding box (MediaPipe's ROI margin)
EYE_R, EYE_L = 33, 263  # outer eye corners; the crop is rotated to make them level

# The depth levels shown, shallow to deep: the output of each stage of the
# network, as (height, width, filters). Found by scanning the model's layers.
LEVELS = [(128, 128, 16), (64, 64, 32), (32, 32, 64), (16, 16, 128), (8, 8, 128)]
LAST_BACKBONE_OP = 410  # later ops are the output heads; stage outputs are all before this

CONTRAST_SMOOTHING = 0.8  # per-filter brightness range is eased over frames so maps don't flicker
MIN_FILTER_STD = 0.15  # a filter counts as active if it varies at least this much (x the busiest one)


class FeatureMaps:
    def __init__(self) -> None:
        with zipfile.ZipFile(TASK_PATH) as z:
            model = z.read(MODEL_NAME)
        self.interp = Interpreter(model_content=model, experimental_preserve_all_tensors=True)
        self.interp.allocate_tensors()
        self.input_index = self.interp.get_input_details()[0]["index"]
        self.output_index = self.interp.get_output_details()[0]["index"]  # 478 x 3 landmarks, crop pixels
        self.level_tensors = self._find_levels()
        self.ranges: dict[int, np.ndarray] = {}  # level -> per-filter (lo, hi), smoothed
        self.maps: list[np.ndarray] | None = None
        self.crop: np.ndarray | None = None  # 2x3 affine: frame -> crop pixels

    def _find_levels(self) -> list[int]:
        """Tensor index of each LEVELS stage's last output (after its last residual add)."""
        shapes = {d["index"]: tuple(int(v) for v in d["shape"]) for d in self.interp.get_tensor_details()}
        found = {}
        for op in self.interp._get_ops_details():
            if op["index"] >= LAST_BACKBONE_OP or op["op_name"] != "ADD":
                continue
            for t in op["outputs"]:
                s = shapes.get(t)
                if s and len(s) == 4 and s[1:] in LEVELS:
                    found[s[1:]] = t  # keep the last one
        missing = [lv for lv in LEVELS if lv not in found]
        if missing:
            raise SystemExit(f"Couldn't find layers {missing} in {MODEL_NAME}")
        return [found[lv] for lv in LEVELS]

    @staticmethod
    def crop_transform(landmarks: np.ndarray) -> np.ndarray:
        """2x3 affine from frame pixels to the model's 256 x 256 input: a square
        around the face, CROP_SCALE x its size, rotated so the eyes are level."""
        d = landmarks[EYE_L] - landmarks[EYE_R]
        angle = math.atan2(d[1], d[0])
        c, s = math.cos(-angle), math.sin(-angle)
        rot = np.array([[c, -s], [s, c]])
        center = (landmarks.min(0) + landmarks.max(0)) / 2
        local = (landmarks - center) @ rot.T  # landmarks in the eye-level frame
        side = CROP_SCALE * float(np.max(local.max(0) - local.min(0)))
        center = center + (local.min(0) + local.max(0)) / 2 @ rot  # recenter in the rotated frame
        k = INPUT_SIZE / side
        m = np.zeros((2, 3))
        m[:, :2] = k * rot
        m[:, 2] = INPUT_SIZE / 2 - m[:, :2] @ center
        return m

    def run(self, frame_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """Run the network on the face. frame_bgr and landmarks must be unmirrored
        (as the camera sees it), like MediaPipe's input. Returns the network's
        own 478 landmarks in frame pixels (for checking the crop)."""
        self.crop = self.crop_transform(landmarks)
        img = cv2.warpAffine(frame_bgr, self.crop, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255.0
        self.interp.set_tensor(self.input_index, x)
        self.interp.invoke()
        self.maps = [self.interp.get_tensor(t)[0] for t in self.level_tensors]
        pts = self.interp.get_tensor(self.output_index).reshape(-1, 3)[:, :2]
        inv = cv2.invertAffineTransform(self.crop)
        return pts @ inv[:, :2].T + inv[:, 2]

    def _normalized(self, level: int) -> np.ndarray:
        """The level's maps scaled 0..1 per filter (2nd..98th percentile, eased over frames)."""
        fmap = self.maps[level]
        n = fmap.shape[2]
        rng = np.percentile(fmap.reshape(-1, n), [2, 98], axis=0)  # (2, C)
        prev = self.ranges.get(level)
        rng = rng if prev is None else CONTRAST_SMOOTHING * prev + (1 - CONTRAST_SMOOTHING) * rng
        self.ranges[level] = rng
        return np.clip((fmap - rng[0]) / np.maximum(rng[1] - rng[0], 1e-6), 0, 1)

    def active_filters(self, level: int) -> list[int]:
        """Filters that respond to this face (not flat), so a random pick shows something."""
        fmap = self.maps[level]
        std = fmap.reshape(-1, fmap.shape[2]).std(axis=0)
        active = [i for i in range(len(std)) if std[i] > MIN_FILTER_STD * std.max()]
        return active or list(range(len(std)))

    def view(self, level: int, filt: int, size: tuple[int, int], background: np.ndarray | None = None) -> np.ndarray:
        """One filter's feature map, placed back over the face where the crop came
        from, mirrored like the other panels. Greyscale BGR of size (w, h); outside
        the crop it's background (a BGR image of that size), or black."""
        w, h = size
        if background is None:
            background = np.zeros((h, w, 3), np.uint8)
        if self.maps is None or self.crop is None:
            return background.copy()
        fm = self._normalized(level)[:, :, filt].astype(np.float32)
        k = INPUT_SIZE / fm.shape[0]  # crop pixels per map pixel
        to_crop = np.array([[k, 0, (k - 1) / 2], [0, k, (k - 1) / 2], [0, 0, 1]])
        to_frame = np.vstack([cv2.invertAffineTransform(self.crop), [0, 0, 1]])
        mirror = np.array([[-1, 0, w - 1], [0, 1, 0], [0, 0, 1]])
        m = (mirror @ to_frame @ to_crop)[:2]
        # Hard pixel edges, so deep layers show as the few pixels they are.
        img = cv2.warpAffine(fm, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=-1)
        out = background.copy()
        inside = img >= 0  # the map's square; -1 is outside it
        out[inside] = (img[inside] * 255).astype(np.uint8)[:, None]
        return out
