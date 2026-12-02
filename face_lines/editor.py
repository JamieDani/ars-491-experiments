"""On-screen thickness editor: a toolbar plus a brush you drag over lines.

Pick Thicken or Thin, then click and drag over a line. Holding the brush in one
place keeps building up the change. Freeze holds the current frame still so
you can paint without chasing your own face.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

BRUSH_RATE = 1.5  # thickness multiplier added per second at the brush center
BRUSH_SIZES = (8, 12, 18, 26, 36, 50, 70)  # brush radius steps, in pixels
UNDO_LIMIT = 50

FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 0.5
PAD = 8
THICKEN_COLOR = (60, 170, 255)  # BGR orange
THIN_COLOR = (255, 170, 60)  # BGR blue


class Editor:
    BUTTONS = [
        ("thicken", "Thicken"),
        ("thin", "Thin"),
        ("smaller", "Brush -"),
        ("bigger", "Brush +"),
        ("freeze", "Freeze"),
        ("undo", "Undo"),
        ("reset", "Reset"),
        ("export", "Export"),
    ]

    def __init__(self, profiles: dict[str, np.ndarray]) -> None:
        self.profiles = profiles
        self.tool: str | None = None  # "thicken", "thin" or None
        self.size_i = 2
        self.frozen = False
        self.visible = True
        self.cursor: tuple[int, int] | None = None
        self.painting = False
        self.undo_stack: list[dict[str, np.ndarray]] = []
        self.message = ""
        self.message_until = 0.0
        self.export_requested = False
        self.rects: dict[str, tuple[int, int, int, int]] = {}
        self._layout()

    @property
    def radius(self) -> int:
        return BRUSH_SIZES[self.size_i]

    def _layout(self) -> None:
        x, y = PAD, PAD
        for key, label in self.BUTTONS:
            (tw, th), _ = cv2.getTextSize(label, FONT, TEXT_SCALE, 1)
            w, h = tw + 2 * PAD, th + 2 * PAD
            self.rects[key] = (x, y, w, h)
            x += w + 4

    def _hit(self, x: int, y: int) -> str | None:
        if not self.visible:
            return None
        for key, (bx, by, bw, bh) in self.rects.items():
            if bx <= x < bx + bw and by <= y < by + bh:
                return key
        return None

    def flash(self, text: str, seconds: float = 3.0) -> None:
        self.message = text
        self.message_until = time.monotonic() + seconds

    # --- actions (buttons and keys) ---

    def press(self, key: str) -> None:
        if key in ("thicken", "thin"):
            self.tool = None if self.tool == key else key
        elif key == "smaller":
            self.size_i = max(0, self.size_i - 1)
        elif key == "bigger":
            self.size_i = min(len(BRUSH_SIZES) - 1, self.size_i + 1)
        elif key == "freeze":
            self.frozen = not self.frozen
        elif key == "undo":
            if self.undo_stack:
                self._restore(self.undo_stack.pop())
                self.flash("Undone")
            else:
                self.flash("Nothing to undo")
        elif key == "reset":
            self._push_undo()
            self.profiles.clear()
            self.flash("All lines back to normal thickness (Undo to bring edits back)")
        elif key == "export":
            self.export_requested = True

    def _push_undo(self) -> None:
        self.undo_stack.append({k: v.copy() for k, v in self.profiles.items()})
        del self.undo_stack[:-UNDO_LIMIT]

    def _restore(self, snapshot: dict[str, np.ndarray]) -> None:
        self.profiles.clear()
        self.profiles.update(snapshot)

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self._hit(x, y)
            if hit:
                self.press(hit)
            elif self.tool:
                self._push_undo()
                self.painting = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.painting = False

    def brush_amount(self, dt: float) -> float:
        """Thickness change to apply this frame (0 if not painting)."""
        if not (self.painting and self.tool and self.cursor) or self._hit(*self.cursor):
            return 0.0
        sign = 1.0 if self.tool == "thicken" else -1.0
        return sign * BRUSH_RATE * min(dt, 0.1)

    # --- drawing ---

    def draw(self, frame: np.ndarray) -> None:
        if self.cursor and self.tool and not self._hit(*self.cursor):
            color = THICKEN_COLOR if self.tool == "thicken" else THIN_COLOR
            cv2.circle(frame, self.cursor, self.radius, color, 1, cv2.LINE_AA)
            cv2.circle(frame, self.cursor, 1, color, -1, cv2.LINE_AA)
        if not self.visible:
            return
        active = {self.tool, "freeze" if self.frozen else None}
        for key, label in self.BUTTONS:
            x, y, w, h = self.rects[key]
            if key in active:
                bg = THICKEN_COLOR if key == "thicken" else THIN_COLOR if key == "thin" else (90, 200, 90)
                fg = (20, 20, 20)
            else:
                bg, fg = (40, 40, 40), (235, 235, 235)
            cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (120, 120, 120), 1)
            (tw, th), _ = cv2.getTextSize(label, FONT, TEXT_SCALE, 1)
            cv2.putText(frame, label, (x + PAD, y + PAD + th), FONT, TEXT_SCALE, fg, 1, cv2.LINE_AA)

        y = max(r[1] + r[3] for r in self.rects.values()) + 20
        if time.monotonic() < self.message_until:
            status = self.message
        elif self.tool:
            status = f"{self.tool.capitalize()}: click and drag over a line   brush {self.radius}px"
        else:
            status = "Pick Thicken or Thin, then drag over a line   (H hides this menu)"
        cv2.putText(frame, status, (PAD + 1, y + 1), FONT, TEXT_SCALE, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, status, (PAD, y), FONT, TEXT_SCALE, (235, 235, 235), 1, cv2.LINE_AA)
