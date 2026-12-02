# human-portrait

How a person made the mask, replayed on your face.

It prompts, in order: **look straight, look up, look down, look left, look left up,
look left down, look right, look right up, look right down**. Each time you hold the
pose, the reference photos taken at that angle (the crops the drawing sheets were
made from, black and white, with white borders and landmark dots) are laid on your
face one by one, then cleared for the next prompt. After the ninth, two timelapses
play: the portrait breakdowns being drawn (about 20 s), then the mask parts being
drawn (about 40 s). Then the finished hand-drawn mask stays on your face. If your face leaves the frame (for more than
half a second), it starts over.

```bash
cd portrait/human-portrait
../../perceived/.venv/bin/python main.py
```

## The timelapses

`make_timelapse.py` makes both videos (black and white, first 3 s of every clip
dropped, `SKIP_SECONDS`):

- `portraits_timelapse.mp4` from `portraits/` (the portrait breakdowns), in file
  name order, joined and fitted to about 20 s
- `timelapse.mp4` from `videos/` (the mask parts, named after the parts, e.g.
  `eye_left 3.MP4`), in the order of `mask_parts/parts.py`, with the middle half of
  each cut out, joined and sped up to about 40 s

```bash
../../perceived/.venv/bin/python make_timelapse.py
```

Rerun it after adding or changing videos. Lengths and order are in `JOBS` at the
top of the script.

Keys: **R** start over, **H** hide/show camera, **L** step counter, **F** fullscreen, **Q** quit.

Tuning (top of `main.py`): `TOLERANCE` (how close to each pose counts), `HOLD_SECONDS`,
`SHOW_SECONDS` (how long the finished photos stay), `LOST_SECONDS`. The piece speed,
borders and dots come from `portrait/main.py` (`PIECE_SECONDS`, `PHOTO_BORDER`, `PHOTO_DOT_COLOR`).
