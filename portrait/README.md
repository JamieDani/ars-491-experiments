# portrait

A 2 × 3 grid of mirrors of you, each a different way of drawing or seeing the face:

| | Left | Middle | Right |
|---|---|---|---|
| **Top** | what the model finds: a labelled box around your face and each feature it locates (eyes, irises, eyebrows, nose, lips, cheeks, chin) | the same lines with your painted thickness edits and the chalk pastel texture | the hand-drawn mask (`mask_parts`) |
| **Bottom** | machine vision: your face as the filters inside MediaPipe's landmark network see it | MediaPipe lines (`face_lines`), plain and even width, over the full face mesh; each mesh triangle is filled with the average of the camera under it, and after a head-angle change the triangles (fill and mesh lines together) appear from the edge of the face to the middle | reference photos: the same mask, made of the photo crops from the drawing sheets (`mask_parts/parts/<part>/sheet.png`), each part picked by head angle and eye / mouth openness and placed over that part of your face, in black and white, each with a straight white border and white landmark dots; when the head angle changes they're laid back on one by one |

## Machine vision panel

MediaPipe finds your 478 face points with a neural network (`face_landmarks_detector.tflite`, inside `face_landmarker.task`). It looks at a 256 × 256 crop of your face. Each layer runs a set of learned filters over the layer before it, and each filter makes a feature map: an image of where it found what it looks for. This panel runs that same model a second time on the same crop MediaPipe makes. It shows **one filter at a time**: your face as that one filter sees it, placed back where your face is so it lines up with the panel above.

Every second it moves one depth deeper or shallower, going 1 2 3 4 5 4 3 2 1 … and looping. At each step it picks a random filter from that depth, skipping filters that barely respond to your face:

| Depth | Filters to pick from | Map size | Looks like |
|---|---|---|---|
| 1 | 16 | 128 × 128 | edges and textures, still clearly you |
| 2 | 32 | 64 × 64 | coarser edges and shading |
| 3 | 64 | 32 × 32 | blobs where eyes, nostrils and mouth light up |
| 4 | 128 | 16 × 16 | abstract patches |
| 5 | 128 | 8 × 8 | an 8 × 8 grid of pixels, just before it becomes the 478 points |

These are the real model's activations, not a simulation. Checked on a photo, the network's own points from this crop land within about 2 px of MediaPipe's. Change the loop with `DEPTH_SEQUENCE` and `DEPTH_SECONDS` in `main.py`. The code is in `feature_maps.py`.

One camera and one MediaPipe FaceLandmarker feed everything. The drawing code is imported from `../face_lines` and `../mask_parts`, not copied. New thickness edits in `face_lines/widths.py` or new drawings split with `mask_parts/split_drawings.py` show up here automatically. Keep those folders next to this one.

## Run on Windows

1. Install Python 3.12 from [python.org](https://www.python.org/downloads/windows/). In the installer, tick **Add python.exe to PATH**.
2. Double-click **`setup.bat`** in this folder. It makes a virtual environment (`.venv`) here, activates it and installs everything in `requirements.txt`. You only need to do this once (run it again after `requirements.txt` changes).
3. Double-click one of these to start:
   - **`run_human.bat`**: human-portrait
   - **`run_ai.bat`**: ai-portrait
   - **`run_grid.bat`**: the 2 × 3 grid

`face_lines/` and `mask_parts/` must sit next to this folder (`..\face_lines`, `..\mask_parts`), because the drawing code comes from there. If Windows asks, allow camera access for Python under Settings > Privacy & security > Camera.

### Which camera number

To list your cameras with their numbers, open Command Prompt in this folder and run (after `setup.bat`):

```
.venv\Scripts\python.exe -c "from pygrabber.dshow_graph import FilterGraph; [print(i, n) for i, n in enumerate(FilterGraph().get_input_devices())]"
```

It prints one line per camera, such as `0 Integrated Camera` and `1 USB Camera`. Use that number either way:

- for one run: `run_human.bat --camera 1` (same for `run_ai.bat` and `run_grid.bat`)
- always: change `CAMERA_INDEX = 0` near the top of `main.py`

## Run (Mac)

Uses the Python environment from `perceived`, plus `ai-edge-litert` (the TFLite runtime) for the machine-vision panel. It's already installed there. On another machine: `../perceived/.venv/bin/pip install ai-edge-litert`.

```bash
cd portrait
../perceived/.venv/bin/python main.py
../perceived/.venv/bin/python main.py --image photo.jpg   # preview on a still photo -> photo_portrait.png
```

| Key | Action |
|---|---|
| **H** | hide / show the camera (drawings on black) |
| **L** | labels on / off |
| **F** | fullscreen |
| **Q** / **Esc** | quit |

Settings at the top of `main.py`: `CAMERA_INDEX`, `SMOOTHING` (shared by all three panels), `WINDOW_WIDTH`. Line and chalk settings live in `face_lines/main.py`. Mask settings (like `MASK_FPS`) live in `mask_parts/mask.py`.

## ai-portrait and human-portrait

Two single-face versions that play their part of the grid as a sequence; see
[`ai-portrait/README.md`](ai-portrait/README.md) and
[`human-portrait/README.md`](human-portrait/README.md). Both reuse the drawing code
in this folder's `main.py`.
