# ai-portrait

How the machine builds its picture of your face, step by step. Once it finds your face:

1. **filters**: all 368 filters of MediaPipe's face landmark network, in order, from the
   first layer (edges, textures) to the last (a few abstract pixels), each laid over
   your face as the square the network sees (about 30 s)
2. **faces**: 90 strangers' faces (AFLW2000-3D) flash by (0.15 s each) with the face mesh over them:
   10 looking straight, then 10 each up, down, left, left up, left down, right, right
   up, right down (the same order as human-portrait)
3. **boxes**: the face and each feature it locates get a box and label, one at a time
4. **mesh**: the face mesh fills in from the edge of your face to the middle, one ring
   of triangles at a time
5. **portrait**: the MediaPipe lines with the painted thickness edits, in chalk; this stays

If your face leaves the frame (for more than half a second), it starts over.

```bash
cd portrait/ai-portrait
../../perceived/.venv/bin/python main.py
```

Keys: **R** start over, **H** hide/show camera, **L** stage labels, **F** fullscreen, **Q** quit.

Tuning (top of `main.py`): `FILTER_SECONDS`, `FACE_SECONDS`, `BOX_SECONDS`, `HOLD_SECONDS`, `LOST_SECONDS`;
the ring speed is `RING_SECONDS` in `portrait/main.py`.

## The faces

`faces/` comes from **AFLW2000-3D** (2000 in-the-wild Flickr photos picked for their
wide range of head angles; Kaggle copy: [mohamedadlyi/aflw2000-3d](https://www.kaggle.com/datasets/mohamedadlyi/aflw2000-3d)).
`collect_faces.py` runs MediaPipe on every photo, sorts them by head angle into the
nine directions and keeps the 10 closest to each (turned ~30°, up / down ~20°, the
same angles as human-portrait):

```bash
../../perceived/.venv/bin/python collect_faces.py "path/to/AFLW2000"
```

Angles are measured from the dataset's typical face (MediaPipe reads straight-on
photos a few degrees "down"), and photos are also used mirrored (a face turned
right, flipped, is a face turned left). Licence note: the Kaggle copy is labelled
Apache 2.0, but AFLW's photos come from Flickr and the original dataset is released
for non-commercial research; fine for a student art piece, check before any
commercial use. (The first version used the gentler-angled Face Shape Dataset,
kaggle.com/datasets/niten19/face-shape-dataset; `collect_faces.py` works with either.)
