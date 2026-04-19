# Face Recognition — Design Spec
**Date:** 2026-04-18  
**Project:** WebcamWatch  
**Status:** Approved, awaiting implementation

---

## Summary

Add InsightFace-based face recognition to the WebcamWatch pipeline. When a person is detected, attempt to identify them against a user-maintained folder of reference images. The identity is injected into the LLM prompt and stored in the event log.

---

## Architecture

Two existing files change, one new file is added.

```
webcam_watch.py        — config additions, pipeline wiring, prompt change, DB insert
face_recognizer.py     — new: FaceRecognizer class, owns all InsightFace logic
known_faces\           — user-configured path outside the project dir
    Alice\
        1.jpg, 2.jpg, 3.jpg
    Bob\
        1.jpg, 2.jpg
```

**Pipeline flow:**
```
Motion → YOLO person detected → FaceRecognizer.identify(frame, boxes)
       → returns ["Alice", "Unknown"]
       → identity string built ("Alice and 1 unidentified person")
       → injected into LLM prompt
       → LLM describes scene with identity context
       → event logged to DB with person_name field
```

`FaceRecognizer` is instantiated once at startup alongside YOLO, loads all reference images, computes embeddings, and holds them in memory for the process lifetime.

---

## `face_recognizer.py`

### Class: `FaceRecognizer`

```python
class FaceRecognizer:
    def __init__(self, known_faces_dir: Path, threshold: float = 0.4)
    def identify(self, frame, yolo_boxes) -> list[str]
```

### `__init__` behaviour
- Walks `known_faces_dir` — each subfolder name is a person's identity
- Runs InsightFace on every reference image, extracts face embedding
- Averages all embeddings per person → one representative vector per identity
- Logs count of persons and images loaded at INFO level
- Uses InsightFace model `buffalo_l` (best accuracy; ~500 MB, auto-cached on first run)
- Runs on CPU (`ctx_id=-1`)

### `identify` behaviour
- For each YOLO bounding box: crop frame with 20px padding on each side (clamped to frame bounds)
- Run InsightFace face detection on crop
- If no face found in crop → return `"Unknown (no face)"`
- If face found → cosine similarity (dot product of L2-normalised embeddings) against all known embeddings
- Best match with similarity >= threshold → person's name
- Best match with similarity < threshold → `"Unknown"`
- Returns `list[str]`, one entry per YOLO box — handles multiple people in frame

### Threshold
Default `0.6` cosine similarity (higher = more similar; 1.0 = identical). Tunable via `FACE_THRESHOLD` in config block.

---

## Changes to `webcam_watch.py`

### Config block additions
```python
KNOWN_FACES_DIR = Path(r"C:\path\to\your\known_faces")  # set this
FACE_THRESHOLD = 0.6  # cosine similarity; raise to be stricter, lower to be more lenient
```

### Startup
```python
log.info("Loading face recogniser...")
recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
```

### Pipeline (inside cooldown block, after snapshot saved)
```python
names = recogniser.identify(frame, persons)
identity_str = build_identity_string(names)  # private helper in webcam_watch.py; see Identity String Logic section
b64 = encode_frame_base64(frame)
parsed, raw = call_llm(b64, identity_str)
```

### LLM prompt change
Identity context prepended to prompt:

```
"You are a security camera analyst. The following person(s) were detected: {identity_str}.
Analyze this image and respond ONLY with valid JSON, no markdown fences, no commentary. Schema: ..."
```

For unknown persons: `"1 unidentified person"`, `"2 unidentified persons"`, `"Alice and 1 unidentified person"`, etc.

### `save_event` change
- `person_name` parameter added — comma-separated string for multiple people (e.g. `"Alice, Unknown"`)
- Passed through to DB insert

---

## Database

### New column
```sql
ALTER TABLE events ADD COLUMN person_name TEXT;
```

### Migration strategy
`init_db()` runs the ALTER TABLE wrapped in try/except on every startup. Safe against existing databases with existing events — SQLite will raise if the column already exists, which is caught and ignored.

---

## Identity String Logic

| Detected names | Identity string |
|---|---|
| `["Alice"]` | `"Alice"` |
| `["Alice", "Alice"]` | `"Alice (2 detections)"` |
| `["Unknown"]` | `"1 unidentified person"` |
| `["Unknown", "Unknown"]` | `"2 unidentified persons"` |
| `["Alice", "Unknown"]` | `"Alice and 1 unidentified person"` |

---

## Dependencies

```
insightface
onnxruntime   # CPU backend for InsightFace
```

Install via:
```
pip install insightface onnxruntime
```

`buffalo_l` model weights (~500 MB) are downloaded automatically by InsightFace on first run and cached in `~/.insightface/`.

---

## Out of Scope

- Embedding cache to disk (not needed at 3–4 images per person)
- Adding/removing known persons at runtime (restart the service)
- Confidence score stored per event (name + threshold is sufficient for Phase 1)
- Phase 4 full implementation (face embedding DB, retention policies) — this is a fun prototype
