# Face Recognition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add InsightFace-based face recognition to the WebcamWatch pipeline — identified person names are injected into the LLM prompt and stored in the events DB.

**Architecture:** A new `FaceRecognizer` class in `face_recognizer.py` owns all InsightFace logic and exposes one method (`identify`). `webcam_watch.py` instantiates it at startup alongside YOLO and calls it inside the existing cooldown block. The DB gets a `person_name` column via a safe migration on startup.

**Tech Stack:** InsightFace (`buffalo_l` model), onnxruntime (CPU backend), existing OpenCV + Ultralytics stack.

---

## Task 1: Install dependencies

**Files:**
- No file changes — pip install only

- [ ] **Step 1: Activate venv and install**

```cmd
cd C:\MyFolder\Projects\WebcamWatch
venv\Scripts\activate.bat
pip install insightface onnxruntime
```

Expected output ends with `Successfully installed insightface-...` and `onnxruntime-...`

- [ ] **Step 2: Verify import works**

```cmd
python -c "from insightface.app import FaceAnalysis; print('OK')"
```

Expected: `OK`

- [ ] **Step 3: Commit**

```cmd
pip freeze > requirements.txt
git add requirements.txt
git commit -m "feat: add insightface and onnxruntime dependencies"
```

---

## Task 2: Create `face_recognizer.py`

**Files:**
- Create: `C:\MyFolder\Projects\WebcamWatch\face_recognizer.py`

- [ ] **Step 1: Create `face_recognizer.py` with full implementation**

```python
import cv2
import numpy as np
import logging
from pathlib import Path
from insightface.app import FaceAnalysis

log = logging.getLogger("webcam_watch")


class FaceRecognizer:
    def __init__(self, known_faces_dir: Path, threshold: float = 0.6):
        self._threshold = threshold
        self._known: list[tuple[str, np.ndarray]] = []

        self._app = FaceAnalysis(name="buffalo_l",
                                 providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=-1, det_size=(640, 640))

        self._load_known_faces(known_faces_dir)

    def _load_known_faces(self, known_faces_dir: Path) -> None:
        if not known_faces_dir.exists():
            log.warning(f"Known faces directory not found: {known_faces_dir}")
            return

        for person_dir in sorted(known_faces_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            name = person_dir.name
            embeddings = []
            for img_path in person_dir.iterdir():
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                faces = self._app.get(img)
                if faces:
                    embeddings.append(faces[0].embedding)

            if embeddings:
                mean_emb = np.mean(embeddings, axis=0)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                self._known.append((name, mean_emb))
                log.info(f"Loaded {len(embeddings)} image(s) for '{name}'")
            else:
                log.warning(f"No usable face images found for '{name}'")

        log.info(
            f"Face recogniser ready: {len(self._known)} known identity/identities"
        )

    def identify(self, frame: np.ndarray, yolo_boxes) -> list[str]:
        h, w = frame.shape[:2]
        names = []

        for xyxy in yolo_boxes.xyxy:
            x1, y1, x2, y2 = map(int, xyxy)
            x1 = max(0, x1 - 20)
            y1 = max(0, y1 - 20)
            x2 = min(w, x2 + 20)
            y2 = min(h, y2 + 20)
            crop = frame[y1:y2, x1:x2]

            faces = self._app.get(crop)
            if not faces:
                names.append("Unknown (no face)")
                continue

            emb = faces[0].embedding
            emb = emb / np.linalg.norm(emb)

            if not self._known:
                names.append("Unknown")
                continue

            similarities = [
                (name, float(np.dot(emb, known_emb)))
                for name, known_emb in self._known
            ]
            best_name, best_sim = max(similarities, key=lambda x: x[1])
            names.append(best_name if best_sim >= self._threshold else "Unknown")

        return names
```

- [ ] **Step 2: Smoke-test the import**

```cmd
python -c "from face_recognizer import FaceRecognizer; print('OK')"
```

Expected: `OK` (InsightFace will print its own init banner — that's fine)

- [ ] **Step 3: Commit**

```cmd
git add face_recognizer.py
git commit -m "feat: add FaceRecognizer class with InsightFace buffalo_l"
```

---

## Task 3: Update `webcam_watch.py` — config, DB migration, startup

**Files:**
- Modify: `C:\MyFolder\Projects\WebcamWatch\webcam_watch.py`

- [ ] **Step 1: Add import at top of file (after existing imports)**

Add after `from ultralytics import YOLO`:

```python
from face_recognizer import FaceRecognizer
```

- [ ] **Step 2: Add config entries**

In the `# ====== CONFIG ======` block, after `FPS_TARGET = 3`:

```python
KNOWN_FACES_DIR = Path(r"C:\path\to\your\known_faces")  # set this to your folder
FACE_THRESHOLD = 0.6  # cosine similarity; raise to be stricter, lower to be more lenient
```

- [ ] **Step 3: Update `init_db()` to migrate the person_name column**

Replace the existing `init_db()` function:

```python
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            person_count INTEGER,
            description TEXT,
            unusual_activity INTEGER,
            confidence REAL,
            snapshot_path TEXT,
            raw_response TEXT
        )
    """)
    conn.commit()
    try:
        conn.execute("ALTER TABLE events ADD COLUMN person_name TEXT")
        conn.commit()
    except sqlite3.OperationalError:
        pass  # column already exists
    return conn
```

- [ ] **Step 4: Instantiate FaceRecognizer at startup in `main()`**

After `yolo = YOLO("yolov8n.pt")`, add:

```python
    log.info("Loading face recogniser...")
    recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
```

- [ ] **Step 5: Verify the service still starts without error**

```cmd
python webcam_watch.py
```

Watch for `Face recogniser ready:` in the log output. Press Ctrl+C after confirming. If `KNOWN_FACES_DIR` doesn't exist yet, you'll see a warning — that's expected.

- [ ] **Step 6: Commit**

```cmd
git add webcam_watch.py
git commit -m "feat: wire FaceRecognizer into startup and DB migration"
```

---

## Task 4: Update `webcam_watch.py` — identity string, LLM prompt, pipeline

**Files:**
- Modify: `C:\MyFolder\Projects\WebcamWatch\webcam_watch.py`

- [ ] **Step 1: Add `build_identity_string()` helper**

Add after the `encode_frame_base64()` function:

```python
def build_identity_string(names: list[str]) -> str:
    from collections import Counter
    known = [n for n in names if not n.startswith("Unknown")]
    unknown_count = len(names) - len(known)

    parts = []
    if known:
        for name, count in Counter(known).items():
            parts.append(f"{name} ({count} detections)" if count > 1 else name)
    if unknown_count == 1:
        parts.append("1 unidentified person")
    elif unknown_count > 1:
        parts.append(f"{unknown_count} unidentified persons")

    return " and ".join(parts) if parts else "unknown"
```

- [ ] **Step 2: Update `call_llm()` to accept identity_str**

Replace the existing `call_llm()` signature and prompt construction:

```python
def call_llm(frame_b64, identity_str="unknown"):
    """Ask Qwen2.5-VL to describe what it sees, returning structured JSON."""
    prompt = (
        f"You are a security camera analyst. "
        f"The following person(s) were detected: {identity_str}. "
        "Analyze this image and respond "
        "ONLY with valid JSON, no markdown fences, no commentary. Schema:\n"
        "{\n"
        '  "person_count": <integer>,\n'
        '  "description": "<short sentence describing scene>",\n'
        '  "unusual_activity": <true|false>,\n'
        '  "confidence": <float 0.0-1.0>\n'
        "}"
    )

    payload = {
        "model": LLM_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}
            ]
        }],
        "temperature": 0.2,
        "max_tokens": 300
    }

    try:
        r = requests.post(LLM_URL, json=payload, timeout=30)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json\n", "", 1)
        return json.loads(content), content
    except Exception as e:
        log.error(f"LLM call failed: {e}")
        return None, None
```

- [ ] **Step 3: Update the pipeline block inside `main()`**

Replace the `# Stage 3: LLM analysis` block with:

```python
                        # Stage 3: face recognition + LLM analysis
                        b64 = encode_frame_base64(frame)
                        names = recogniser.identify(frame, persons)
                        identity_str = build_identity_string(names)
                        person_name = ", ".join(names)
                        log.info(f"Identity: {identity_str}")

                        parsed, raw = call_llm(b64, identity_str)
                        if parsed:
                            log.info(f"LLM: {parsed.get('description')} "
                                     f"(unusual={parsed.get('unusual_activity')})")
                            save_event(conn, parsed, raw, snap_path, person_name)
                        else:
                            log.warning("LLM returned no parseable result")
```

- [ ] **Step 4: Commit**

```cmd
git add webcam_watch.py
git commit -m "feat: inject face identity into LLM prompt and pipeline"
```

---

## Task 5: Update `save_event()` in `webcam_watch.py`

**Files:**
- Modify: `C:\MyFolder\Projects\WebcamWatch\webcam_watch.py`

- [ ] **Step 1: Replace `save_event()` to include person_name**

```python
def save_event(conn, data, raw, snapshot_path, person_name=""):
    conn.execute("""
        INSERT INTO events
        (timestamp, person_count, description, unusual_activity,
         confidence, snapshot_path, raw_response, person_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(timespec="seconds"),
        data.get("person_count", 0),
        data.get("description", ""),
        1 if data.get("unusual_activity") else 0,
        float(data.get("confidence", 0.0)),
        str(snapshot_path),
        raw,
        person_name
    ))
    conn.commit()
```

- [ ] **Step 2: Commit**

```cmd
git add webcam_watch.py
git commit -m "feat: store person_name in events DB"
```

---

## Task 6: Write and run `test_face_recognizer.py`

**Files:**
- Create: `C:\MyFolder\Projects\WebcamWatch\test_face_recognizer.py`

Before running this task, create at least one person folder under your `KNOWN_FACES_DIR` with 2–3 photos. The folder name is the identity.

- [ ] **Step 1: Create `test_face_recognizer.py`**

```python
import cv2
import numpy as np
from pathlib import Path
from face_recognizer import FaceRecognizer

KNOWN_FACES_DIR = Path(r"C:\path\to\your\known_faces")  # same as webcam_watch.py
CAMERA_INDEX = 0  # same as webcam_watch.py

# ---- Unit test: build_identity_string ----
import sys
sys.path.insert(0, ".")
from webcam_watch import build_identity_string

assert build_identity_string(["Alice"]) == "Alice"
assert build_identity_string(["Alice", "Alice"]) == "Alice (2 detections)"
assert build_identity_string(["Unknown"]) == "1 unidentified person"
assert build_identity_string(["Unknown", "Unknown"]) == "2 unidentified persons"
assert build_identity_string(["Alice", "Unknown"]) == "Alice and 1 unidentified person"
print("build_identity_string: all assertions passed")

# ---- Integration test: load known faces ----
print("\nLoading face recogniser...")
recogniser = FaceRecognizer(KNOWN_FACES_DIR)

# ---- Integration test: identify from webcam frame ----
print("\nCapturing frame from camera...")
cap = cv2.VideoCapture(CAMERA_INDEX)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not capture frame — check CAMERA_INDEX")
    exit(1)

cv2.imwrite("test_face.jpg", frame)
print("Frame saved to test_face.jpg")

# Simulate a YOLO Boxes object covering the full frame
h, w = frame.shape[:2]

class FakeBoxes:
    def __init__(self):
        self.xyxy = np.array([[0, 0, w, h]], dtype=np.float32)

names = recogniser.identify(frame, FakeBoxes())
print(f"\nRecognition result: {names}")
print(f"Identity string: {build_identity_string(names)}")
```

- [ ] **Step 2: Set `KNOWN_FACES_DIR` in the test file to match your actual path**

Edit line 5 of `test_face_recognizer.py` to use the real path.

- [ ] **Step 3: Run the test**

```cmd
python test_face_recognizer.py
```

Expected:
```
build_identity_string: all assertions passed
Loading face recogniser...
Loaded N image(s) for 'Alice'
Face recogniser ready: 1 known identity/identities
Capturing frame from camera...
Frame saved to test_face.jpg
Recognition result: ['Alice']   ← or 'Unknown' if face not clear enough
Identity string: Alice
```

Inspect `test_face.jpg` to see what the camera captured. If result is `Unknown`, try better-lit reference photos or lower `FACE_THRESHOLD` slightly.

- [ ] **Step 4: Commit**

```cmd
git add test_face_recognizer.py
git commit -m "test: add face recogniser integration test script"
```

---

## Task 7: End-to-end foreground run

**Files:**
- No changes — verification only

- [ ] **Step 1: Set `KNOWN_FACES_DIR` in `webcam_watch.py` to your real path**

Edit `webcam_watch.py` line with `KNOWN_FACES_DIR = Path(...)`.

- [ ] **Step 2: Run the service in foreground**

```cmd
venv\Scripts\activate.bat
python webcam_watch.py
```

Walk in front of the camera. Watch the log for:
```
Person detected (1 box(es)). Calling LLM...
Identity: Alice
LLM: Alice is standing near the desk. (unusual=False)
```

- [ ] **Step 3: Verify the DB row has person_name populated**

```cmd
python -c "import sqlite3; c=sqlite3.connect('events.db'); print(c.execute('SELECT timestamp, description, person_name FROM events ORDER BY id DESC LIMIT 3').fetchall())"
```

Expected: rows with non-empty `person_name` values like `Alice` or `Unknown`.

- [ ] **Step 4: Stop the service (Ctrl+C) and commit any config changes**

```cmd
git add webcam_watch.py
git commit -m "config: set KNOWN_FACES_DIR to real path"
```
