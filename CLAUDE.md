# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Local, self-hosted webcam presence detection service. Three-stage pipeline: OpenCV MOG2 motion filter → YOLOv8n person detection → Qwen2.5-VL 7B vision LLM description. Events logged to SQLite. Face recognition via InsightFace. Runs as a Windows foreground script or NSSM service.

**LLM server:** `192.168.1.11:1234` (LM Studio, fixed LAN infrastructure — never change this)

## Running the service

Always activate the venv first. In PowerShell:
```powershell
venv\Scripts\Activate.ps1
python webcam_watch.py
```

Or double-click `start.bat` from Explorer.

## Test scripts

Located in `tests/` — run from the project root:

```powershell
python tests/test_camera.py        # captures test.jpg, confirms camera index works
python tests/test_llm.py           # sends test.jpg to LLM, confirms LAN connectivity (requires test.jpg)
python tests/test_face_recognizer.py  # unit tests build_identity_string + live camera face ID
```

`test_llm.py` depends on `test.jpg` existing — run `test_camera.py` first.

## Architecture

**`webcam_watch.py`** — main service. Config block at top (all tunables live here). `main()` runs the capture loop: reads frames at `FPS_TARGET`, applies MOG2, calls YOLO on motion, calls `FaceRecognizer.identify()` and `call_llm()` on confirmed persons, writes to SQLite via `save_event()`.

**`face_recognizer.py`** — `FaceRecognizer` class. Loaded once at startup alongside YOLO. `__init__` walks `KNOWN_FACES_DIR` (one subfolder per person, folder name = identity), computes mean InsightFace embedding per person. `identify(frame, yolo_boxes)` crops each YOLO box, runs InsightFace, returns `list[str]` of names via cosine similarity.

**Pipeline flow:**
```
frame → MOG2 motion > MOTION_THRESHOLD
      → YOLO classes=[0] (person) conf > YOLO_CONFIDENCE
      → cooldown check (COOLDOWN_SECONDS)
      → FaceRecognizer.identify() → identity string
      → call_llm() with identity context → structured JSON
      → save_event() → events.db
```

## Config (top of webcam_watch.py)

| Key | Default | Notes |
|---|---|---|
| `CAMERA_INDEX` | `0` | Try 0, 1, 2 if camera not found |
| `KNOWN_FACES_DIR` | set by user | Full path to folder of person subfolders |
| `FACE_THRESHOLD` | `0.6` | Cosine similarity; lower = more lenient |
| `COOLDOWN_SECONDS` | `20` | Min seconds between LLM calls |
| `MOTION_THRESHOLD` | `5000` | MOG2 pixel count to trigger YOLO |
| `LLM_MODEL` | `qwen2.5-vl-7b-instruct` | Must match LM Studio's exact model id |

## Known faces

```
Known_faces\
    PersonName\       ← folder name becomes the identity string
        photo1.jpg
        photo2.jpg
```

Located at `C:\MyFolder\Projects\WebcamWatch\Known_faces\` by default. Add/remove persons by adding/removing subfolders — restart the service to reload.

## Database

`events.db` — SQLite, created automatically on first run.

```sql
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    person_count INTEGER,
    description TEXT,
    unusual_activity INTEGER,   -- 0/1
    confidence REAL,
    snapshot_path TEXT,
    raw_response TEXT,          -- full LLM JSON for debugging
    person_name TEXT            -- comma-separated names from FaceRecognizer
);
```

`init_db()` runs an `ALTER TABLE ADD COLUMN person_name` migration on every startup — safe to run against existing databases.

## Key gotchas

- **venv activation is per-session.** `.bat` files don't activate in PowerShell — use `Activate.ps1`.
- **NSSM must run under user account**, not Local System — USB webcams are inaccessible to Local System.
- **LM Studio** must have "Serve on Local Network" enabled. Default binds to 127.0.0.1 only.
- **Camera warm-up:** first frame is often black. The service loop handles this naturally; test scripts discard 10 frames before capturing.
- **InsightFace FutureWarning** about `estimate` — harmless, inside library code, safe to ignore.
- **`LLM_MODEL`** must match the exact id from `/v1/models` — fetch to confirm before debugging LLM errors.
