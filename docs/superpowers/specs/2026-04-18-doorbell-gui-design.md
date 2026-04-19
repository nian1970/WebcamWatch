# Doorbell GUI — Design Spec
**Date:** 2026-04-18
**Project:** WebcamWatch
**Status:** Approved, awaiting implementation

---

## Summary

A standalone Python GUI (`doorbell_gui.py`) that acts as a doorbell camera. It loads face embeddings once at startup, shows a live refreshing camera snapshot, and runs face recognition only when the visitor presses the "Verify Identity" button. A response message is displayed for 10 seconds then resets. A separate bat file launches it.

`webcam_watch.py` gets a `ENABLE_FACE_RECOGNITION` config flag (default `False`) so face recognition can be toggled without code changes.

---

## Architecture

```
doorbell_gui.py       — new: standalone doorbell GUI app
start_doorbell.bat    — new: double-click launcher
webcam_watch.py       — modified: ENABLE_FACE_RECOGNITION = False flag added
face_recognizer.py    — unchanged: shared module used by both apps
```

**Startup sequence:**
1. Load `FaceRecognizer` (InsightFace + embeddings) — once, on startup
2. Open camera
3. Start 1-second snapshot refresh loop
4. Wait for button press

**On button press:**
1. Grab current frame
2. Run `FaceRecognizer.identify()` with a full-frame fake box (same `FakeBoxes` pattern as `test_face_recognizer.py` — no YOLO needed, doorbell assumes person is present)
3. Determine response based on result
4. Display response for 10 seconds
5. Reset to waiting message

**The two apps are independent** — only one can run at a time (single USB webcam).

---

## GUI

- **Framework:** CustomTkinter (dark mode, modern look, `pip install customtkinter`)
- **Window size:** 700 × 450px, fixed, titled "WebcamWatch — Doorbell"
- **Layout:** Side by side — camera snapshot left (~420px wide), response panel right (~260px wide)

**Left panel:**
- Camera snapshot image, refreshed every 1 second
- No recognition running during refresh

**Right panel:**
- Response text box — multiline, read-only, large font
- "🔔 Verify Identity" button below the text box
- Button is disabled for 10 seconds after a press (prevents spam)

---

## Response Messages

| Condition | Message |
|---|---|
| Known person (name returned) | `"Hello [Name], welcome in! The door will open in a moment."` |
| Unknown person (face found, no match) | `"Please wait by the door — someone will be with you shortly."` |
| No face detected | `"Please face the camera and remove anything covering your face."` |
| Waiting (idle state) | `"Waiting for visitor..."` |

After 10 seconds the response resets to the waiting message and the button re-enables.

---

## `webcam_watch.py` change

Add to config block:
```python
ENABLE_FACE_RECOGNITION = False  # set True to enable face ID in background monitor
```

Wrap the face recognition block in `main()` with:
```python
if ENABLE_FACE_RECOGNITION:
    names = recogniser.identify(frame, persons)
    identity_str = build_identity_string(names)
    person_name = ", ".join(names)
    log.info(f"Identity: {identity_str}")
else:
    identity_str = "unknown"
    person_name = ""
```

Also wrap the `FaceRecognizer` startup instantiation:
```python
if ENABLE_FACE_RECOGNITION:
    log.info("Loading face recogniser...")
    recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
```

---

## Dependencies

```
customtkinter   # pip install customtkinter
Pillow          # pip install Pillow  (for converting OpenCV frames to tkinter images)
```

---

## Files

### `start_doorbell.bat`
```bat
@echo off
cd /d C:\MyFolder\Projects\WebcamWatch
call venv\Scripts\activate.bat
python doorbell_gui.py
pause
```

---

## Out of Scope

- YOLO person detection before recognition (doorbell assumes visitor is present when button is pressed)
- Audio feedback / door unlock integration
- Logging doorbell events to `events.db`
- Running doorbell and background monitor simultaneously
