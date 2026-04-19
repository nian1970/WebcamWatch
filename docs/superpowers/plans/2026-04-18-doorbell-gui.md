# Doorbell GUI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone doorbell GUI app (`doorbell_gui.py`) that shows a live camera snapshot, runs face recognition on button press, and displays a response message for 10 seconds.

**Architecture:** `doorbell_gui.py` is a standalone CustomTkinter app that imports `FaceRecognizer` directly. It loads embeddings once at startup, refreshes the camera snapshot every second, and runs recognition only on button press. `webcam_watch.py` gets an `ENABLE_FACE_RECOGNITION` flag (default `False`) to disable its face recognition pipeline independently.

**Tech Stack:** CustomTkinter, Pillow, OpenCV, existing FaceRecognizer module.

---

## Task 1: Install dependencies

**Files:**
- No file changes — pip install only

- [ ] **Step 1: Install customtkinter and Pillow**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\pip.exe install customtkinter Pillow
```

Expected: `Successfully installed customtkinter-...` (Pillow may already be installed — that's fine)

- [ ] **Step 2: Verify imports**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\python.exe -c "import customtkinter; from PIL import Image; print('OK')"
```

Expected: `OK`

---

## Task 2: Add ENABLE_FACE_RECOGNITION flag to webcam_watch.py

**Files:**
- Modify: `C:\MyFolder\Projects\WebcamWatch\webcam_watch.py`

- [ ] **Step 1: Add config flag**

In the `# ====== CONFIG ======` block, after `FACE_THRESHOLD = 0.6`, add:

```python
ENABLE_FACE_RECOGNITION = False  # set True to enable face ID in background monitor
```

- [ ] **Step 2: Wrap FaceRecognizer startup in main()**

Replace lines 154–155:
```python
    log.info("Loading face recogniser...")
    recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
```

With:
```python
    recogniser = None
    if ENABLE_FACE_RECOGNITION:
        log.info("Loading face recogniser...")
        recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
```

- [ ] **Step 3: Wrap face recognition in the pipeline**

Replace lines 200–205 (Stage 3 face recognition block):
```python
                        # Stage 3: face recognition + LLM analysis
                        b64 = encode_frame_base64(frame)
                        names = recogniser.identify(frame, persons)
                        identity_str = build_identity_string(names)
                        person_name = ", ".join(names)
                        log.info(f"Identity: {identity_str}")
```

With:
```python
                        # Stage 3: face recognition + LLM analysis
                        b64 = encode_frame_base64(frame)
                        if ENABLE_FACE_RECOGNITION and recogniser is not None:
                            names = recogniser.identify(frame, persons)
                            identity_str = build_identity_string(names)
                            person_name = ", ".join(names)
                            log.info(f"Identity: {identity_str}")
                        else:
                            identity_str = "unknown"
                            person_name = ""
```

- [ ] **Step 4: Verify syntax**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\python.exe -m py_compile webcam_watch.py && echo "Syntax OK"
```

Expected: `Syntax OK`

---

## Task 3: Create doorbell_gui.py

**Files:**
- Create: `C:\MyFolder\Projects\WebcamWatch\doorbell_gui.py`

- [ ] **Step 1: Create doorbell_gui.py**

```python
import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image
from pathlib import Path
from face_recognizer import FaceRecognizer

# ====== CONFIG ======
CAMERA_INDEX = 0
KNOWN_FACES_DIR = Path(r"C:\MyFolder\Projects\WebcamWatch\Known_faces")
FACE_THRESHOLD = 0.6
SNAPSHOT_INTERVAL_MS = 1000   # camera refresh interval in milliseconds
RESPONSE_DURATION_MS = 10000  # how long to show response before resetting
# ====================


def doorbell_response(name: str) -> str:
    if name.startswith("Unknown (no face)"):
        return "Please face the camera and remove anything covering your face."
    if name == "Unknown":
        return "Please wait by the door — someone will be with you shortly."
    return f"Hello {name}, welcome in! The door will open in a moment."


class DoorbellApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("WebcamWatch — Doorbell")
        self.geometry("700x450")
        self.resizable(False, False)

        self._current_frame = None
        self._reset_job = None

        print("Loading face recogniser...")
        self._recogniser = FaceRecognizer(KNOWN_FACES_DIR, threshold=FACE_THRESHOLD)
        print("Ready.")

        self._cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")

        self._build_ui()
        self._update_snapshot()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # Left: camera snapshot
        self._camera_label = ctk.CTkLabel(self, text="")
        self._camera_label.grid(row=0, column=0, padx=(10, 5), pady=10, sticky="nsew")

        # Right panel
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=1, padx=(5, 10), pady=10, sticky="nsew")
        right.grid_rowconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=0)
        right.grid_columnconfigure(0, weight=1)

        self._response_box = ctk.CTkTextbox(
            right, font=("Arial", 14), wrap="word", state="disabled"
        )
        self._response_box.grid(row=0, column=0, padx=10, pady=(10, 5), sticky="nsew")
        self._set_response("Waiting for visitor...")

        self._verify_btn = ctk.CTkButton(
            right,
            text="🔔 Verify Identity",
            font=("Arial", 15, "bold"),
            height=50,
            command=self._on_verify,
        )
        self._verify_btn.grid(row=1, column=0, padx=10, pady=(5, 10), sticky="ew")

    def _set_response(self, text: str):
        self._response_box.configure(state="normal")
        self._response_box.delete("1.0", "end")
        self._response_box.insert("1.0", text)
        self._response_box.configure(state="disabled")

    def _update_snapshot(self):
        ret, frame = self._cap.read()
        if ret:
            self._current_frame = frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((420, 430), Image.LANCZOS)
            photo = ctk.CTkImage(light_image=img, dark_image=img, size=(420, 430))
            self._camera_label.configure(image=photo)
            self._camera_label.image = photo
        self.after(SNAPSHOT_INTERVAL_MS, self._update_snapshot)

    def _on_verify(self):
        if self._current_frame is None:
            return

        self._verify_btn.configure(state="disabled")

        frame = self._current_frame
        h, w = frame.shape[:2]

        class FakeBoxes:
            xyxy = np.array([[0, 0, w, h]], dtype=np.float32)

        names = self._recogniser.identify(frame, FakeBoxes())
        name = names[0] if names else "Unknown (no face)"
        self._set_response(doorbell_response(name))

        if self._reset_job is not None:
            self.after_cancel(self._reset_job)
        self._reset_job = self.after(RESPONSE_DURATION_MS, self._reset_response)

    def _reset_response(self):
        self._reset_job = None
        self._set_response("Waiting for visitor...")
        self._verify_btn.configure(state="normal")

    def _on_close(self):
        self._cap.release()
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = DoorbellApp()
    app.mainloop()
```

- [ ] **Step 2: Verify syntax**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\python.exe -m py_compile doorbell_gui.py && echo "Syntax OK"
```

Expected: `Syntax OK`

- [ ] **Step 3: Verify doorbell_response logic**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\python.exe -c "
import sys; sys.path.insert(0, 'C:/MyFolder/Projects/WebcamWatch')
from doorbell_gui import doorbell_response
assert doorbell_response('Alice') == 'Hello Alice, welcome in! The door will open in a moment.'
assert doorbell_response('Unknown') == 'Please wait by the door — someone will be with you shortly.'
assert doorbell_response('Unknown (no face)') == 'Please face the camera and remove anything covering your face.'
print('All assertions passed')
"
```

Expected: `All assertions passed`

---

## Task 4: Create start_doorbell.bat and run end-to-end

**Files:**
- Create: `C:\MyFolder\Projects\WebcamWatch\start_doorbell.bat`

- [ ] **Step 1: Create start_doorbell.bat**

```bat
@echo off
cd /d C:\MyFolder\Projects\WebcamWatch
call venv\Scripts\activate.bat
python doorbell_gui.py
pause
```

- [ ] **Step 2: Launch the app**

Double-click `start_doorbell.bat` from Windows Explorer, or run:

```cmd
C:\MyFolder\Projects\WebcamWatch\start_doorbell.bat
```

Expected startup sequence in the terminal:
```
Loading face recogniser...
Loaded N image(s) for '...'
Face recogniser ready: N known identity/identities
Ready.
```

Then the GUI window opens.

- [ ] **Step 3: Test known person**

Stand in front of the camera, press "🔔 Verify Identity".

Expected: `Hello [Your Name], welcome in! The door will open in a moment.`
After 10 seconds: resets to `Waiting for visitor...` and button re-enables.

- [ ] **Step 4: Test unknown person**

Have someone not in `Known_faces` press the button.

Expected: `Please wait by the door — someone will be with you shortly.`

- [ ] **Step 5: Test no face**

Point the camera at a blank wall, press the button.

Expected: `Please face the camera and remove anything covering your face.`

- [ ] **Step 6: Verify webcam_watch.py still starts cleanly**

```cmd
C:\MyFolder\Projects\WebcamWatch\venv\Scripts\python.exe -c "
import sys; sys.path.insert(0, 'C:/MyFolder/Projects/WebcamWatch')
import py_compile; py_compile.compile('webcam_watch.py'); print('Syntax OK')
"
```

Expected: `Syntax OK`
