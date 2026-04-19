# WebcamWatch — Installation Guide

This guide covers setting up WebcamWatch on a new Windows PC with a USB webcam.
The LLM server (Qwen2.5-VL 7B via LM Studio) runs on a separate machine at `192.168.1.11:1234`
and is already configured — no changes needed there.

---

## Prerequisites

- Windows 10 or 11
- Python 3.11 or 3.12 — download from https://www.python.org/downloads/
  - During install: check **"Add Python to PATH"**
- USB webcam connected
- The new PC must be on the same LAN as `192.168.1.11` (the LLM server)
- NSSM (to run as a Windows service) — https://nssm.cc/download

---

## 1. Copy the project files

Copy the entire `C:\MyFolder\Projects\WebcamWatch\` folder to the same path on the new PC,
or to any path you prefer. These instructions assume `C:\MyFolder\Projects\WebcamWatch\`.

Files that must be present:
```
webcam_watch.py
face_recognizer.py
run_service.cmd
test_camera.py
test_llm.py
test_face_recognizer.py
requirements.txt
```

The `venv\`, `events.db`, `snapshots\`, and `*.log` files do **not** need to be copied —
they are created fresh on the new machine.

---

## 2. Create the virtual environment

Open **Command Prompt** (not PowerShell) and run:

```cmd
cd C:\MyFolder\Projects\WebcamWatch
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

The first run will download InsightFace model weights (~500 MB) and the YOLOv8n weights (~6 MB).
This only happens once — they are cached automatically.

---

## 3. Find the correct camera index

Different PCs enumerate cameras differently. Run the camera test to find yours:

```cmd
venv\Scripts\activate.bat
python test_camera.py
```

If it prints `Camera not found`, edit `test_camera.py` and try index `1` or `2` in the
`cv2.VideoCapture(...)` call until it succeeds. It saves a `test.jpg` you can inspect.

---

## 4. Configure `webcam_watch.py`

Open `webcam_watch.py` and edit the config block at the top:

```python
CAMERA_INDEX = 0          # change to match what worked in test_camera.py
KNOWN_FACES_DIR = Path(r"C:\path\to\your\known_faces")  # see section 5 below
```

Everything else is pre-configured:
- `LLM_URL` → already points to `http://192.168.1.11:1234/v1/chat/completions`
- `LLM_MODEL` → `"qwen2.5-vl-7b-instruct"` (matches LM Studio on the server)
- All thresholds and timings are set to sensible defaults

---

## 5. Set up the known faces folder

Create a folder anywhere on the PC — for example `C:\WebcamFaces\`.
Inside it, create one subfolder per person. The **folder name** is the identity used in logs and the database.
Place 2–4 clear photos of that person inside the folder.

```
C:\WebcamFaces\
    Alice\
        photo1.jpg
        photo2.jpg
    Bob\
        photo1.jpg
```

Then set `KNOWN_FACES_DIR = Path(r"C:\WebcamFaces")` in `webcam_watch.py`.

Also update the same path in `test_face_recognizer.py` (line near the top).

Tips for reference photos:
- Good lighting, face clearly visible
- A mix of angles helps (straight-on, slight side)
- JPG or PNG, any resolution

---

## 6. Verify the LLM connection

Make sure LM Studio is running on `192.168.1.11` with **"Serve on Local Network"** enabled
and the `qwen2.5-vl-7b-instruct` model loaded.

Run the LLM test (requires `test.jpg` from step 3):

```cmd
venv\Scripts\activate.bat
python test_llm.py
```

Expected: a one-sentence description of the test image, plus token usage printed.

---

## 7. Run the full test suite

```cmd
venv\Scripts\activate.bat
python test_face_recognizer.py
```

Expected output (order may vary):
```
build_identity_string: all assertions passed
Loading face recogniser...
Loaded N image(s) for 'Alice'
Face recogniser ready: 1 known identity/identities
Capturing frame from camera...
Frame saved to test_face.jpg
Recognition result: ['Alice']
Identity string: Alice
```

If recognition shows `Unknown`, try with better-lit photos, or lower `FACE_THRESHOLD`
in `webcam_watch.py` from `0.6` to `0.5`.

---

## 8. First foreground run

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

Press `Ctrl+C` to stop. Check that `events.db` was created and contains rows:

```cmd
python -c "import sqlite3; c=sqlite3.connect('events.db'); print(c.execute('SELECT timestamp, description, person_name FROM events ORDER BY id DESC LIMIT 5').fetchall())"
```

---

## 9. Install as a Windows service (NSSM)

Once the foreground run works, install as a service so it starts automatically with Windows.

Open **Command Prompt as Administrator** and run:

```cmd
nssm install WebcamWatch
```

In the NSSM GUI that opens:
- **Path**: `C:\MyFolder\Projects\WebcamWatch\run_service.cmd`
- **Startup directory**: `C:\MyFolder\Projects\WebcamWatch`
- Go to the **Log on** tab → select **"This account"** → enter your Windows username and password

> **Important:** Do NOT run under Local System. USB webcams are not accessible to Local System.

Click **Install service**, then:

```cmd
nssm start WebcamWatch
```

Verify it is running:
```cmd
nssm status WebcamWatch
```

The service will now start automatically on boot.

---

## Building a distributable executable (PyInstaller)

To create a standalone `.exe` that can be distributed without requiring Python installation:

### Prerequisites

1. Complete steps 1–7 above (ensure everything works with Python first)
2. Install PyInstaller:
   ```cmd
   venv\Scripts\activate.bat
   pip install pyinstaller
   ```

### Build

```cmd
venv\Scripts\activate.bat
pyinstaller --clean --onefile --name WebcamWatch ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    webcam_watch.py
```

**Important:** The `--collect-all` flags are required for InsightFace to work properly in the bundled exe.

### Distribution

The build creates a `dist/` folder containing:

```
dist/
├── WebcamWatch.exe   (333 MB standalone executable)
├── config.txt        (configuration template)
└── README.txt        (user instructions)
```

To distribute:

```cmd
cd dist
powershell Compress-Archive -Path * -DestinationPath WebcamWatch.zip
```

### User setup (for distributed exe)

Recipients only need to:

1. Unzip the archive to any folder
2. Edit `config.txt` to set `KNOWN_FACES_DIR` path
3. Create their `Known_faces` folder with person subfolders and photos
4. Run `WebcamWatch.exe`

**No Python installation or build tools required on the target machine.**

First run will still download YOLO and InsightFace models (~500 MB total), which are cached locally.

### Known issues

| Issue | Solution |
|---|---|
| Face recognition fails in exe but works with Python | Add `--collect-all insightface --collect-all onnxruntime` to PyInstaller command |
| buffalo_m model fails to load | Code automatically falls back to buffalo_l - this is expected |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | venv not activated — run `venv\Scripts\activate.bat` first |
| `Camera not found` | Wrong `CAMERA_INDEX` — try 0, 1, 2 in `test_camera.py` |
| `Camera not found` after NSSM install | Service running as Local System — change to user account in NSSM Log on tab |
| LLM test times out | LM Studio not running, or "Serve on Local Network" not enabled on `192.168.1.11` |
| LLM returns wrong model error | Check `LLM_MODEL` in config matches exactly what LM Studio shows in `/v1/models` |
| Recognition always returns `Unknown` | Improve photo quality, or lower `FACE_THRESHOLD` to `0.5` |
| InsightFace download hangs | Firewall blocking — allow Python outbound on first run, then it caches locally |
| `events.db` not created | Service crashed at startup — check `webcam_watch.log` for the error |
