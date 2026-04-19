# WebcamWatch — Build & Release Guide

This guide covers building and releasing WebcamWatch for distribution.

---

## Prerequisites

- Windows 10 or 11
- Python 3.11 or 3.12
- Git
- Microsoft Visual C++ Build Tools (for compiling InsightFace)

---

## Initial Setup

```cmd
git clone <repository-url>
cd WebcamWatch
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

---

## Development Workflow

### Running from source

```cmd
venv\Scripts\activate.bat
python webcam_watch.py
```

### Running tests

```cmd
venv\Scripts\activate.bat
python tests\test_camera.py
python tests\test_llm.py
python tests\test_face_recognizer.py
```

---

## Building for Distribution

### Step 1: Install PyInstaller

```cmd
venv\Scripts\activate.bat
pip install pyinstaller
```

### Step 2: Build the executable

```cmd
venv\Scripts\activate.bat
pyinstaller --clean --onefile --name WebcamWatch ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    webcam_watch.py
```

**Critical flags explained:**

| Flag | Purpose |
|---|---|
| `--clean` | Remove cached build artifacts (ensures clean rebuild) |
| `--onefile` | Bundle everything into a single .exe |
| `--collect-all insightface` | Include ALL InsightFace submodules (required for face recognition) |
| `--collect-all onnxruntime` | Include ALL ONNX Runtime dependencies |
| `--add-data` | Bundle additional files (face_recognizer.py, config.txt) |

**Without `--collect-all`, face recognition will fail at runtime.**

### Step 3: Verify the build

The build outputs to `dist/`:

```
dist/
├── WebcamWatch.exe   (~333 MB)
├── config.txt
└── README.txt
```

Test the executable:

```cmd
cd dist
WebcamWatch.exe
```

Verify:
- YOLO loads successfully
- Face recognition loads known identities
- Camera access works
- LLM connectivity works (if server is running)

---

## Creating a Release Package

### Step 1: Update version numbers

Edit relevant files (if versioning is added):
- `webcam_watch.py` (version constant)
- `docs/INSTALL.md`
- `docs/BUILD.md`

### Step 2: Clean build

```cmd
rmdir /s /q build dist
pyinstaller --clean --onefile --name WebcamWatch ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    webcam_watch.py
```

### Step 3: Copy documentation

```cmd
copy docs\INSTALL.md dist\INSTALL.md
copy docs\BUILD.md dist\BUILD.md
```

### Step 4: Create release archive

```cmd
cd dist
powershell Compress-Archive -Path * -DestinationPath ..\WebcamWatch-v1.0.zip
```

Or using 7-Zip for better compression:
```cmd
"C:\Program Files\7-Zip\7z.exe" a ..\WebcamWatch-v1.0.zip *
```

---

## Release Checklist

Before releasing a new version:

- [ ] All tests pass (`test_camera.py`, `test_llm.py`, `test_face_recognizer.py`)
- [ ] Executable runs successfully on a clean Windows machine
- [ ] Face recognition works with test photos
- [ ] LLM connectivity confirmed
- [ ] Documentation updated (INSTALL.md, BUILD.md)
- [ ] README.txt included in dist/
- [ ] config.txt template included in dist/
- [ ] Archive size is reasonable (~330 MB compressed)

---

## Troubleshooting Builds

| Issue | Solution |
|---|---|
| `Failed building wheel for insightface` | Install Microsoft Visual C++ Build Tools |
| Face recognition fails in exe but works in Python | Add `--collect-all insightface --collect-all onnxruntime` |
| "Module not found" errors | Ensure venv is activated and requirements.txt is fully installed |
| Build is larger than expected | Normal - torch, opencv, onnxruntime are large dependencies |
| buffalo_m model fails to load | Expected - code falls back to buffalo_l automatically |

---

## Advanced: Customizing the Build

### Changing the icon

Add to PyInstaller command:
```cmd
--icon=path\to\icon.ico
```

### Windowed mode (no console)

Add to PyInstaller command:
```cmd
--windowed
```

Note: This hides console output, making debugging harder. Only use for production releases.

### Adding version info

Create a `version.txt` file:
```text
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers=(1, 0, 0, 0),
    prodvers=(1, 0, 0, 0),
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
      StringTable(
        u'040904B0',
        [StringStruct(u'CompanyName', u'Your Name'),
        StringStruct(u'FileDescription', u'Webcam Presence Detection'),
        StringStruct(u'FileVersion', u'1.0.0.0'),
        StringStruct(u'InternalName', u'WebcamWatch'),
        StringStruct(u'LegalCopyright', u'Copyright 2025'),
        StringStruct(u'OriginalFilename', u'WebcamWatch.exe'),
        StringStruct(u'ProductName', u'WebcamWatch'),
        StringStruct(u'ProductVersion', u'1.0.0.0')])
      ]),
    VarFileInfo([VarStruct(u'Translation', [1033, 1200])])
  ]
)
```

Then add to PyInstaller command:
```cmd
--version-file=version.txt
```

---

## CI/CD Integration (Future)

For automated builds, consider:

1. **GitHub Actions** - Build on Windows runner, auto-release on tag
2. **Azure Pipelines** - Build and publish as artifacts
3. **Local script** - PowerShell script to automate the full build process

Example PowerShell build script:
```powershell
# build.ps1
.\venv\Scripts\Activate.ps1
pyinstaller --clean --onefile --name WebcamWatch `
    --collect-all insightface --collect-all onnxruntime `
    --add-data "face_recognizer.py;." `
    --add-data "config.txt;." `
    webcam_watch.py
Copy-Item docs\INSTALL.md dist\
Copy-Item docs\BUILD.md dist\
Compress-Archive -Path dist\* -DestinationPath WebcamWatch-latest.zip
```

Run with:
```powershell
.\build.ps1
```
