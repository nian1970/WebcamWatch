@echo off
REM WebcamWatch Build Both Versions Script
REM Builds both detailed and simple versions

echo ========================================
echo WebcamWatch - Building BOTH Versions
echo ========================================
echo.

REM Activate venv
call venv\Scripts\activate.bat

REM Clean previous builds
echo Cleaning previous builds...
if exist build rmdir /s /q build
if exist build_simple rmdir /s /q build_simple
if exist dist rmdir /s /q dist
if exist dist_simple rmdir /s /q dist_simple

echo.
echo ========================================
echo Building Detailed Version (Forensic)
echo ========================================
echo.

pyinstaller --clean --onefile --name WebcamWatch ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    webcam_watch.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Detailed build failed!
    pause
    exit /b 1
)

echo.
echo ========================================
echo Building Simple Version (Security Cam)
echo ========================================
echo.

pyinstaller --clean --onefile --name WebcamWatchSimple ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    --distpath dist_simple ^
    webcam_watch_simple.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Simple build failed!
    pause
    exit /b 1
)

REM Copy docs to both dist folders
echo.
echo Copying documentation...
copy docs\INSTALL.md dist\ >nul 2>&1
copy docs\BUILD.md dist\ >nul 2>&1
copy docs\INSTALL.md dist_simple\ >nul 2>&1
copy docs\BUILD.md dist_simple\ >nul 2>&1
copy README.txt dist\ >nul 2>&1
copy README.txt dist_simple\ >nul 2>&1

REM Ensure config.txt is in both dist folders
if not exist dist\config.txt (
    copy config.txt dist\ >nul 2>&1
)
if not exist dist_simple\config.txt (
    copy config.txt dist_simple\ >nul 2>&1
)

echo.
echo ========================================
echo Builds Complete!
echo ========================================
echo.
echo [Detailed]  dist\WebcamWatch.exe         (forensic-level descriptions)
echo [Simple]     dist_simple\WebcamWatchSimple.exe  (brief security cam descriptions)
echo.

REM Show file sizes
for %%A in ("dist\WebcamWatch.exe") do echo   - WebcamWatch.exe: %%~zA bytes
for %%A in ("dist_simple\WebcamWatchSimple.exe") do echo   - WebcamWatchSimple.exe: %%~zA bytes
echo.

pause
