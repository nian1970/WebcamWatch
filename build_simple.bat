@echo off
REM WebcamWatch Simple Build Script
REM Builds the version with brief security camera descriptions

echo ========================================
echo WebcamWatch Simple Build Script
echo ========================================
echo.

REM Activate venv
call venv\Scripts\activate.bat

REM Clean previous build
echo Cleaning previous build...
if exist build rmdir /s /q build
if exist dist_simple rmdir /s /q dist_simple

REM Build with PyInstaller
echo Building simple executable...
pyinstaller --clean --onefile --name WebcamWatchSimple ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    --distpath dist_simple ^
    webcam_watch_simple.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

REM Copy docs to dist folder
echo Copying documentation...
copy docs\INSTALL.md dist_simple\ >nul 2>&1
copy docs\BUILD.md dist_simple\ >nul 2>&1
copy README.txt dist_simple\ >nul 2>&1

REM Ensure config.txt is in dist
if not exist dist_simple\config.txt (
    copy config.txt dist_simple\ >nul 2>&1
)

echo.
echo ========================================
echo Build complete!
echo ========================================
echo.
echo Output: dist_simple\WebcamWatchSimple.exe
echo.

REM Ask if user wants to test
set /p TEST="Test the executable now? (y/n): "
if /i "%TEST%"=="y" (
    echo.
    echo Starting WebcamWatchSimple.exe...
    echo Press Ctrl+C to stop.
    echo.
    cd dist_simple
    start WebcamWatchSimple.exe
)

pause
