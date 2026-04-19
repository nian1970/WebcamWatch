@echo off
REM WebcamWatch Build Script
REM Run this after making code changes to rebuild the executable

echo ========================================
echo WebcamWatch Build Script
echo ========================================
echo.

REM Activate venv
call venv\Scripts\activate.bat

REM Clean previous build
echo Cleaning previous build...
if exist build rmdir /s /q build
if exist dist rmdir /s /q dist

REM Build with PyInstaller
echo Building executable...
pyinstaller --clean --onefile --name WebcamWatch ^
    --collect-all insightface --collect-all onnxruntime ^
    --add-data "face_recognizer.py;." ^
    --add-data "config.txt;." ^
    webcam_watch.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

REM Copy docs to dist folder
echo Copying documentation...
copy docs\INSTALL.md dist\ >nul 2>&1
copy docs\BUILD.md dist\ >nul 2>&1
copy README.txt dist\ >nul 2>&1

REM Ensure config.txt is in dist
if not exist dist\config.txt (
    copy config.txt dist\ >nul 2>&1
)

echo.
echo ========================================
echo Build complete!
echo ========================================
echo.
echo Output: dist\WebcamWatch.exe
echo.

REM Ask if user wants to test
set /p TEST="Test the executable now? (y/n): "
if /i "%TEST%"=="y" (
    echo.
    echo Starting WebcamWatch.exe...
    echo Press Ctrl+C to stop.
    echo.
    cd dist
    start WebcamWatch.exe
)

pause
