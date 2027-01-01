@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    start "" "docs\index.html"
    echo See README.md for local inference setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 serve.py --open
if errorlevel 1 pause
