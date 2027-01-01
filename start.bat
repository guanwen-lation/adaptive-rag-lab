@echo off
cd /d "%~dp0"
python baseline.py && python depth.py
pause
