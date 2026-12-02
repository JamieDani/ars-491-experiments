@echo off
rem human-portrait: how a person made the mask, replayed on your face. Q / Esc quits.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" human-portrait\main.py
if errorlevel 1 pause
