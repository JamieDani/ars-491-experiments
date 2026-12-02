@echo off
rem ai-portrait: how the machine builds its picture of your face. Q / Esc quits.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" ai-portrait\main.py
if errorlevel 1 pause
