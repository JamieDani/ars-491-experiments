@echo off
rem human-portrait: how a person made the mask, replayed on your face. Q / Esc quits.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u human-portrait\main.py %*
if errorlevel 1 (
    echo.
    echo portrait stopped with an error; the details are above and in the error_log_*.txt file here.
    pause
)
