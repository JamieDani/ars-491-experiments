@echo off
rem human-portrait and ai-portrait at once, each in its own window. Q / Esc closes a window; Ctrl+C here stops both.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u main.py %*
if errorlevel 1 (
    echo.
    echo portrait stopped with an error; the details are above and in the error_log_*.txt file here.
    pause
)
