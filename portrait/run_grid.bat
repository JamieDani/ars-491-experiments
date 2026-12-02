@echo off
rem The 2 x 3 grid of all six views. Q / Esc quits.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u main.py %*
if errorlevel 1 (
    echo.
    echo portrait stopped with an error; the details are above and in error_log.txt.
    pause
)
