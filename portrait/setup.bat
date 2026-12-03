@echo off
rem Windows setup for portrait: makes a Python virtual environment in this
rem folder (.venv), activates it and installs everything from requirements.txt.
rem Run it once (double-click it), then use run_both.bat (or run_human.bat / run_ai.bat).
setlocal
cd /d "%~dp0"

echo.
echo === portrait setup ===
echo.

rem Find Python 3.12, 3.13 or 3.14 (the versions every dependency has Windows builds for).
set "PY="
for %%V in (3.12 3.13 3.14) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Could not find Python 3.12, 3.13 or 3.14.
    echo Install Python 3.12 from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH" in the installer, then run setup.bat again.
    echo.
    pause
    exit /b 1
)
echo Using: %PY%
%PY% --version

rem Make the virtual environment (skipped if it's already there).
if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Making the virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo Could not make the virtual environment.
        pause
        exit /b 1
    )
)

rem Activate it and install the dependencies.
call ".venv\Scripts\activate.bat"
echo.
echo Installing dependencies (this can take a few minutes the first time) ...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installing the dependencies failed; see the messages above.
    pause
    exit /b 1
)

rem portrait imports its drawing code from these folders next to it.
set "MISSING="
if not exist "..\face_lines\main.py" set "MISSING=1" & echo WARNING: ..\face_lines is missing.
if not exist "..\mask_parts\mask.py" set "MISSING=1" & echo WARNING: ..\mask_parts is missing.
if not exist "..\mask_parts\models\face_landmarker.task" set "MISSING=1" & echo WARNING: ..\mask_parts\models\face_landmarker.task is missing.
if defined MISSING (
    echo portrait needs the face_lines and mask_parts folders next to this one to run.
)

echo.
echo === Done. ===
echo Double-click run_both.bat to start both (or run_human.bat / run_ai.bat for one).
echo.
pause
