@echo off
setlocal EnableDelayedExpansion
title Chant Scanner - launcher
cd /d "%~dp0"

set "PORT=8531"
set "SERVER=antiphonary\editor\server.py"

echo.
echo   Chant Scanner
echo   =============
echo.

if not exist "%SERVER%" (
    echo   ERROR: cannot find %SERVER%
    echo   Run this file from the project root folder.
    echo.
    pause
    exit /b 1
)

REM ---------------------------------------------------------------------
REM  Find a Python that actually has the pipeline's dependencies.
REM  `python` on PATH is not necessarily the right one: other applications
REM  ship their own copy (Inkscape does, and it has no OpenCV), so every
REM  candidate is tested by importing what the server needs before it is
REM  accepted.
REM ---------------------------------------------------------------------
set "PY="

for %%C in (
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
) do (
    if not defined PY if exist %%C (
        %%C -c "import cv2, numpy, PIL" >nul 2>&1 && set "PY=%%~C"
    )
)

if not defined PY (
    for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do (
        if not defined PY (
            "%%P" -c "import cv2, numpy, PIL" >nul 2>&1 && set "PY=%%P"
        )
    )
)

if not defined PY (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PY (
            "%%P" -c "import cv2, numpy, PIL" >nul 2>&1 && set "PY=%%P"
        )
    )
)

if not defined PY (
    echo   ERROR: no Python with the required packages was found.
    echo.
    echo   Install them with:
    echo     python -m pip install -r antiphonary\requirements.txt
    echo     python -m pip install pypdfium2 winocr
    echo.
    pause
    exit /b 1
)

echo   Python:  !PY!

REM ---------------------------------------------------------------------
REM  Restart: stop whatever is already listening on the port.
REM ---------------------------------------------------------------------
set "STOPPED="
for /f "tokens=5" %%A in ('netstat -ano ^| findstr /c:":%PORT%" ^| findstr /c:"LISTENING"') do (
    taskkill /F /PID %%A >nul 2>&1
    set "STOPPED=1"
)
if defined STOPPED (
    echo   Restart: stopped the server already on port %PORT%
    REM  Give Windows a moment to release the socket.
    ping -n 2 127.0.0.1 >nul
)

REM ---------------------------------------------------------------------
REM  Start the server in its own window so its log stays visible.
REM ---------------------------------------------------------------------
echo   Starting server on port %PORT% ...
start "Chant Scanner - server (close to stop)" "!PY!" "%SERVER%" --port %PORT%

set "READY="
for /l %%I in (1,1,40) do (
    if not defined READY (
        ping -n 2 127.0.0.1 >nul
        netstat -ano | findstr /c:":%PORT%" | findstr /c:"LISTENING" >nul 2>&1 && set "READY=1"
    )
)

echo.
if defined READY (
    echo   Ready:   http://localhost:%PORT%
    echo.
    echo   Opening the browser. Close the server window to stop.
    start "" "http://localhost:%PORT%"
    ping -n 3 127.0.0.1 >nul
) else (
    echo   The server did not start within 40 seconds.
    echo   Check the "Chant Scanner - server" window for the error.
    echo.
    pause
)

endlocal
