@echo off
cd /d %~dp0
echo Starting Zumen Vector Kobo...
echo.
set "PYCMD="
py -3 --version >nul 2>nul && set "PYCMD=py -3"
if not defined PYCMD python --version >nul 2>nul && set "PYCMD=python"
if not defined PYCMD if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set "PYCMD=%LocalAppData%\Programs\Python\Python313\python.exe"
if not defined PYCMD if exist "%LocalAppData%\Programs\Python\Python312\python.exe" set "PYCMD=%LocalAppData%\Programs\Python\Python312\python.exe"
if not defined PYCMD if exist "%LocalAppData%\Programs\Python\Python311\python.exe" set "PYCMD=%LocalAppData%\Programs\Python\Python311\python.exe"
if not defined PYCMD goto no_python
echo Python found: %PYCMD%
if exist .venv\Scripts\python.exe goto have_venv
echo First-time setup. This can take a few minutes.
%PYCMD% -m venv .venv
if errorlevel 1 goto error
:have_venv
.venv\Scripts\python.exe -c "import flask,cv2,reportlab,fitz,rapidocr,PIL" >nul 2>nul
if not errorlevel 1 goto run
echo Installing required parts. First time only.
.venv\Scripts\python.exe -m pip install -r app\requirements.txt
if errorlevel 1 goto error
:run
echo Opening browser...
cd app
..\.venv\Scripts\python.exe server.py
echo.
echo Server stopped.
pause
exit /b 0
:no_python
echo Python was not found.
echo Install Python 3.11 or later from python.org.
echo Check "Add python.exe to PATH" during installation.
echo Then open START_Windows.bat again.
start https://www.python.org/downloads/windows/
pause
exit /b 1
:error
echo.
echo Setup failed. Check internet connection and try again.
pause
exit /b 1
