@echo off
rem Double-click to start or resume AnuLM training. It goes on from the last saved point; posts passed models
title AnuLM training - keep this window open
cd /d "%~dp0"
if exist "C:\workspace\AnuLM-clean\tools\train_queue.py" cd /d "C:\workspace\AnuLM-clean"
set PY=C:\Users\mobirizer\AppData\Local\Python\pythoncore-3.14-64\python.exe
if not exist "%PY%" set PY=python
"%PY%" -X utf8 tools\train_queue.py status
echo.
echo Training runs in this window. Keep it open. To stop, close it; double-click again to go on.
echo.
:again
"%PY%" -X utf8 tools\train_queue.py run
if %errorlevel%==4 (
  echo The graphics card is hot. Going on in 10 minutes.
  timeout /t 600 /nobreak >nul
  goto again
)
echo.
"%PY%" -X utf8 tools\train_queue.py status
pause
