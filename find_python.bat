@echo off
rem Looks for a Python that FrameForge's libraries support (3.11 to 3.13) and stores its command in %PY%.
rem Double-click this file to see which Pythons are installed. The other scripts call it with the word "quiet".
set PY=
for %%V in (3.13 3.12 3.11) do call :try %%V
if defined PY goto :found
python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
if not errorlevel 1 set PY=python
:found
if /i "%~1"=="quiet" exit /b 0
echo Pythons installed on this computer:
py -0p 2>nul
echo.
if defined PY echo A supported Python was found: %PY%
if not defined PY echo No supported Python (3.11 to 3.13) found. That is fine: install_and_run.bat downloads a private Python 3.12 for you.
echo.
pause
exit /b 0
:try
if defined PY exit /b 0
py -%1 -c "import sys" >nul 2>nul
if not errorlevel 1 set PY=py -%1
exit /b 0
