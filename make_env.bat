@echo off
rem Creates the private environment in the .venv folder.
rem It uses a supported Python (3.11 to 3.13) if the computer has one. Otherwise (for example when you only have Python 3.14 or newer,
rem which some libraries do not support yet) it downloads a private copy of Python 3.12: about 30 MB, no admin rights,
rem and your own Python is not touched.
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
  if errorlevel 1 rmdir /s /q .venv
)
if exist .venv\Scripts\python.exe exit /b 0
call find_python.bat quiet
if defined PY (
  %PY% -m venv .venv
)
if exist .venv\Scripts\python.exe exit /b 0

echo.
echo This computer has no Python that FrameForge supports. That is fine.
echo Downloading a private copy of Python 3.12 now. This needs internet.
set BASEPY=
python -c "import sys" >nul 2>nul
if not errorlevel 1 set BASEPY=python
if not defined BASEPY py -c "import sys" >nul 2>nul
if not defined BASEPY if not errorlevel 1 set BASEPY=py
if not defined BASEPY goto :nopython
if exist .uvtool rmdir /s /q .uvtool
%BASEPY% -m venv .uvtool
if not exist .uvtool\Scripts\python.exe goto :helperfail
.uvtool\Scripts\python.exe -m pip install --quiet uv
if errorlevel 1 goto :helperfail
.uvtool\Scripts\uv.exe venv --seed --python-preference only-managed --python 3.12 .venv
if errorlevel 1 goto :pyfail
rmdir /s /q .uvtool
if not exist .venv\Scripts\python.exe goto :pyfail
exit /b 0

:nopython
echo.
echo No Python was found at all. Please install Python 3.12 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during the install. Then run this again.
exit /b 1
:helperfail
echo.
echo Could not set up the download helper. Check your internet connection and try again.
exit /b 1
:pyfail
echo.
echo Could not download Python 3.12. Check your internet connection and try again.
echo Or install Python 3.12 yourself from https://www.python.org/downloads/ and run this again.
if exist .uvtool rmdir /s /q .uvtool
exit /b 1
