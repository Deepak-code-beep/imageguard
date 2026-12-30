@echo off
setlocal
cd /d "%~dp0"
echo IMAGEGUARD 4 - Desktop setup and launch
if exist ".imageguard-env\Scripts\python.exe" goto configured
py -3.11 -c "import sys; assert sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 goto py311
py -3.12 -c "import sys; assert sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 goto py312
python -c "import sys; assert sys.maxsize>2**32 and sys.version_info[:2] in ((3,11),(3,12))" >nul 2>&1
if not errorlevel 1 goto normal
echo Python 3.11 or 3.12 x64 is required. Trying Windows Package Manager.
winget install --id Python.Python.3.11 --exact --scope user --source winget
if errorlevel 1 goto fail
"%LOCALAPPDATA%\Programs\Python\Python311\python.exe" desktop_setup.py
goto done
:configured
".imageguard-env\Scripts\python.exe" desktop_setup.py
goto done
:py311
py -3.11 desktop_setup.py
goto done
:py312
py -3.12 desktop_setup.py
goto done
:normal
python desktop_setup.py
:done
if not errorlevel 1 exit /b 0
:fail
echo Setup did not finish. Check the message above and the README.
pause
exit /b 1
