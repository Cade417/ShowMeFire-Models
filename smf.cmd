@echo off
rem The one front door to this repo (see smf\__init__.py). Always uses this repo's own .venv, whatever Python is on PATH.
setlocal
set "SMF_ROOT=%~dp0"
if not exist "%SMF_ROOT%.venv\Scripts\python.exe" (
  echo smf: no virtual environment at %SMF_ROOT%.venv
  echo Create it once:  python -m venv .venv   then   .venv\Scripts\python.exe -m pip install -r requirements.txt
  exit /b 2
)
pushd "%SMF_ROOT%"
".venv\Scripts\python.exe" -m smf %*
set "SMF_EXIT=%ERRORLEVEL%"
popd
exit /b %SMF_EXIT%
