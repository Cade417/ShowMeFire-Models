@echo off
rem Double-click to bring this PC up to date with the server, then see which models need retraining.
rem   1. downloads new day bundles from R2 (api\scripts\pull_archives.ps1; safe to close, finished files are skipped)
rem   2. unpacks them into the training folders and checks the data
rem   3. prints what needs you. It never trains, releases, or deletes anything from R2.
rem Add --no-unpack or --dry-run to change step 2. Skip step 1 with: keep_up.bat --no-download
setlocal
set "HERE=%~dp0"
set "DOWNLOAD=1"
set "ARGS="
:parse
if "%~1"=="" goto parsed
if /I "%~1"=="--no-download" (set "DOWNLOAD=0") else (set "ARGS=%ARGS% %1")
shift
goto parse
:parsed
if "%DOWNLOAD%"=="1" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%HERE%..\api\scripts\pull_archives.ps1" -NoPause
  if errorlevel 1 (
    echo.
    echo The download step reported a problem, so the data may be behind. Continuing with what is already on this PC.
  )
)
echo.
call "%HERE%smf.cmd" keepup %ARGS%
echo.
pause
