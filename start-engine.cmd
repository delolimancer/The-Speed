@echo off
rem Starts the fast engine (127.0.0.1:8766). Close this window to stop it.
title The;Speed engine
if not exist "%~dp0native\engine\thespeed_engine.exe" (
  echo The engine is not built yet. See "Run the native engine" in README.md.
  pause
  exit /b 1
)
cd /d "%~dp0native\engine"
"%~dp0native\engine\thespeed_engine.exe"
:stopped
set code=%errorlevel%
rem 0: another window already runs it
if "%code%"=="0" goto running
rem 1: it could not start (the line above says why); -1073741510: Ctrl+C
if "%code%"=="1" goto wait
if "%code%"=="-1073741510" exit /b 0
set /a restarts+=1
if %restarts% gtr 10 goto wait
echo.
echo %time:~0,8%  The engine stopped (code %code%). The PC was probably out of memory: close some tabs or apps.
echo It starts again in 10 seconds.
%SystemRoot%\System32\timeout.exe /t 10 /nobreak >nul
"%~dp0native\engine\thespeed_engine.exe"
goto stopped
:wait
pause
exit /b
:running
echo.
echo The engine is already running in another window, so this one is not needed.
echo The;Speed can use it now. You can close this window.
pause
