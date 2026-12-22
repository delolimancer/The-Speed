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
if errorlevel 1 pause
