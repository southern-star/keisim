@echo off
rem KeiBench launcher (scripts/launcher.py): start and stop evaluate.py runs from a window. Double-click to open.
cd /d "%~dp0"
where uv >nul 2>nul || set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
uv run scripts/launcher.py
if errorlevel 1 pause
