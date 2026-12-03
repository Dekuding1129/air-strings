@echo off
cd /d "%~dp0"
start "Air Strings web server" /min ".venv\Scripts\python.exe" -m http.server 8000 --directory web
timeout /t 2 >nul
start "" http://localhost:8000
