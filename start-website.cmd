@echo off
rem Starts the database, backend and frontend, then opens the website.
cd /d "%~dp0"
set "TOOLS=E:\bc-tools"
set "PATH=%TOOLS%\node-v22.24.0-win-x64;%PATH%"
netstat -an | findstr /c:"127.0.0.1:3306 " | findstr LISTENING >nul || start "Breast AI - database" /min "%TOOLS%\mysql-8.4.9-winx64\bin\mysqld.exe" --no-defaults "--datadir=%TOOLS%\mysql-app-data" --port=3306 --bind-address=127.0.0.1 --mysqlx=OFF --console
ping -n 7 127.0.0.1 >nul
netstat -an | findstr /c:"127.0.0.1:8000 " | findstr LISTENING >nul || start "Breast AI - backend" /min /d "%~dp0backend" "%~dp0.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
netstat -an | findstr /c:"127.0.0.1:5173 " | findstr LISTENING >nul || start "Breast AI - frontend" /min /d "%~dp0frontend" cmd /c npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
rem Optional: the local language model for the question box. Without it the website still works and shows the matching notes.
set "OLLAMA_MODELS=%TOOLS%\ollama-models"
set "OLLAMA_HOST=127.0.0.1:11434"
if not exist "%TOOLS%\ollama\ollama.exe" goto :noai
netstat -an | findstr /c:"127.0.0.1:11434 " | findstr LISTENING >nul || start "Breast AI - language model" /min "%TOOLS%\ollama\ollama.exe" serve
:noai
ping -n 10 127.0.0.1 >nul
start "" http://127.0.0.1:5173