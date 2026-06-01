@echo off
echo =======================================================
echo   LEXISIGN AI - Local Server Launcher
echo =======================================================
echo.
echo Starting server on http://localhost:3000 ...
echo Press Ctrl+C in this terminal window to stop the server.
echo.
start http://localhost:3000
python -m http.server 3000
