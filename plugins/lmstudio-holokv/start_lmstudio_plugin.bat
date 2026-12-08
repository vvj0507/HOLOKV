@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [HoloKV] Starting LM Studio Generator Plugin in dev mode (lms dev)...
lms dev
pause
