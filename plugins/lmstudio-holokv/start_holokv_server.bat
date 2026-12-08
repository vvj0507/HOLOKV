@echo off
chcp 65001 >nul
cd /d "%~dp0..\.."
set MODEL_ID=%1
if "%MODEL_ID%"=="" set MODEL_ID=Qwen/Qwen3-8B
echo [HoloKV] Starting local 4-bit + HoloKV uint8 KV-Cache server for %MODEL_ID% on port 8765...
echo [HoloKV] Tip: pass your 9B model path/ID as argument, e.g.: start_holokv_server.bat D:\models\my-9b-hf
python -m holokv.server --model "%MODEL_ID%" --load-in-4bit --mode holokv_adaptive --port 8765
pause
