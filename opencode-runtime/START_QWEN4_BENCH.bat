@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "EXE=%ROOT%\mistral.rs\target\release\mistralrs.exe"
set "EXE_NEW=%ROOT%\mistral.rs\target\release\mistralrs_new.exe"
if exist "%EXE_NEW%" (
    move /Y "%EXE_NEW%" "%EXE%" >nul 2>&1
    if not errorlevel 1 echo [INFO] Upgraded mistralrs.exe to latest optimized build.
)
set "MODEL_DIR=C:\Users\Coca Cola\Desktop\AI\models\Qwen4-35B-A3B-Heretic"
set "MODEL_FILE=Qwen4-35B-A3B-Heretic-Q6_K.gguf"

set "PATH=C:\CUDA\v13.4\bin;C:\CUDA\v13.4\bin\x64;%ROOT%\tools\cudalibs\bin;%PATH%"
set "MISTRALRS_MOE_RAM_MB=0"
set "MISTRALRS_MOE_THREADS=12"
set "MISTRALRS_QSA_GPU_KV_LIMIT=16384"
set "MISTRALRS_QWEN4_TEXT_ONLY=1"
set "MISTRALRS_MOE_STATS=1"
set "MISTRALRS_PROFILE_TOKEN=1"
set "RUST_LOG=info"

"%EXE%" bench ^
  --dtype bf16 ^
  --seed 42 ^
  -m "%MODEL_DIR%" ^
  -f "%MODEL_FILE%" ^
  --prompt-len 128,512 ^
  --gen-len 128 ^
  --depth 4 ^
  --warmup 1 ^
  --iterations 2

pause
endlocal
