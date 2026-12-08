@echo off
chcp 65001 >nul
setlocal EnableExtensions

title Qwen4-35B Q6_K + Official MTP Q8_0 - DeepSeek Harness Server (:8081)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "EXE=%ROOT%\mistral.rs\target\release\mistralrs.exe"
set "EXE_NEW=%ROOT%\mistral.rs\target\release\mistralrs_new.exe"
if exist "%EXE_NEW%" (
    move /Y "%EXE_NEW%" "%EXE%" >nul 2>&1
    if not errorlevel 1 echo [INFO] Upgraded mistralrs.exe to latest optimized build.
)
set "MODEL_DIR=%USERPROFILE%\Desktop\AI\models\Qwen4-35B-A3B-Heretic"
set "MODEL_FILE=Qwen4-35B-A3B-Heretic-Q6_K.gguf"
set "MTP_FILE=%MODEL_DIR%\mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf"
set "HARNESS_EXE=%USERPROFILE%\AppData\Local\Programs\DeepSeek Harness\DeepSeek Harness.exe"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8081"

if not exist "%EXE%" (
    echo [ERROR] Binary not found: "%EXE%"
    pause
    exit /b 1
)

if not exist "%MODEL_DIR%\%MODEL_FILE%" (
    echo [ERROR] Model file not found: "%MODEL_DIR%\%MODEL_FILE%"
    pause
    exit /b 1
)

rem If server is already listening on %PORT%, just open DeepSeek Harness cleanly
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/v1/models' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Qwen4 server is already running on http://127.0.0.1:%PORT%/v1
    if exist "%HARNESS_EXE%" (
        echo [INFO] Opening DeepSeek Harness...
        start "" "%HARNESS_EXE%"
    )
    exit /b 0
)

rem CUDA 13.4 + curand64_10.dll runtime paths
set "PATH=C:\CUDA\v13.4\bin;C:\CUDA\v13.4\bin\x64;%ROOT%\tools\cudalibs\bin;%PATH%"

rem Official Qwen4 MTP Q8_0 + STRATA-Rust Datacenter Runtime (100% Lossless Intelligence)
if exist "%MTP_FILE%" (
    set "MISTRALRS_MTP_GGUF=%MTP_FILE%"
) else (
    echo [WARN] MTP sidecar not found: "%MTP_FILE%" - running without MTP.
    set "MISTRALRS_MTP_GGUF="
)
set "MISTRALRS_MTP_N_PREDICT=2"
set "MISTRALRS_MTP_EXPERTS_GPU=0"
set "MISTRALRS_SPEC_NGRAM=0"
set "MISTRALRS_DEFAULT_TOP_K=20"
set "MISTRALRS_REASONING_MAX_TOKENS=2560"
set "MISTRALRS_LOOP_GUARD=1"
set "MISTRALRS_TOOL_CALL_GRAMMAR=0"
set "MISTRALRS_TOOL_CALL_MAX_TOKENS=12288"
set "MISTRALRS_PREFIX_CACHE_MAX_RAM_MB=1024"
set "MISTRALRS_MOE_VRAM_MB=3450"
set "MISTRALRS_MOE_VRAM_RESERVE_MB=1060"
set "MISTRALRS_MOE_RAM_MB=0"
set "MISTRALRS_MOE_HOT_RAM_SLOTS=0"
set "MISTRALRS_MOE_THREADS=7"
set "MISTRALRS_STRATA_CORE_AFFINITY=1"
set "MISTRALRS_STRATA_PCIE_FRAC=0"
set "MISTRALRS_STRATA_ADAPT_FETCH=0"
set "MISTRALRS_STRATA_PREFILL_CPU_NT=0"
set "MISTRALRS_STRATA_L3_PF=1"
set "MISTRALRS_STRATA_ROUTE_TAIL_SKIP=0"
set "MISTRALRS_STRATA_SCRATCH_SLOTS=0"
set "MISTRALRS_MOE_WDDM_DOORBELL=1"
set "MISTRALRS_QSA_GPU_KV_LIMIT=8192"
set "MISTRALRS_PREFILL_CHUNK_TOKENS=1024"
set "MISTRALRS_QWEN4_TEXT_ONLY=1"
set "MISTRALRS_PLE_DIRECT_NVME=0"
set "MISTRALRS_MOE_STATS=0"
set "MISTRALRS_AUTO_WARMUP=1"
set "RUST_LOG=info"

echo ============================================================================
echo  Qwen4-35B-A3B Q6_K + Official MTP Q8_0 - DeepSeek Harness + Agent Teams
echo ============================================================================
echo  DeepSeek Harness Route  : qwen4-local / default (http://127.0.0.1:%PORT%/v1)
echo  Agent Teams + Subagents : ENABLED (defaultEnabled=true, maxDepth=2, maxActive=6)
echo  Reasoning Efforts       : off / low / medium / high / xhigh (100%% Lossless)
echo  Official MTP Head       : Q8_0 (n_predict=%MISTRALRS_MTP_N_PREDICT%, 0 MiB VRAM AVX2+FMA+F16C)
echo  STRATA Hybrid MoE       : %MISTRALRS_MOE_THREADS% Physical Zen3 Cores + 8/8 Full Experts (TailSkip=%MISTRALRS_STRATA_ROUTE_TAIL_SKIP%)
echo  Max Context             : 262144 tokens (8K Anti-WDDM-Cliff GPU QSA + 256K Host-Spill)
echo ============================================================================
echo.

if "%MISTRALRS_AUTO_WARMUP%"=="1" (
    if exist "%ROOT%\tools\warmup_qwen4.ps1" (
        start "" /B powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\warmup_qwen4.ps1" -Port %PORT% -LaunchApp harness
    )
)

"%EXE%" serve ^
  --host 0.0.0.0 ^
  --port %PORT% ^
  --dtype bf16 ^
  --max-seqs 1 ^
  --max-model-len 262144 ^
  --max-prefill-chunk-tokens 1024 ^
  --prefix-cache-n 4 ^
  --jinja-explicit "%ROOT%\tools\qwen4_opencode.jinja" ^
  -m "%MODEL_DIR%" ^
  -f "%MODEL_FILE%"

if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with code %errorlevel%.
    pause
)
endlocal
