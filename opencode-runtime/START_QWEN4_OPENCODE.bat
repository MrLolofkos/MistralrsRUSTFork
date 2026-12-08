@echo off
chcp 65001 >nul
setlocal EnableExtensions

title Qwen4-35B-A3B Q6_K + Official MTP Q8_0 - MistralrsRUSTFork OpenCode Server (:8081)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem Auto-detect mistralrs.exe (works both in Release ZIP folder and in cloned repo)
set "EXE="
if exist "%ROOT%\mistralrs.exe" set "EXE=%ROOT%\mistralrs.exe"
if "%EXE%"=="" if exist "%ROOT%\target\release\mistralrs.exe" set "EXE=%ROOT%\target\release\mistralrs.exe"
if "%EXE%"=="" if exist "%ROOT%\..\target\release\mistralrs.exe" set "EXE=%ROOT%\..\target\release\mistralrs.exe"
if "%EXE%"=="" if exist "%ROOT%\mistral.rs\target\release\mistralrs.exe" set "EXE=%ROOT%\mistral.rs\target\release\mistralrs.exe"

rem Auto-detect user model directory (can be overridden by setting MODEL_DIR before running)
if "%MODEL_DIR%"=="" set "MODEL_DIR=%USERPROFILE%\Desktop\AI\models\Qwen4-35B-A3B-Heretic"
if "%MODEL_FILE%"=="" set "MODEL_FILE=Qwen4-35B-A3B-Heretic-Q6_K.gguf"

rem Auto-detect Official MTP Head (prefers Q8_0, falls back to Q4_K_M)
set "MTP_FILE=%MODEL_DIR%\mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf"
if not exist "%MTP_FILE%" if exist "%MODEL_DIR%\mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf" (
    set "MTP_FILE=%MODEL_DIR%\mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"
)

set "OPENCODE_EXE=%LOCALAPPDATA%\Programs\ai.opencode.desktop\OpenCode.exe"
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8081"

if "%EXE%"=="" (
    echo [ERROR] mistralrs.exe not found next to this script or in target\release\.
    echo         Download the Release ZIP or build with:
    echo         cargo build --release --features cuda --bin mistralrs
    pause
    exit /b 1
)

if not exist "%MODEL_DIR%\%MODEL_FILE%" (
    echo ============================================================================
    echo  [ERROR] Model file not found:
    echo          "%MODEL_DIR%\%MODEL_FILE%"
    echo ============================================================================
    echo  Please place the GGUF model + MTP head into:
    echo    %USERPROFILE%\Desktop\AI\models\Qwen4-35B-A3B-Heretic\
    echo.
    echo  Download from HuggingFace (Synthetics):
    echo    https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF
    echo      - Qwen4-35B-A3B-Heretic-Q6_K.gguf
    echo      - mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf
    echo ============================================================================
    pause
    exit /b 1
)

rem If server is already listening on %PORT%, just open OpenCode cleanly
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/v1/models' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Qwen4 server is already running on http://127.0.0.1:%PORT%/v1
    if exist "%OPENCODE_EXE%" (
        echo [INFO] Opening OpenCode...
        start "" "%OPENCODE_EXE%"
    )
    exit /b 0
)

rem Auto-detect primary LAN IPv4 (Wi-Fi / Ethernet)
set "LAN_IP=127.0.0.1"
if exist "%ROOT%\tools\get_lan_ip.ps1" (
    for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\get_lan_ip.ps1"`) do set "LAN_IP=%%I"
)

rem Check Windows Firewall rule for LocalMind Wi-Fi access
set "FW_OK=0"
netsh advfirewall firewall show rule name="Qwen4 mistralrs LocalMind %PORT%" >nul 2>&1
if not errorlevel 1 set "FW_OK=1"

rem Portable CUDA runtime paths (bundled DLLs first, then system CUDA Toolkit)
set "PATH=%ROOT%;%ROOT%\bin;%ROOT%\tools\cudalibs\bin;%CUDA_PATH%\bin;C:\CUDA\v13.4\bin;C:\CUDA\v13.4\bin\x64;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%"

rem Official Qwen4 MTP Q8_0 + STRATA-Rust Datacenter Runtime (100% Lossless Intelligence)
if exist "%MTP_FILE%" (
    set "MISTRALRS_MTP_GGUF=%MTP_FILE%"
) else (
    echo [WARN] MTP sidecar not found in "%MODEL_DIR%" - running without MTP.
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

set "JINJA_ARG="
if exist "%ROOT%\tools\qwen4_opencode.jinja" set "JINJA_ARG=--jinja-explicit "%ROOT%\tools\qwen4_opencode.jinja""

echo ============================================================================
echo  Qwen4-35B-A3B Q6_K + Official MTP Q8_0 - MistralrsRUSTFork (OpenCode)
echo ============================================================================
echo  Model Directory         : %MODEL_DIR%
echo  OpenCode (PC Local)     : http://127.0.0.1:%PORT%/v1  (model: default)
echo  LocalMind (Phone Wi-Fi) : http://%LAN_IP%:%PORT%/v1
echo  Web UI (PC or Phone)    : http://%LAN_IP%:%PORT%/ui
echo  Max Context             : 262144 tokens (8K Anti-WDDM-Cliff GPU QSA + 256K Host-Spill)
echo  Official MTP Head       : %MTP_FILE% (n_predict=%MISTRALRS_MTP_N_PREDICT%, 100%% Lossless)
echo  STRATA Hybrid MoE       : %MISTRALRS_MOE_THREADS% Physical Cores + 8/8 Full Experts (0%% Pruning)
echo  5-Layer Safety Guard    : Phase-Isolated LoopGuard + Soft Think=%MISTRALRS_REASONING_MAX_TOKENS% + TopK=%MISTRALRS_DEFAULT_TOP_K%
echo ============================================================================
if "%FW_OK%"=="0" (
    echo  [TIP] Phone Wi-Fi Firewall rule for port %PORT% not detected yet.
    echo        Run ALLOW_LOCALMIND_PORT_8081.bat once as Administrator if needed.
    echo ============================================================================
)
echo.

if "%MISTRALRS_AUTO_WARMUP%"=="1" (
    if exist "%ROOT%\tools\warmup_qwen4.ps1" (
        start "" /B powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\warmup_qwen4.ps1" -Port %PORT% -LaunchApp opencode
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
  %JINJA_ARG% ^
  -m "%MODEL_DIR%" ^
  -f "%MODEL_FILE%"

if errorlevel 1 (
    echo.
    echo [ERROR] Server exited with code %errorlevel%.
    pause
)
endlocal
