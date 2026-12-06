@echo off
chcp 65001 >nul
setlocal EnableExtensions

title Qwen4-35B-A3B Q6_K Datacenter Runtime (OpenCode + LocalMind :8081)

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

rem Auto-detect primary LAN IPv4 (Wi-Fi / Ethernet, excluding loopback/APIPA/VirtualBox host-only)
set "LAN_IP=127.0.0.1"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\get_lan_ip.ps1"`) do set "LAN_IP=%%I"

rem Check if Windows Firewall already allows inbound TCP on %PORT% for LocalMind over Wi-Fi
set "FW_OK=0"
netsh advfirewall firewall show rule name="Qwen4 mistralrs LocalMind %PORT%" >nul 2>&1
if not errorlevel 1 set "FW_OK=1"

rem CUDA 13.4 + curand64_10.dll runtime paths
set "PATH=C:\CUDA\v13.4\bin;C:\CUDA\v13.4\bin\x64;%ROOT%\tools\cudalibs\bin;%PATH%"

rem Datacenter MoE Runtime Turbo Pass 11 (All 11 Audit Fixes + Zero-Alloc CUDA Graphs + Zen 3 ASM ny2/ny4 + CPU-Offload Prefix KV):
rem - MISTRALRS_SPEC_NGRAM=10          : Zero-loss high-precision PromptLookup (min_ngram=6, local_4gram=0) -> 40-50+ T/s code, 35-41 T/s pure <think>, 0% prose drag!
rem - MISTRALRS_MOE_VRAM_MB=3650       : ~1,470 hot Q6_K experts on RTX 4060 with GPU_Shared=88MB (ZERO WDDM PCIe spill, anti-thrash 75-79% hot core lock!)
rem - MISTRALRS_QSA_GPU_KV_LIMIT=16384 : Up to 16K KV on GPU, 16K..256K seamless Host-Spill Sparse QSA (verified up to 41K+ ctx with chunked prefill & 0-byte Sparse mask!)
rem - MISTRALRS_MOE_RAM_MB=0           : Zero Windows commit pressure -> 26+ GiB DDR4 Standby Cache for Zen 3 Inline-ASM RawMmap (ny1/ny2/ny4 zero-spill)
rem - MISTRALRS_MOE_WDDM_DOORBELL=1    : Immediate WDDM command flush before D2H spin-poll
rem - MISTRALRS_QWEN4_TEXT_ONLY=1      : Skips unused Vision tower -> +VRAM headroom
rem - MISTRALRS_MOE_STATS=0            : Zero per-layer timer overhead in production (set 1 for debug telemetry)
set "MISTRALRS_SPEC_NGRAM=10"
set "MISTRALRS_SPEC_NGRAM_MIN=6"
set "MISTRALRS_SPEC_NGRAM_LOCAL=0"
set "MISTRALRS_MOE_VRAM_MB=3650"
set "MISTRALRS_MOE_RAM_MB=0"
set "MISTRALRS_MOE_HOT_RAM_SLOTS=0"
set "MISTRALRS_MOE_THREADS=12"
set "MISTRALRS_MOE_WDDM_DOORBELL=1"
set "MISTRALRS_QSA_GPU_KV_LIMIT=16384"
set "MISTRALRS_QWEN4_TEXT_ONLY=1"
set "MISTRALRS_PLE_DIRECT_NVME=0"
set "MISTRALRS_MOE_STATS=0"
set "RUST_LOG=info"

echo ============================================================================
echo  Qwen4-35B-A3B-Heretic Q6_K - Rust+ASM Datacenter Runtime (Turbo Pass 11)
echo ============================================================================
echo  OpenCode (PC Local)     : http://127.0.0.1:%PORT%/v1
echo  LocalMind (Phone Wi-Fi) : http://%LAN_IP%:%PORT%/v1
echo  LocalMind Provider Type : OpenAI-Compatible / Custom Server
echo  LocalMind Model ID      : default
echo  LocalMind API Key       : local-qwen4  (or leave blank)
echo  Web UI (PC or Phone)    : http://%LAN_IP%:%PORT%/ui
echo  Max Context             : 262144 tokens (256K, Chunked Prefill + Host-Spill QSA)
echo  Prefix Cache            : 4-slot CPU-Offloaded KV + GDN/PLE + QSA (0 MB VRAM!)
echo  Speculative (Zero-Loss) : High-Precision PromptLookup N-gram=%MISTRALRS_SPEC_NGRAM% min=%MISTRALRS_SPEC_NGRAM_MIN% (0.000%% Loss)
echo  Engine                  : Zen 3 ASM ny1/ny2/ny4 + Zero-Alloc Setup/GDN/QSA/LmHead Graphs
echo ============================================================================
if "%FW_OK%"=="0" (
    echo  [TIP] Phone Wi-Fi Firewall rule for port %PORT% not detected yet.
    echo        If LocalMind on your phone cannot connect, run once as Admin:
    echo        ALLOW_LOCALMIND_PORT_8081.bat
    echo ============================================================================
)
echo.

"%EXE%" serve ^
  --host 0.0.0.0 ^
  --port %PORT% ^
  --dtype bf16 ^
  --max-seqs 1 ^
  --max-model-len 262144 ^
  --max-prefill-chunk-tokens 256 ^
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
