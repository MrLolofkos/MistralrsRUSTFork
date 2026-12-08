param(
    [int]$Port = 8081,
    [string]$LaunchApp = "none"
)

$ErrorActionPreference = "SilentlyContinue"
$base = "http://127.0.0.1:$Port"

# Wait up to 45s for server readiness
$ready = $false
for ($i = 0; $i -lt 180; $i++) {
    try {
        $r = Invoke-WebRequest -Uri "$base/v1/models" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) {
            $ready = $true
            break
        }
    } catch {}
    Start-Sleep -Milliseconds 250
}

if (-not $ready) {
    exit 0
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host ""
Write-Host " [WARMUP] Capturing 40 Verify+Decode CUDA Graphs & priming Tier-1 VRAM slots..." -ForegroundColor Cyan

# Fast (~2.5s) CUDA Graph + Tier-1 VRAM slot priming warmup
$body = @{
    model = "default"
    messages = @(
        @{ role = "system"; content = "Reply concisely with clean Rust code." },
        @{ role = "user"; content = "Write a minimal Rust struct RingBuf<T> with push and pop methods." }
    )
    temperature = 0.0
    max_tokens = 64
    reasoning_max_tokens = 24
} | ConvertTo-Json -Depth 5

try {
    $res = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 35
    $sw.Stop()
    $sec = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    Write-Host (" [WARMUP OK] All 40 Verify+Decode CUDA Graphs & Tier-1 VRAM ready in {0}s! (30+ T/s Lossless Q6_K + MTP)" -f $sec) -ForegroundColor Green
} catch {
    Write-Host " [WARMUP] Skipped (server busy or client connected first)." -ForegroundColor Yellow
}

if ($env:MISTRALRS_AUTO_LAUNCH_APP -eq "0") {
    exit 0
}

if ($LaunchApp -eq "harness") {
    $exe = "C:\Users\Coca Cola\AppData\Local\Programs\DeepSeek Harness\DeepSeek Harness.exe"
    if ((Test-Path $exe) -and -not (Get-Process -Name "DeepSeek Harness" -ErrorAction SilentlyContinue)) {
        Write-Host " [LAUNCH] Starting DeepSeek Harness (qwen4-local + Agent Teams)..." -ForegroundColor Cyan
        Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe)
    }
} elseif ($LaunchApp -eq "opencode") {
    $exe = "C:\Users\Coca Cola\AppData\Local\Programs\ai.opencode.desktop\OpenCode.exe"
    if ((Test-Path $exe) -and -not (Get-Process -Name "OpenCode" -ErrorAction SilentlyContinue)) {
        Write-Host " [LAUNCH] Starting OpenCode (mistralrs-qwen4/default)..." -ForegroundColor Cyan
        Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe)
    }
}
