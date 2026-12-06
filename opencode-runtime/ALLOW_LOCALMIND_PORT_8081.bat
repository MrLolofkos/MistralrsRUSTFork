@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8081"
set "RULE_NAME=Qwen4 mistralrs LocalMind %PORT%"

rem Check for Administrator privileges; self-elevate cleanly if needed
net session >nul 2>&1
if errorlevel 1 (
    echo [INFO] Requesting Administrator permission to open Windows Firewall TCP port %PORT% for LocalMind on Wi-Fi...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -ArgumentList '%PORT%' -Verb RunAs"
    exit /b 0
)

echo ============================================================================
echo  Opening Windows Firewall Inbound TCP Port %PORT% (Private / Domain LAN)
echo ============================================================================

netsh advfirewall firewall delete rule name="%RULE_NAME%" >nul 2>&1
netsh advfirewall firewall add rule name="%RULE_NAME%" dir=in action=allow protocol=TCP localport=%PORT% profile=private,domain enable=yes
if errorlevel 1 (
    echo [ERROR] Failed to add firewall rule!
    pause
    exit /b 1
)

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "LAN_IP=127.0.0.1"
for /f "usebackq delims=" %%I in (`powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\tools\get_lan_ip.ps1"`) do set "LAN_IP=%%I"

echo.
echo [OK] Firewall rule "%RULE_NAME%" is now ACTIVE!
echo.
echo  In LocalMind on your phone (same Wi-Fi network):
echo    Provider : OpenAI-Compatible / Custom Server
echo    Base URL : http://%LAN_IP%:%PORT%/v1
echo    Model    : default
echo    API Key  : local-qwen4  (or blank)
echo.
pause
endlocal
