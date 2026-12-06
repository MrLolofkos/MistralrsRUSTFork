$ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {
    $_.IPAddress -notlike '127.*' -and
    $_.IPAddress -notlike '169.254.*' -and
    $_.IPAddress -notlike '192.168.56.*' -and
    $_.PrefixOrigin -ne 'WellKnown'
}
$pri = $ips | Where-Object {
    $_.IPAddress -like '192.168.*' -or
    $_.IPAddress -like '10.*' -or
    $_.IPAddress -match '^172\.(1[6-9]|2[0-9]|3[0-1])\.'
} | Select-Object -First 1
if (-not $pri) {
    $pri = $ips | Select-Object -First 1
}
if ($pri) {
    Write-Output $pri.IPAddress
} else {
    Write-Output '127.0.0.1'
}
