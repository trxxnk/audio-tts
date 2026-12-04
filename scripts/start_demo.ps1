$ErrorActionPreference = "Continue"
$root = "D:\mycode\audio-tts"
$env:TTS_GATEWAY_URL = "http://127.0.0.1:9500"
$env:TTS_DEMO_PORT = "9520"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\.logs"
New-Item -ItemType Directory -Force -Path $log | Out-Null
foreach ($c in Get-NetTCPConnection -LocalPort 9520 -ErrorAction SilentlyContinue) {
    Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 1
Remove-Item "$log\demo.out.log", "$log\demo.err.log" -ErrorAction SilentlyContinue
$p = Start-Process -FilePath $py -WorkingDirectory "$root\gateway\tts-gateway" `
    -ArgumentList @("demo\app.py") `
    -RedirectStandardOutput "$log\demo.out.log" -RedirectStandardError "$log\demo.err.log" `
    -PassThru -WindowStyle Hidden
Write-Output "demo pid=$($p.Id) http://127.0.0.1:9520"
