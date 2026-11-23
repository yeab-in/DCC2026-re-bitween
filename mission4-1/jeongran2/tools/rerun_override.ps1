# 기존 실행의 args를 그대로 쓰고, 지정한 인자만 바꾸거나 더해 다시 학습한다. 결과는 E:\Mission4_ckpt\{NewName}.
# 사용: rerun_override.ps1 -Script train_causal.py -Src qwen25_14b_a1_ema -NewName qwen25_14b_a1_ema_ev4 -Overrides "evals_per_epoch=4;patience=8"
#   -Src: E:\Mission4_ckpt 아래 실행 이름, 또는 train_log.txt가 있는 폴더 경로
#   -WaitPids "p1,p2" -Devices "cuda:0,cuda:1": 나열한 학습 프로세스 중 먼저 끝나는 것의 GPU에서 시작한다
# 주의: PowerShell 5.1이 한글 주석을 읽도록 UTF-8 BOM으로 저장한다.
param([string]$Script, [string]$Src, [string]$NewName, [string]$Overrides, [string]$WaitPids = "", [string]$Devices = "")
$root = "C:\Users\User\Desktop\wavvec\Mission4"; $py = "$root\.venv\Scripts\python.exe"; $outRoot = "E:\Mission4_ckpt"
Set-Location $root
$ov = [ordered]@{}
foreach ($kv in ($Overrides -split ';')) { if ($kv) { $p = $kv -split '=', 2; $ov[$p[0]] = $p[1] } }
$ov["out_dir"] = "$outRoot\$NewName"
if ($WaitPids) {
    $pids = $WaitPids -split ','; $devs = $Devices -split ','
    "[$(Get-Date -Format s)] WAIT $NewName : pids $WaitPids" | Out-File -Append -Encoding utf8 "$outRoot\queue.log"
    $free = -1
    while ($free -lt 0) {
        for ($i = 0; $i -lt $pids.Count; $i++) {
            if (-not (Get-Process -Id ([int]$pids[$i]) -ErrorAction SilentlyContinue)) { $free = $i; break }
        }
        if ($free -lt 0) { Start-Sleep 60 }
    }
    $ov["device"] = $devs[$free]
}
$srcDir = if ($Src -match '[\\/]') { $Src } else { "$outRoot\$Src" }
$line = Get-Content "$srcDir\train_log.txt" -Encoding utf8 | Where-Object { $_ -match '\] args \{' } | Select-Object -First 1
$cfg = ($line -replace '^.*\] args ', '') | ConvertFrom-Json
$argv = @("notebooks\$Script"); $seen = @{}
foreach ($p in $cfg.PSObject.Properties) {
    $v = [string]$p.Value; $seen[$p.Name] = 1
    if ($ov.Contains($p.Name)) { $v = $ov[$p.Name] }
    if ($v -eq "" -or $v -eq "None") { continue }
    $argv += "--$($p.Name)"; $argv += $v
}
foreach ($k in $ov.Keys) { if (-not $seen.ContainsKey($k)) { $argv += "--$k"; $argv += $ov[$k] } }  # 원래 args에 없던 인자
"[$(Get-Date -Format s)] START $NewName : $($argv -join ' ')" | Out-File -Append -Encoding utf8 "$outRoot\queue.log"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$proc = Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$outRoot\$NewName.stdout.txt" -RedirectStandardError "$outRoot\$NewName.stderr.txt"
"[$(Get-Date -Format s)] END $NewName exit=$($proc.ExitCode)" | Out-File -Append -Encoding utf8 "$outRoot\queue.log"
