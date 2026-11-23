# 지식 증류 (KLUE-TAPT, 2-fold OOF 교사) 파이프라인. 레시피는 ckpt\klue_tapt_labelattn_ema_awp와 같다.
# 교사 k: train_notfold{k}로 학습(dev로 early stopping) -> train_fold{k}의 모든 prefix 확률(train_probs_best.csv)
# 학생: 전체 train + soft_targets(두 교사 OOF 확률, 통화마다 한 교사만 존재) + soft_alpha 0.5
# 사용: kd_pipeline.ps1 -Stage teacher -Fold 0 -Device cuda:1 [-WaitPids 4084]
#       kd_pipeline.ps1 -Stage student -Device cuda:1
# 주의: PowerShell 5.1이 한글 주석을 읽도록 UTF-8 BOM으로 저장한다.
param([string]$Stage, [int]$Fold = 0, [string]$Device = "cuda:0", [string]$WaitPids = "", [double]$Alpha = 0.5)
$root = "C:\Users\User\Desktop\wavvec\Mission4"; $py = "$root\.venv\Scripts\python.exe"; $outRoot = "E:\Mission4_ckpt"
$src = "$root\ckpt\klue_tapt_labelattn_ema_awp"; $rerun = "$root\tools\rerun_override.ps1"
Set-Location $root
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$teachers = @("$outRoot\kd_teacher_klue_f0", "$outRoot\kd_teacher_klue_f1")
if ($Stage -eq "teacher") {
    $name = "kd_teacher_klue_f$Fold"
    $ov = "train=$root\prepared\text\train_notfold$Fold.jsonl;device=$Device"
    if ($WaitPids) { & $rerun -Script train_text.py -Src $src -NewName $name -Overrides $ov -WaitPids $WaitPids -Devices $Device }
    else { & $rerun -Script train_text.py -Src $src -NewName $name -Overrides $ov }
    "[$(Get-Date -Format s)] START ${name}_oof : eval_text_test --tag train --test train_fold$Fold.jsonl" | Out-File -Append -Encoding utf8 "$outRoot\queue.log"
    $p = Start-Process -FilePath $py -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$outRoot\${name}_oof.stdout.txt" -RedirectStandardError "$outRoot\${name}_oof.stderr.txt" `
        -ArgumentList @("tools\eval_text_test.py", "--ckpt_dir", "$outRoot\$name", "--tag", "train", "--test", "$root\prepared\text\train_fold$Fold.jsonl", "--device", $Device)
    "[$(Get-Date -Format s)] END ${name}_oof exit=$($p.ExitCode)" | Out-File -Append -Encoding utf8 "$outRoot\queue.log"
}
elseif ($Stage -eq "student") {
    while (-not ((Test-Path "$($teachers[0])\train_probs_best.csv") -and (Test-Path "$($teachers[1])\train_probs_best.csv") -and
                 (Select-String -Path "$outRoot\queue.log" -Pattern "END kd_teacher_klue_f1_oof" -Quiet) -and
                 (Select-String -Path "$outRoot\queue.log" -Pattern "END kd_teacher_klue_f0_oof" -Quiet))) { Start-Sleep 60 }
    $spec = "$outRoot\kd_teacher_klue_spec.json"
    $json = @{ models = $teachers; w = @(1.0, 1.0); kind = "prob" } | ConvertTo-Json
    [IO.File]::WriteAllText($spec, $json, (New-Object Text.UTF8Encoding $false))
    $tag = ([string]$Alpha).Replace(".", "")
    & $rerun -Script train_text.py -Src $src -NewName "klue_tapt_labelattn_ema_awp_kd$tag" -Overrides "soft_targets=$spec;soft_alpha=$Alpha;device=$Device"
}
