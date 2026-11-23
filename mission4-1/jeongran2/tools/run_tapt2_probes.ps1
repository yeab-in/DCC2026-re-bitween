# TAPT2 probe 재실행 (run_tapt_cont.ps1 줄바꿈 누락으로 빠진 2개). GPU 0. UTF-8 BOM.
$root = "C:\Users\User\Desktop\wavvec\Mission4"; $py = "$root\.venv\Scripts\python.exe"; $q = "E:\Mission4_ckpt\queue.log"; $E = "E:\Mission4_ckpt"; $Device = "cuda:0"
Set-Location $root; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$base = @("--device", $Device, "--jaccard_weight", "1.0", "--atleast1", "1.0", "--pos_weight", "sqrt", "--ema", "0.999")
$jobs = @(
  @("audio_probe_hubert_tapt2_r2_ema", @("--feat_dir", "$E\audio_feats_hubert_tapt2")),
  @("audio_probe_hubert_tapt2_attnconv40_r2_ema", @("--feat_dir", "$E\audio_feats_hubert_tapt2", "--frame_dir", "$E\hubert_tapt2_frames", "--frame_layers", "6,12", "--frame_conv", "3", "--frame_drop", "0.1"))
)
foreach ($j in $jobs) {
    $n = $j[0]
    "[$(Get-Date -Format s)] START $n : $Device" | Out-File -Append -Encoding utf8 $q
    $a = @("notebooks\train_audio_probe.py") + $j[1] + @("--out_dir", "ckpt\$n") + $base
    $p = Start-Process -FilePath $py -NoNewWindow -Wait -PassThru -ArgumentList $a -RedirectStandardOutput "$root\ckpt\$n.stdout.log" -RedirectStandardError "$root\ckpt\$n.stdout.err.log"
    "[$(Get-Date -Format s)] END $n exit=$($p.ExitCode)" | Out-File -Append -Encoding utf8 $q
}