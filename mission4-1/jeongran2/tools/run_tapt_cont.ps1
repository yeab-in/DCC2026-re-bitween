# TAPT 연장(23,000 step 추가) -> 특징 재추출 -> r2_ema probe. e5·DeBERTa 증류가 둘 다 끝나면, 나중에 끝난 쪽 GPU에서 시작한다.
# (먼저 끝난 쪽 GPU는 run_tapt_stats_probe.ps1이 쓴다.)
# 프레임은 6·12층을 40ms(20ms x2)로 저장한다: 떨림(3~12Hz) 대역을 남기려면 Nyquist가 12.5Hz 이상이어야 한다. 6층은 음향·운율 정보가 더 많은 하위 층이다. 분리 프로세스로 실행. UTF-8 BOM. 출력은 C: 공간 부족으로 E:.
$root = "C:\Users\User\Desktop\wavvec\Mission4"; $py = "$root\.venv\Scripts\python.exe"; $q = "E:\Mission4_ckpt\queue.log"; $E = "E:\Mission4_ckpt"
Set-Location $root; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$keys = @(@("END e5_large_labelattn_ema_awp_pw_kd05 ", "cuda:0"), @("END deberta_base_labelattn_ema_awp_pw_kd05 ", "cuda:1"))
while ($true) {
    $hits = @($keys | ForEach-Object { $m = Select-String -Path $q -Pattern $_[0] -SimpleMatch | Select-Object -Last 1; if ($m) { @{ dev = $_[1]; line = $m.LineNumber } } })
    if ($hits.Count -eq 2) { break }
    Start-Sleep 60
}
$Device = ($hits | Sort-Object { $_.line } | Select-Object -Last 1).dev
Start-Sleep 30
function Run($name, $argList, $log) {
    "[$(Get-Date -Format s)] START $name : $Device" | Out-File -Append -Encoding utf8 $q
    $p = Start-Process -FilePath $py -NoNewWindow -Wait -PassThru -ArgumentList $argList -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log"
    "[$(Get-Date -Format s)] END $name exit=$($p.ExitCode)" | Out-File -Append -Encoding utf8 $q
    return $p.ExitCode
}
$m = "$E\hubert-large-korean-tapt2"
$rc = Run "tapt_hubert_cont" @("notebooks\tapt_hubert.py", "--init_from", "$root\ckpt\pretrained\hubert-large-korean-tapt", "--out_dir", $m,
    "--steps", "23000", "--seed", "1", "--device", $Device) "$E\tapt_hubert_cont"
if ($rc -ne 0) { exit 1 }
foreach ($s in @(@("validation", "Validation_prepro_16k"), @("train_full", "Training_prepro_16k"))) {
    $n = $s[0]; $w = $s[1]
    $rc = Run "hubert_tapt2_feats_$n" @("tools\extract_hubert_feats.py", "--split_jsonl", "prepared\text\$n.jsonl", "--wav_dir", "..\Model\$w",
        "--out_dir", "$E\audio_feats_hubert_tapt2", "--frame_dir", "$E\hubert_tapt2_frames", "--name", $n, "--model", $m, "--frame_layers", "6,12", "--frame_pool", "2", "--device", $Device) "$E\hubert_tapt2_feats_$n"
    if ($rc -ne 0) { exit 1 }
}
Run "audio_probe_hubert_tapt2_r2_ema" @("notebooks\train_audio_probe.py", "--feat_dir", "$E\audio_feats_hubert_tapt2", "--out_dir", "ckpt\audio_probe_hubert_tapt2_r2_ema",
    "--device", $Device, "--jaccard_weight", "1.0", "--atleast1", "1.0", "--pos_weight", "sqrt", "--ema", "0.999") "$root\ckpt\audio_probe_hubert_tapt2_r2_ema.stdout" | Out-NullRun "audio_probe_hubert_tapt2_attnconv40_r2_ema" @("notebooks\train_audio_probe.py", "--feat_dir", "$E\audio_feats_hubert_tapt2", "--frame_dir", "$E\hubert_tapt2_frames",
    "--frame_layers", "6,12", "--frame_conv", "3", "--frame_drop", "0.1", "--out_dir", "ckpt\audio_probe_hubert_tapt2_attnconv40_r2_ema",
    "--device", $Device, "--jaccard_weight", "1.0", "--atleast1", "1.0", "--pos_weight", "sqrt", "--ema", "0.999") "$root\ckpt\audio_probe_hubert_tapt2_attnconv40_r2_ema.stdout" | Out-Nullwhile (-not (Select-String -Path $q -Pattern "END mel_validation exit=0" -SimpleMatch -Quiet)) { Start-Sleep 60 }
Run "audio_probe_hubert_tapt2_attnconv40_mel_r2_ema" @("notebooks\train_audio_probe.py", "--feat_dir", "$E\audio_feats_hubert_tapt2", "--frame_dir", "$E\hubert_tapt2_frames",
    "--frame_layers", "6,12", "--frame_conv", "3", "--frame_drop", "0.1", "--frame2_dir", "$E\logmel_frames", "--out_dir", "ckpt\audio_probe_hubert_tapt2_attnconv40_mel_r2_ema",
    "--device", $Device, "--jaccard_weight", "1.0", "--atleast1", "1.0", "--pos_weight", "sqrt", "--ema", "0.999") "$root\ckpt\audio_probe_hubert_tapt2_attnconv40_mel_r2_ema.stdout" | Out-Null