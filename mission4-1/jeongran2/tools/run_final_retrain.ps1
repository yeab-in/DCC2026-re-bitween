# 최종 재학습 (train+dev, dev 평가 없음): 채택 앙상블의 텍스트 4개 모델 (앙상블 dev 0.5458 / test 0.5372, 확률 평균, 가중치 qwen25 2/6, 나머지 1/6).
# 2026-11-15 사용자 결정: Qwen 두 모델은 KD 없는 설정, KLUE·KcELECTRA는 KD 설정. HuBERT 음성 probe는 재학습하지 않는다(train 학습 가중치 유지).
# GPU 1 하나로 순차 실행. GPU 1의 KcELECTRA 업샘플링 실험(kcelectra_labelattn_ema_awp_pw_kd05_os2)이 끝나면 시작한다. 저장은 D:.
# 설정은 원래 실행과 같고, --train train_full + --final_epoch(원래 dev best 지점)만 다르다. --epochs·--evals_per_epoch를 같게 둬 학습률 일정을 유지한다.
# KD 교사: D:\Mission4_ckpt\kd_teacher_klue_full (train=2-fold OOF, dev=두 fold 교사 dev 예측 평균; tools/build_kd_teacher_full.py).
# Validation은 학습 후 한 번 평가해 보고만 한다. E: 읽기: Qwen 시작할 때 사전학습 가중치 한 번.
$root = "C:\Users\User\Desktop\wavvec\Mission4"; $py = "$root\.venv\Scripts\python.exe"; $q = "E:\Mission4_ckpt\queue.log"
Set-Location $root; $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUNBUFFERED = "1"
$full = "$root\prepared\text\train_full.jsonl"; $test = "$root\prepared\text\validation.jsonl"; $kd = "D:\Mission4_ckpt\kd_teacher_klue_full\spec.json"
$enc = @("notebooks\train_text.py", "--train", $full, "--test", $test, "--epochs", "30", "--batch_size", "8", "--grad_accum", "4", "--prefixes_per_call", "4",
  "--loss", "bce_jaccard", "--jaccard_weight", "1.0", "--weight_decay", "0.01", "--warmup_ratio", "0.06", "--dropout", "0.1", "--head", "label_attn",
  "--head_lr", "0.0001", "--max_len", "512", "--val_max_tokens", "32768", "--num_workers", "4", "--seed", "42", "--device", "cuda:1", "--atleast1", "1.0",
  "--evals_per_epoch", "4", "--ema", "0.999", "--awp_lr", "1.0", "--awp_eps", "0.001", "--soft_targets", $kd, "--soft_alpha", "0.5")
$llm = @("notebooks\train_causal.py", "--train", $full, "--test", $test, "--load_4bit", "1", "--loss", "bce_jaccard", "--jaccard_weight", "1.0", "--atleast1", "1.0",
  "--epochs", "5", "--max_calls", "8", "--max_tokens", "4096", "--val_max_tokens", "32768", "--grad_accum", "4", "--lr", "0.0001", "--weight_decay", "0.01",
  "--warmup_ratio", "0.06", "--lora_r", "16", "--lora_alpha", "32", "--lora_dropout", "0.05", "--head_dropout", "0.1", "--grad_ckpt", "1", "--ema", "0.999",
  "--num_workers", "2", "--seed", "42", "--device", "cuda:1", "--evals_per_epoch", "4")
# (실행 이름, 인자). final_epoch = 원래 실행(train 학습, dev 선택)의 best 지점.
# 순서 (2026-11-15 사용자 지시): Qwen 먼저. KLUE·KcELECTRA는 업샘플링 실험 결과에 따라 설정이 바뀔 수 있어 뒤에 둔다.
$jobs = @(
  @("final_qwen25_14b_a1_ema_ev4", ($llm + @("--pretrained", "E:/Mission4_pretrained/Qwen2.5-14B", "--final_epoch", "1.75"))),
  @("final_qwen3_14b_a1_ema_ev4", ($llm + @("--pretrained", "E:/Mission4_pretrained/Qwen3-14B-Base", "--final_epoch", "2.25"))),
  @("final_klue_tapt_labelattn_ema_awp_kd05_rdrop1", ($enc + @("--pretrained", "ckpt/pretrained/klue-roberta-large-tapt", "--lr", "1e-05", "--pos_weight", "none", "--rdrop", "1.0", "--final_epoch", "2.75"))),
  @("final_kcelectra_labelattn_ema_awp_pw_kd05", ($enc + @("--pretrained", "ckpt/pretrained/KcELECTRA-base-v2022", "--lr", "5e-05", "--pos_weight", "sqrt", "--final_epoch", "1.5")))
)
while (-not (Select-String -Path $q -Pattern "END kcelectra_labelattn_ema_awp_pw_kd05_os2 " -SimpleMatch -Quiet)) { Start-Sleep 60 }
Start-Sleep 30
foreach ($j in $jobs) {
  $n = $j[0]; $a = $j[1] + @("--out_dir", "D:\Mission4_ckpt\$n")
  "[$(Get-Date -Format s)] START $n : cuda:1" | Out-File -Append -Encoding utf8 $q
  $p = Start-Process -FilePath $py -NoNewWindow -Wait -PassThru -ArgumentList $a -RedirectStandardOutput "D:\Mission4_ckpt\$n.stdout.log" -RedirectStandardError "D:\Mission4_ckpt\$n.stdout.err.log"
  "[$(Get-Date -Format s)] END $n exit=$($p.ExitCode)" | Out-File -Append -Encoding utf8 $q
}
