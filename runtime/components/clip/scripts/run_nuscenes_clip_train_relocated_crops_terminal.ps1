$ErrorActionPreference = "Continue"

$Root = "C:\workspace\clip"
$Python = "python"
$LogDir = Join-Path $Root "runs\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir ("nuscenes_clip_relocated_crops_train_{0}.log" -f (Get-Date -Format "yyyyMMdd_HHmmss"))

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TRANSFORMERS_VERBOSITY = "error"
$env:TRANSFORMERS_NO_ADVISORY_WARNINGS = "1"

Set-Location $Root

Write-Host "[env] started_at=$((Get-Date).ToString('s'))"
Write-Host "[env] cwd=$(Get-Location)"
Write-Host "[env] python=$Python"
Write-Host "[env] log=$Log"
Write-Host "[stage] train CLIP on relocated nuScenes crops"

& $Python "$Root\scripts\train_clip_multilabel.py" `
  --labels-jsonl "$Root\outputs\nuscenes_2ddet_iou80_kitti_template_labels_relocated_crops.jsonl" `
  --prompt-file "$Root\scripts\clip_occlusion_prompts_13.txt" `
  --model-name-or-path openai/clip-vit-base-patch32 `
  --train-mode vision_only `
  --epochs 80 `
  --batch-size 64 `
  --num-workers 4 `
  --lr-model 5e-6 `
  --lr-head 2.5e-4 `
  --weight-decay 1e-4 `
  --resume-checkpoint "$Root\runs\checkpoints\best.pt" `
  --checkpoint-path "$Root\runs\checkpoints\multilabel_clip_nuscenes_iou80_relocated_crops.pt" `
  --save-every-epoch-dir "$Root\runs\checkpoints\multilabel_clip_nuscenes_iou80_relocated_crops_epochs" `
  --metrics-json "$Root\outputs\metrics_train_clip_multilabel_nuscenes_iou80_relocated_crops.json" `
  --metrics-md "$Root\outputs\metrics_train_clip_multilabel_nuscenes_iou80_relocated_crops.md" `
  --no-occlusion-policy exclusive `
  --early-stopping-patience 10 `
  --early-stopping-min-delta 1e-4 `
  --log-every 200 2>&1 | Tee-Object -FilePath $Log

Write-Host "[done] finished_at=$((Get-Date).ToString('s'))"
Write-Host "[done] checkpoint=$Root\runs\checkpoints\multilabel_clip_nuscenes_iou80_relocated_crops.pt"
Write-Host "[done] metrics_json=$Root\outputs\metrics_train_clip_multilabel_nuscenes_iou80_relocated_crops.json"
Write-Host "[done] log=$Log"
