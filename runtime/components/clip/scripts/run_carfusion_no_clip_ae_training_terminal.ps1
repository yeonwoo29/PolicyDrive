$ErrorActionPreference = "Stop"

$RepoRoot = "C:\workspace\clip"
$Python = "python"
$DataJsonl = "C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels\pairs_with_keypoint_predictions.jsonl"
$OutputDir = "C:\workspace\clip\outputs\carfusion_detector_crop_occlusion_ae_labels"
$Checkpoint = "C:\workspace\clip\runs\checkpoints\carfusion_detector_crop_no_clip_autoencoder.pt"
$MetricsJson = Join-Path $OutputDir "carfusion_detector_crop_no_clip_autoencoder_metrics.json"
$LogPath = Join-Path $OutputDir "train_no_clip_ae.log"

Set-Location $RepoRoot
New-Item -ItemType Directory -Force -Path (Split-Path $Checkpoint) | Out-Null
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

Write-Host "No-CLIP vehicle keypoint autoencoder training"
Write-Host "Python: $Python"
Write-Host "Dataset: $DataJsonl"
Write-Host "Checkpoint: $Checkpoint"
Write-Host "Metrics: $MetricsJson"
Write-Host "Log: $LogPath"

& $Python .\scripts\train_vehicle_keypoint_autoencoder.py train `
  --jsonl $DataJsonl `
  --pred-field pred_keypoints `
  --gt-field gt_keypoints `
  --split-field split `
  --epochs 200 `
  --batch-size 256 `
  --lr 0.001 `
  --weight-decay 0.0001 `
  --latent-dim 16 `
  --hidden-dims 128 64 `
  --dropout 0.1 `
  --num-workers 0 `
  --device cuda `
  --checkpoint $Checkpoint `
  --metrics-json $MetricsJson `
  --pairwise-loss-weight 0.15 `
  --early-stopping-patience 12 `
  --early-stopping-min-delta 0.0005 2>&1 | Tee-Object -FilePath $LogPath

Write-Host "Training command finished with exit code $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
