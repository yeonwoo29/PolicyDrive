$ErrorActionPreference = "Stop"

$Root = "C:\workspace\clip"
$OutputDir = Join-Path $Root "outputs\carfusion_detector_crop_occlusion_ae_labels"
$InputLabels = Join-Path $OutputDir "pairs_occlusion_labels.jsonl"
$PredictedPairs = Join-Path $OutputDir "pairs_with_keypoint_predictions.jsonl"
$PredictionLog = Join-Path $OutputDir "add_keypoint_predictions.log"
$TrainLog = Join-Path $OutputDir "train_occlusion_ae.log"
$Checkpoint = Join-Path $Root "runs\checkpoints\carfusion_detector_crop_occlusion_gated_autoencoder.pt"
$Metrics = Join-Path $OutputDir "carfusion_detector_crop_occlusion_gated_autoencoder_metrics.json"
$KeypointCheckpoint = "C:\workspace\keypoint\outputs\carfusion_nusc_bbox_to_kp_full_continue_20260509_multi_pose\model_best.pth"

Set-Location $Root
$env:PYTHONUNBUFFERED = "1"

Write-Host "== Step 1/2: add 2ddet keypoint predictions to AE labels =="
python .\scripts\add_carfusion_keypoint_predictions_to_ae_labels.py `
  --input-jsonl $InputLabels `
  --output-jsonl $PredictedPairs `
  --checkpoint $KeypointCheckpoint `
  --dataset carfusion_kpbox_crop_hp `
  --arch dla_34 `
  --gpus 0 `
  --topk 100 `
  --progress-every 250 `
  --resume 2>&1 | Tee-Object -FilePath $PredictionLog -Append

if ($LASTEXITCODE -ne 0) {
  throw "Keypoint prediction step failed with exit code $LASTEXITCODE"
}

Write-Host "== Step 2/2: train occlusion-cue gated autoencoder with early stopping =="
python .\scripts\clip_gated_autoencoder\train_clip_gated_vehicle_keypoint_autoencoder.py train `
  --jsonl $PredictedPairs `
  --pred-field pred_keypoints `
  --gt-field gt_keypoints `
  --clip-field occlusion_cue `
  --occlusion-target-field occlusion_target `
  --split-field split `
  --epochs 200 `
  --batch-size 256 `
  --lr 0.001 `
  --weight-decay 0.0001 `
  --num-workers 0 `
  --device cuda `
  --checkpoint $Checkpoint `
  --metrics-json $Metrics `
  --early-stopping-patience 12 `
  --early-stopping-min-delta 0.0005 2>&1 | Tee-Object -FilePath $TrainLog -Append

if ($LASTEXITCODE -ne 0) {
  throw "Autoencoder training failed with exit code $LASTEXITCODE"
}

Write-Host "Pipeline complete."
Write-Host "Predicted pairs: $PredictedPairs"
Write-Host "Checkpoint: $Checkpoint"
Write-Host "Metrics: $Metrics"

