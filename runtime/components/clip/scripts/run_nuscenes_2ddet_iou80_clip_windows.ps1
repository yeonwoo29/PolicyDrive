$ErrorActionPreference = "Stop"

$Root = "C:\workspace\clip"
Set-Location $Root

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

Write-Host "[env] started_at=$((Get-Date).ToString('s'))"
Write-Host "[env] cwd=$(Get-Location)"
Write-Host "[env] HF_HUB_OFFLINE=$env:HF_HUB_OFFLINE"
Write-Host "[env] TRANSFORMERS_OFFLINE=$env:TRANSFORMERS_OFFLINE"
Write-Host "[env] python=$((Get-Command python).Source)"

@'
import os
import sys

print(f"[env] python_executable={sys.executable}")
print(f"[env] sys_prefix={sys.prefix}")
print(f"[env] virtual_env={os.environ.get('VIRTUAL_ENV')}")
try:
    import torch

    print(f"[env] torch={torch.__version__}")
    print(f"[env] cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[env] gpu={torch.cuda.get_device_name(0)}")
except Exception as exc:
    print(f"[env] torch_error={exc!r}")
'@ | python -

$LabelsJsonl = "$Root\outputs\nuscenes_2ddet_iou80_kitti_template_labels.jsonl"
$ResumeCkpt = "$Root\runs\checkpoints\best.pt"
$OutCkpt = "$Root\runs\checkpoints\multilabel_clip_nuscenes_2ddet_iou80_kitti_template.pt"
$EpochDir = "$Root\runs\checkpoints\multilabel_clip_nuscenes_2ddet_iou80_kitti_template_epochs"
$MetricsJson = "$Root\outputs\metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.json"
$MetricsMd = "$Root\outputs\metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.md"

Write-Host "[stage] train CLIP occlusion model from KITTI checkpoint"
python "$Root\scripts\train_clip_multilabel.py" `
  --labels-jsonl "$LabelsJsonl" `
  --prompt-file "$Root\scripts\clip_occlusion_prompts_13.txt" `
  --model-name-or-path openai/clip-vit-base-patch32 `
  --train-mode vision_only `
  --epochs 80 `
  --batch-size 64 `
  --num-workers 4 `
  --lr-model 5e-6 `
  --lr-head 2.5e-4 `
  --weight-decay 1e-4 `
  --resume-checkpoint "$ResumeCkpt" `
  --checkpoint-path "$OutCkpt" `
  --save-every-epoch-dir "$EpochDir" `
  --metrics-json "$MetricsJson" `
  --metrics-md "$MetricsMd" `
  --no-occlusion-policy exclusive `
  --early-stopping-patience 10 `
  --early-stopping-min-delta 1e-4 `
  --log-every 200

Write-Host "[done] finished_at=$((Get-Date).ToString('s'))"
Write-Host "[done] checkpoint=$OutCkpt"
Write-Host "[done] metrics_json=$MetricsJson"
Write-Host "[done] metrics_md=$MetricsMd"
