@echo off
setlocal

set ROOT=C:\workspace\clip
set "PY=python"
set LOG=%ROOT%\runs\logs\nuscenes_2ddet_iou80_clip_windows_cmd.log

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set TRANSFORMERS_VERBOSITY=error
set TRANSFORMERS_NO_ADVISORY_WARNINGS=1

cd /d "%ROOT%"

echo [env] started_at=%DATE% %TIME% >> "%LOG%"
echo [env] cwd=%CD% >> "%LOG%"
echo [env] python=%PY% >> "%LOG%"
echo [stage] train CLIP occlusion model from KITTI checkpoint >> "%LOG%"

"%PY%" "%ROOT%\scripts\train_clip_multilabel.py" ^
  --labels-jsonl "%ROOT%\outputs\nuscenes_2ddet_iou80_kitti_template_labels.jsonl" ^
  --prompt-file "%ROOT%\scripts\clip_occlusion_prompts_13.txt" ^
  --model-name-or-path openai/clip-vit-base-patch32 ^
  --train-mode vision_only ^
  --epochs 80 ^
  --batch-size 64 ^
  --num-workers 4 ^
  --lr-model 5e-6 ^
  --lr-head 2.5e-4 ^
  --weight-decay 1e-4 ^
  --resume-checkpoint "%ROOT%\runs\checkpoints\best.pt" ^
  --checkpoint-path "%ROOT%\runs\checkpoints\multilabel_clip_nuscenes_2ddet_iou80_kitti_template.pt" ^
  --save-every-epoch-dir "%ROOT%\runs\checkpoints\multilabel_clip_nuscenes_2ddet_iou80_kitti_template_epochs" ^
  --metrics-json "%ROOT%\outputs\metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.json" ^
  --metrics-md "%ROOT%\outputs\metrics_train_clip_multilabel_nuscenes_2ddet_iou80_kitti_template.md" ^
  --no-occlusion-policy exclusive ^
  --early-stopping-patience 10 ^
  --early-stopping-min-delta 1e-4 ^
  --log-every 200 >> "%LOG%" 2>&1

echo [done] finished_at=%DATE% %TIME% >> "%LOG%"
echo [done] exit_code=%ERRORLEVEL% >> "%LOG%"
endlocal
