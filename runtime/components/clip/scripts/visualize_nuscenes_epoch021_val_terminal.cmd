@echo off
setlocal

set ROOT=C:\workspace\clip
set "PY=python"

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set TRANSFORMERS_VERBOSITY=error
set TRANSFORMERS_NO_ADVISORY_WARNINGS=1

cd /d "%ROOT%"

echo [env] started_at=%DATE% %TIME%
echo [env] cwd=%CD%
echo [env] python=%PY%
echo [stage] visualize epoch 21 val inference
echo [note] Progress appears as: [infer] processed N/17481

"%PY%" "%ROOT%\scripts\visualize_clip_occlusion_predictions.py" ^
  --checkpoint "%ROOT%\runs\checkpoints\multilabel_clip_nuscenes_iou80_relocated_crops_epochs\epoch_021.pt" ^
  --labels-jsonl "%ROOT%\outputs\nuscenes_2ddet_iou80_kitti_template_labels_relocated_crops.jsonl" ^
  --prompt-file "%ROOT%\scripts\clip_occlusion_prompts_13.txt" ^
  --output-dir "%ROOT%\outputs\nuscenes_epoch021_val_inference_visualizations_100_terminal" ^
  --split val ^
  --threshold 0.65 ^
  --num-images 100 ^
  --batch-size 64 ^
  --device cuda

echo [done] finished_at=%DATE% %TIME%
echo [done] output_dir=%ROOT%\outputs\nuscenes_epoch021_val_inference_visualizations_100_terminal
echo [done] images=%ROOT%\outputs\nuscenes_epoch021_val_inference_visualizations_100_terminal\images
echo [done] summary=%ROOT%\outputs\nuscenes_epoch021_val_inference_visualizations_100_terminal\summary.json
pause
endlocal
