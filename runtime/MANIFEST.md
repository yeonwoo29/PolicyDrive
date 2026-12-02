# Runtime source manifest

## components/keypoint

- 2ddet detector implementation
- `two_stage_keypoint.py`
- `handoff_common.py`
- detector configs and execution utilities

## components/clip

- OpenAI CLIP Python package
- 13-prompt occlusion cue training/inference scripts
- shared CLIP cosine-similarity core (`pipeline_core.py`)
- CLIP-gated residual vehicle keypoint reconstructor
- keypoint reconstruction train/restore implementations

## components/Perception

- Perception/mmdet3d framework source
- `build_2ddet_clip_kp_aux_cache.py`
- JSONL/tracking-memory aux cache builders
- `aux_loading.py`
- `perception_kp_aux.py`
- explicit `keypoint_cross_attention.py`
- `rcsample_kp_aux.py`
- train/test entry points and kpaux configs

## components/Planning

- Planning framework source
- `external_det_adapter.py`
- Perception adapter configs
- portable environment-variable-based adapter config
- train/test entry points and custom CUDA op source

## run

- `00_check_bundle.sh`: source/environment check
- `01_train_keypoint_reconstruction.sh`: reconstruction model training
- `02_restore_keypoints_json.sh`: reconstruction inference
- `03_build_occlusion_aux_cache.sh`: detector + CLIP cue + reconstruction
- `04_run_perception.sh`: perception stage
- `05_run_planning_adapter.sh`: Planning perception replacement
- `run_full_pipeline.sh`: train/val full orchestration
