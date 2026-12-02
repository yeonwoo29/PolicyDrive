# Perception Keypoint-Aux Server Run Notes

This note lists the files and steps needed to reproduce the keypoint temporal-aux Perception run on a server.
Do not upload nuScenes data, generated caches, logs, or checkpoints to GitHub.

## What is included in this code change

Core model and pipeline files:

- `mmdet3d/models/detectors/perception_kp_aux.py`
- `mmdet3d/models/necks/rcsample_kp_aux.py`
- `mmdet3d/datasets/pipelines/aux_loading.py`
- `mmdet3d/models/detectors/__init__.py`
- `mmdet3d/models/necks/__init__.py`
- `mmdet3d/datasets/pipelines/__init__.py`

Configs:

- `configs/perception/perception-r50-nuimage-cbgs-kpaux.py`
- `configs/perception/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100.py`

Utility scripts:

- `tools/build_kp_aux_cache_from_bbox_keypoint_jsonl.py`
- `tools/make_nuscenes_fast100_shards.py`
- `tools/run_kpaux_jsonl_fast100.py`
- `tools/eval_nuscenes_subset.py`
- `tools/test.py`
- `mmdet3d/apis/test.py`
- `scripts/run_perception_kpaux_jsonl_fast100_wsl.sh`
- `scripts/run_perception_kpaux_jsonl_fast100_wsl.ps1`

## Files required on the server but not committed

The following files are required to run training or inference, but should be copied to the server separately.

1. nuScenes / Perception data tree

   Expected default path in the original config:

   ```text
   data/nuscenes/
   ```

   Required contents:

   ```text
   data/nuscenes/samples/
   data/nuscenes/sweeps/
   data/nuscenes/maps/
   data/nuscenes/lidarseg/
   data/nuscenes/v1.0-trainval/
   data/nuscenes/samples_instance_mask/
   data/nuscenes/samples_point_label/
   data/nuscenes/perception-nuscenes_infos_train.pkl
   data/nuscenes/perception-nuscenes_infos_val.pkl
   ```

   The user requested that nuScenes data should not be uploaded to GitHub.

2. Baseline Perception checkpoint

   Default path used by the kpaux configs:

   ```text
   work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth
   ```

   If the checkpoint is stored elsewhere, override `load_from` or pass `--initial-checkpoint`.

3. Keypoint prediction JSONL

   This is the bbox + vehicle keypoint prediction file used to build the aux cache.
   Local path used during development:

   ```text
   /workspace/keypoint/outputs/nuscenes_bbox_keypoint_inference_full_20260511/nuscenes_bbox_keypoint_predictions.jsonl
   ```

   Each row should identify the source camera image and contain detection entries with:

   - bbox coordinates: `bbox_xyxy` or `stage2_bbox_xyxy`
   - keypoints: `keypoints_xy` or `keypoints`
   - bbox score: `bbox_score` or `score`
   - optional keypoint score: `keypoint_score`
   - optional CLIP vector: `clip_raw`, `clip_cosine_similarity`, or `cosine_similarity`

4. Optional trained keypoint-aux checkpoint

   For inference with the fine-tuned aux module, use the checkpoint produced by the run, for example:

   ```text
   work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-temporal-velguard/shard_099/epoch_1_ema.pth
   ```

## Environment

The original Perception setup is used.

```bash
conda create -n perception python=3.8 -y
conda activate perception

pip install torch==1.10.0+cu111 torchvision==0.11.0+cu111 torchaudio==0.10.0 \
  -f https://download.pytorch.org/whl/torch_stable.html

pip install mmcv-full==1.5.3
pip install mmdet==2.27.0
pip install mmsegmentation==0.25.0
pip install -r requirements/runtime.txt
pip install -e .
```

If the server CUDA version is different, install the matching PyTorch and `mmcv-full` wheels for that CUDA version.

## Build the temporal keypoint aux cache

Set paths for the server:

```bash
export PERCEPTION_ROOT=/path/to/Perception
export NUSC_ROOT=$PERCEPTION_ROOT/data/nuscenes
export JSONL=/path/to/nuscenes_bbox_keypoint_predictions.jsonl
export AUX_ROOT=$PERCEPTION_ROOT/work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-temporal-velguard/aux_cache

cd $PERCEPTION_ROOT
```

Build cache for normal train/val:

```bash
python tools/build_kp_aux_cache_from_bbox_keypoint_jsonl.py \
  --jsonl "$JSONL" \
  --output-root "$AUX_ROOT" \
  --infos-pkl \
    "$NUSC_ROOT/perception-nuscenes_infos_train.pkl" \
    "$NUSC_ROOT/perception-nuscenes_infos_val.pkl" \
  --min-bbox-score 0.05 \
  --min-keypoint-score 0.0 \
  --topk 20 \
  --score-mode bbox \
  --add-prev-frame-features \
  --prev-match-iou 0.10 \
  --prev-match-center-ratio 0.35 \
  --prev-max-time-gap-sec 1.5 \
  --empty-for-missing
```

The cache is saved as NPZ files under:

```text
$AUX_ROOT/samples/<camera>/<image>.npz
```

## Fast 100-shard training run

This is the debug run that splits one small epoch into 100 shards and evaluates after every shard.

Edit paths in:

```text
scripts/run_perception_kpaux_jsonl_fast100_wsl.sh
```

Then run:

```bash
bash scripts/run_perception_kpaux_jsonl_fast100_wsl.sh
```

The script performs:

1. Create 100 train shards and a small validation subset.
2. Build the temporal keypoint aux cache with `--add-prev-frame-features`.
3. Train each shard from the previous checkpoint.
4. Evaluate after each shard.
5. Write shard metrics to `shard_metrics_summary.json`.

Default output directory:

```text
work_dirs/perception-r50-nuimage-cbgs-kpaux-jsonl-fast100-temporal-velguard/
```

Important logs:

```text
shard_000/train.log
shard_000/eval/test_format.log
shard_000/eval/subset_eval.log
shard_metrics_summary.json
```

## Full fine-tuning

After the cache is built, train the keypoint-aux model from the baseline Perception best checkpoint:

```bash
python tools/train.py configs/perception/perception-r50-nuimage-cbgs-kpaux.py \
  --work-dir work_dirs/perception-r50-nuimage-cbgs-kpaux-temporal-velguard \
  --cfg-options \
    aux_cache_root="$AUX_ROOT" \
    data.train.dataset.pipeline.0.aux_cache_root="$AUX_ROOT" \
    data.val.pipeline.0.aux_cache_root="$AUX_ROOT" \
    data.test.pipeline.0.aux_cache_root="$AUX_ROOT" \
    load_from=work_dirs/perception-r50-nuimage-cbgs/epoch_20_ema.pth
```

The config freezes the original Perception weights in the fast100 config and trains the aux branch:

```python
model = dict(
    freeze_non_aux=True,
    trainable_prefixes=('img_view_transformer.aux_',),
)
```

For full fine-tuning of all weights, remove `freeze_non_aux=True`.

## Inference and evaluation

Build the aux cache for the validation or test PKL first. Then run:

```bash
python tools/test.py configs/perception/perception-r50-nuimage-cbgs-kpaux.py \
  /path/to/kpaux_checkpoint.pth \
  --eval bbox \
  --cfg-options \
    aux_cache_root="$AUX_ROOT" \
    data.test.pipeline.0.aux_cache_root="$AUX_ROOT"
```

To only export nuScenes JSON:

```bash
python tools/test.py configs/perception/perception-r50-nuimage-cbgs-kpaux.py \
  /path/to/kpaux_checkpoint.pth \
  --format-only \
  --eval-options jsonfile_prefix=work_dirs/kpaux_infer/results \
  --cfg-options \
    aux_cache_root="$AUX_ROOT" \
    data.test.pipeline.0.aux_cache_root="$AUX_ROOT"
```

For the fast subset evaluator:

```bash
python tools/eval_nuscenes_subset.py \
  --result-path work_dirs/kpaux_infer/results/pts_bbox/results_nusc.json \
  --output-dir work_dirs/kpaux_infer/subset_eval \
  --data-root "$NUSC_ROOT"
```

## What the temporal velocity guard does

The aux token has a base 54-dimensional keypoint token plus 73 temporal dimensions.
The temporal part includes:

- whether a previous-frame match exists
- temporal match quality
- previous detection score
- bbox IoU and center-distance match ratio
- time delta
- image-plane center velocity
- bbox size velocity
- previous bbox
- bbox delta
- previous keypoints
- keypoint delta
- mean and max keypoint motion

`RCSampleKeypointAux` computes `velocity_guard` from those values before keypoint cross-attention residuals are applied.
When previous-frame keypoint motion is unstable, the guard reduces the keypoint residual.
The context residual is gated more strongly because it affects BEV features and velocity prediction.
Depth and foreground residuals are only softly gated to avoid losing the AP gain from keypoints.

## GitHub policy for this branch

Commit code, configs, scripts, and docs only.
Do not commit:

- `data/`
- `work_dirs/`
- `ckpts/`
- `*.pth`
- generated `*.pkl`
- generated aux `*.npz`
- generated nuScenes JSON results
- local keypoint prediction JSONL if it is large or contains dataset-derived outputs
