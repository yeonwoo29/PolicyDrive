# Crop Vehicle Keypoint Handoff

This repository is the cleaned handoff package for a crop-based vehicle keypoint pipeline.

- Input: cropped vehicle images
- Output: 12 vehicle keypoints per crop
- Task core: 2ddet `multi_pose`

## Repository Layout

```text
.
|-- annotations/
|   |-- carfusion_crop_hp_train.json
|   `-- carfusion_crop_hp_val.json
|-- weights/
|   |-- model_best.pth
|   `-- model_last.pth
|-- train.py
|-- evaluate.py
|-- infer_crops.py
|-- visualize.py
|-- handoff_common.py
|-- requirements.txt
`-- 2ddet/
```

## Environment Setup

Install PyTorch first for your runtime, then install the Python dependencies in this repo.

CUDA 11.8 example:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

CPU-only example:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Data Assumptions

- `train.py` and `evaluate.py` use the bundled COCO-format crop annotations in [`annotations/`](./annotations).
- For train/eval, `--image-root` must point to the crop image directory whose file names match those annotations.
- `infer_crops.py` works on any folder of vehicle crop images and does not require annotations.

## Train

Fine-tune from the shipped checkpoint:

```bash
python train.py --image-root D:\path\to\carfusion\cropped_dataset\images --ann-dir .\annotations --load-model .\weights\model_best.pth --save-dir .\outputs\train_run --num-epochs 4 --batch-size 4
```

Train from scratch by omitting `--load-model`.

## Evaluate

```bash
python evaluate.py --image-root D:\path\to\carfusion\cropped_dataset\images --ann-dir .\annotations --checkpoint .\weights\model_best.pth --save-dir .\outputs\eval
```

This writes `results.json` under the save directory and prints COCO keypoint / bbox metrics.

## Crop Inference

```bash
python infer_crops.py --image-root D:\path\to\nuscenes_vehicle_crops --checkpoint .\weights\model_best.pth --output-dir .\outputs\infer_nuscenes --save-viz
```

Outputs:

- `outputs/infer_nuscenes/predictions.jsonl`
- `outputs/infer_nuscenes/summary.json`
- `outputs/infer_nuscenes/visualizations/` when `--save-viz` is set

## Visualize Saved Predictions

```bash
python visualize.py --image-root D:\path\to\nuscenes_vehicle_crops --predictions .\outputs\infer_nuscenes\predictions.jsonl --output-dir .\outputs\infer_nuscenes\rendered
```

## Notes

- The standard workflow is crop-only. Full-frame CarFusion and nuScenes domain-adaptation branches were intentionally removed from the handoff.
- The shipped checkpoints are under [`weights/`](./weights). See [`HANDOFF_SUMMARY.md`](./HANDOFF_SUMMARY.md) for provenance and cleanup details.
