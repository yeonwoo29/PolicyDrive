# nuScenes Occlusion CLIP

이 프로젝트는 OpenAI CLIP repo를 통째로 바꾸지 않고 `projects/nusc_occlusion_clip/` 아래에 추가한 nuScenes 차량 crop 기반 multi-label occlusion CLIP 파이프라인이다.

## Path Setup

WSL/Linux 경로만 지원한다. 수정 포인트는 [`runtime_paths.py`](/workspace/multiview/CLIP/projects/nusc_occlusion_clip/configs/runtime_paths.py) 맨 위 4개 변수뿐이다.

## Detected Dataset Format

- crop root: `/data/nuscene/exports/vehicle_crops_trainval_6view`
- 구조: `CAM_<name>/<category>/<sample_data_token>__<sample_annotation_token>.jpg`
- export manifest: `/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.jsonl`
- export summary: `/data/nuscene/exports/vehicle_crops_trainval_6view_manifest.summary.json`
- crop ↔ nuScenes mapping: filename token 두 개 + existing manifest + crop export log로 신뢰 가능
- original full image, crop box, camera calibration, ego pose, annotation token 모두 raw nuScenes로 복원 가능
- explicit split 파일은 crop root에 없지만 nuScenes official scene split을 그대로 사용할 수 있다

## 13-Label Ontology

- part labels 12개:
  `roof_front_left_occluded`, `roof_front_right_occluded`, `roof_rear_left_occluded`, `roof_rear_right_occluded`,
  `light_front_left_occluded`, `light_front_right_occluded`, `light_rear_left_occluded`, `light_rear_right_occluded`,
  `wheel_front_left_occluded`, `wheel_front_right_occluded`, `wheel_rear_left_occluded`, `wheel_rear_right_occluded`
- neutral 1개:
  `no_occlusion`
- `no_occlusion` 은 12개 part 중 positive 가 하나도 없고 ignore 도 없을 때만 positive 다.

## Orientation and Semantic Parts

- `front / rear / left / right` 는 이미지 좌표계가 아니라 nuScenes 3D box local frame 기준이다.
- annotation quaternion 을 회전행렬로 복원하고 local `+x = front`, `+y = left`, `+z = up` 으로 쓴다.
- roof proxy 는 top corner 4개, light proxy 는 lower front/rear face 부근 4개, wheel proxy 는 lower corner 부근 4개로 정의한다.
- proxy 위치는 [`occlusion_clip.yaml`](/workspace/multiview/CLIP/projects/nusc_occlusion_clip/configs/occlusion_clip.yaml) 에서 조절 가능하다.

## Unified Occlusion Rule

각 part proxy 는 아래 규칙으로 판정한다.

1. proxy projection 이 image margin 바깥으로 크게 벗어나면 ignore
2. proxy 가 crop/image boundary 밖에 있거나 너무 가까우면 occluded positive
3. target bbox 와 겹치고 더 가까운 depth 를 가진 candidate occluder 를 찾는다
4. candidate polygon/bbox 가 proxy disk patch 를 충분히 덮으면 occluded positive
5. depth tie 또는 불안정 projection 은 hard negative 대신 ignore

즉 다른 객체 가림과 crop/image truncation 을 같은 `occluded` 로 통합한다.

## Training Objective

- image encoder: CLIP image encoder
- text encoder: 13개 label prompt ensemble
- logit: normalized cosine similarity × CLIP logit scale
- loss: sigmoid + masked BCEWithLogitsLoss
- ignore label: mask 로 loss 에서 제외
- imbalance 대응: `pos_weight` 기본, asymmetric BCE 옵션 지원

## Augmentations

- 금지: random crop, random resized crop, horizontal flip
- 기본 허용: aspect-ratio preserving resize, padding, mild color jitter, mild blur, mild gaussian noise

## Main Commands

repo root 에서 실행:

```bash
python -m projects.nusc_occlusion_clip.data.inspect_dataset
python -m projects.nusc_occlusion_clip.data.build_or_recover_manifest
python -m projects.nusc_occlusion_clip.data.generate_multilabels --max-samples 160 --save-visualizations 8
python -m projects.nusc_occlusion_clip.data.split_dataset
pytest -q projects/nusc_occlusion_clip/tests
python -m projects.nusc_occlusion_clip.training.train_multilabel_clip --epochs 1 --train-limit 96 --val-limit 32
python -m projects.nusc_occlusion_clip.training.eval_multilabel_clip --val-limit 32
python -m projects.nusc_occlusion_clip.training.inference
```

한 번에 smoke run:

```bash
bash projects/nusc_occlusion_clip/run_smoke_wsl.sh
```

## Expected Outputs

- inspection:
  `OUTPUT_ROOT/outputs/dataset_inspection_report.json`
  `OUTPUT_ROOT/outputs/dataset_inspection_report.md`
- manifest:
  `OUTPUT_ROOT/outputs/manifest.csv`
  `OUTPUT_ROOT/outputs/manifest_car.jsonl`
- labels:
  `OUTPUT_ROOT/outputs/labels_multilabel.csv`
  `OUTPUT_ROOT/outputs/labels_multilabel.jsonl`
  `OUTPUT_ROOT/outputs/label_stats.json`
- visualization:
  `OUTPUT_ROOT/visualizations/*.jpg`
- evaluation:
  `OUTPUT_ROOT/outputs/metrics.json`
  `OUTPUT_ROOT/outputs/metrics.md`
  `OUTPUT_ROOT/outputs/plots/**/*`
- checkpoint:
  `OUTPUT_ROOT/runs/checkpoints/multilabel_clip_smoke.pt`
- inference:
  `OUTPUT_ROOT/outputs/inference_example.json`

## Common Failure Cases

- manifest 없음:
  `build_or_recover_manifest.py --rebuild-if-missing` 로 raw nuScenes에서 복원
- WSL env package 부족:
  `bash projects/nusc_occlusion_clip/run_smoke_wsl.sh`
- projection 실패:
  camera/image boundary 바깥 proxy 는 ignore 처리됨
- 라벨이 너무 sparse:
  `generate_multilabels.py --max-samples` 를 늘리고 visibility 낮은 샘플 우선 순서를 유지
- split leakage 우려:
  `split_dataset.py` 가 instance overlap 을 따로 리포트한다

