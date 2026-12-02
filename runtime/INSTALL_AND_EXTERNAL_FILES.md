# 전달받은 환경에서 준비할 항목

## 1. 실행 환경

원본 파이프라인은 WSL/Linux + NVIDIA CUDA를 기준으로 합니다. Perception 계열과
Planning 계열의 의존성 버전이 다르므로 conda 환경을 분리합니다.

### Occlusion cue / keypoint reconstruction / Perception 환경

```bash
conda activate perception
pip install -r runtime/components/keypoint/requirements.txt
pip install -e runtime/components/clip
cd runtime/components/Perception
pip install -v -e .
```

Perception의 정확한 CUDA, PyTorch, MMCV, MMDetection 버전은
`runtime/components/Perception/docs/install.md` 또는 저장소 README를 우선합니다.

### Planning 환경

```bash
conda activate dd_mamba
cd runtime/components/Planning
pip install -r requirement.txt
pip install -v -e .
cd projects/mmdet3d_plugin/ops
python setup.py develop
```

Planning의 정확한 환경 순서는
`runtime/components/Planning/README.md`를 우선합니다.

이 번들에서는 빌드 머신 경로가 포함될 수 있는 사전 컴파일 `.so` 파일을 제거했습니다.
2ddet NMS 및 Planning custom CUDA op는 전달받은 환경에서 소스로 다시 빌드해야
합니다. 2ddet NMS는 아래 명령으로 생성하고, Planning op는 위
`python setup.py develop` 단계에서 생성합니다.

```bash
cd runtime/components/keypoint/2ddet/src/lib/external
python setup.py build_ext --inplace
```

## 2. 번들에 포함하지 않은 외부 파일

아래 파일은 데이터/학습 산출물이라 코드 번들에 포함하지 않았습니다.
`runtime/bundle_config.env`에서 실제 위치를 지정합니다.

| 환경변수 | 내용 |
|---|---|
| `DATA_ROOT` | nuScenes 데이터 루트 |
| `TRAIN_ANN_PKL` | Perception용 nuScenes train info PKL |
| `VAL_ANN_PKL` | Perception용 nuScenes val info PKL |
| `BBOX_CKPT` | 2ddet vehicle bbox checkpoint |
| `KEYPOINT_CKPT` | 2ddet vehicle keypoint checkpoint |
| `AE_CKPT` | CLIP-gated keypoint reconstruction checkpoint |
| `PERCEPTION_CKPT` | Perception keypoint-aux checkpoint |
| `PLANNING_CKPT` | 선택적 Planning 초기 checkpoint |

OpenAI CLIP `ViT-B/32` weight는 최초 실행 시 CLIP 라이브러리가 다운로드할 수
있으므로 인터넷이 없는 서버에서는 CLIP 모델 캐시도 별도로 전달해야 합니다.

## 3. 실행

```bash
cd "/path/to/policydrive code"
cp runtime/bundle_config.env.example runtime/bundle_config.env
# bundle_config.env 수정

bash runtime/run/00_check_bundle.sh
bash runtime/run/run_full_pipeline.sh
```

`run_full_pipeline.sh`는 train/val 각각에 대해 다음을 수행합니다.

1. 차량 bbox/keypoint 검출
2. 차량 crop에서 CLIP 13차원 occlusion cue 계산
3. CLIP-gated keypoint reconstruction
4. Perception aux cache 생성
5. Perception perception 결과 생성
6. Perception detection으로 Planning perception output 대체
7. Planning adapter 학습 실행
