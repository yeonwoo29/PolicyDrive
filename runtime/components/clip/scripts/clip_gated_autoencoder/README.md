# CLIP-Gated Vehicle Keypoint Autoencoder

기존 좌표 기반 autoencoder는 그대로 두고, CLIP occlusion score를 추가 입력과 gate 제어 신호로 같이 쓰는 새 버전입니다.

원본 파일:
- `scripts/train_vehicle_keypoint_autoencoder.py`

새 파일:
- `scripts/clip_gated_autoencoder/train_clip_gated_vehicle_keypoint_autoencoder.py`
- `scripts/clip_gated_autoencoder/merge_clip_similarity_into_pairs.py`

## 1. 모델 입력

키포인트는 semantic order가 고정된 12개입니다.

1. `Rooftop-Front-Left`
2. `Rooftop-Front-Right`
3. `Rooftop-Rear-Left`
4. `Rooftop-Rear-Right`
5. `Light-Front-Left`
6. `Light-Front-Right`
7. `Light-Rear-Left`
8. `Light-Rear-Right`
9. `Wheel-Front-Left`
10. `Wheel-Front-Right`
11. `Wheel-Rear-Left`
12. `Wheel-Rear-Right`

입력 차원:
- keypoint input: `12 x 2 = 24`
- CLIP raw similarity: `12 occlusion + 1 no occlusion = 13`
- calibrated CLIP probability: `12`

즉 모델 내부에서 쓰는 전체 입력은 다음처럼 분리됩니다.
- keypoint encoder 입력: `24`
- clip encoder 입력: `13 + 12 = 25`

## 2. 모델 구조

구현 위치:
- `ClipGatedVehicleKeypointAutoEncoder` in `train_clip_gated_vehicle_keypoint_autoencoder.py`

기본 구조:

```text
distorted keypoints (24)
  -> keypoint encoder
  -> z_kp

clip raw scores (13)
  -> clip calibration
  -> clip probs (12)
  -> concat(raw 13, prob 12) = 25
  -> clip encoder
  -> z_clip

concat(z_kp, z_clip)
  -> fusion MLP
  -> fused latent
  -> delta head -> delta (24)
  -> gate head  -> learned_gate (12)
```

기본 hidden size 기본값:
- keypoint encoder: `24 -> 128 -> 64 -> 16`
- clip encoder: `25 -> 32 -> 32 -> 16`
- fusion: `32 -> 64`
- delta head: `64 -> 24`
- gate head: `76 -> 12`

여기서 gate head 입력 `76`은:
- fused latent `64`
- clip probs `12`
- 합쳐서 `76`

활성화 블록:
- `Linear -> LayerNorm -> GELU -> Dropout`

## 3. CLIP calibration

raw CLIP similarity를 바로 gate로 쓰지 않고, 각 키포인트에 대해 `no occlusion` score와 비교한 뒤 calibration을 거칩니다.

수식:

```text
clip_logit_i = clip_raw_i - clip_no_occ
clip_logit_i = (clip_logit_i - bias_i) / temperature_i
clip_prob_i = sigmoid(clip_logit_i)
```

의미:
- `clip_prob_i`가 클수록 해당 키포인트가 가려졌을 가능성이 높다고 해석
- `bias`, `temperature`는 선택적으로 JSON에서 주입 가능

## 4. Gate branch

네 아이디어의 핵심은 "가려짐 유사도가 높을수록 복원을 세게, 낮을수록 복원을 약하게" 입니다.

이걸 아래 식으로 구현했습니다.

```text
learned_gate = sigmoid(GateHead([fused_latent, clip_probs]))
gate = min_gate + (1 - min_gate) * (clip_probs * learned_gate)
```

설명:
- `clip_probs`: CLIP이 만든 외부 prior
- `learned_gate`: 모델이 데이터로부터 학습한 내부 gate
- 최종 gate는 둘의 곱으로 만듦
- `min_gate`를 둬서 완전히 0이 되지 않게 함

xy 채널로 펼치면:

```text
gate_xy = repeat_interleave(gate, 2)
```

## 5. 복원 출력 식

모델은 최종 좌표를 직접 새로 생성하지 않고, 보정량 `delta`를 예측합니다.

```text
proposal = x + delta
x_hat = (1 - gate_xy) * x + gate_xy * proposal
     = x + gate_xy * delta
```

의미:
- 가려짐이 크면 `gate`가 커져서 복원이 강해짐
- 가려짐이 작으면 입력을 더 유지함

## 6. Loss 식

구현 위치:
- `compute_losses(...)`

### 6.1 Reconstruction loss

가려진 점 쪽에 더 큰 가중치를 주는 weighted SmoothL1 입니다.

```text
target_weight_i =
  occlusion_target_i, if provided
  else clip_prob_i

recon_weight_i = visible_recon_weight + (1 - visible_recon_weight) * target_weight_i

L_rec = WeightedSmoothL1(x_hat, gt; recon_weight)
```

효과:
- occlusion score가 큰 점은 GT 쪽으로 더 강하게 끌어감
- visible point도 `visible_recon_weight` 만큼은 학습됨

### 6.2 Keep loss

가려지지 않은 점은 원래 입력을 유지하도록 제약합니다.

```text
keep_weight_i = 1 - recon_weight_i
L_keep = WeightedSmoothL1(x_hat, x; keep_weight)
```

효과:
- visible point가 괜히 흔들리는 것을 줄임

### 6.3 Edge geometry loss

semantic edge 길이를 GT와 맞춥니다.

```text
L_edge = SmoothL1(edge_lengths(x_hat), edge_lengths(gt))
```

### 6.4 Pairwise geometry loss

전체 키포인트 간 pairwise distance 구조를 유지합니다.

```text
L_pair = SmoothL1(cdist(x_hat, x_hat), cdist(gt, gt))
```

### 6.5 Gate supervision loss

학습된 gate가 occlusion prior와 크게 어긋나지 않게 합니다.

```text
L_gate = BCE(learned_gate, target_weight)
```

### 6.6 Total loss

```text
L_total =
  L_rec
  + lambda_keep * L_keep
  + lambda_edge * L_edge
  + lambda_pair * L_pair
  + lambda_gate * L_gate
```

기본값:
- `lambda_keep = 0.35`
- `lambda_edge = 0.10`
- `lambda_pair = 0.10`
- `lambda_gate = 0.05`

## 7. 데이터 포맷

학습용 JSONL 각 record는 최소한 아래를 가져야 합니다.

```json
{
  "record_id": "...",
  "split": "train",
  "pred_keypoints": {
    "Rooftop-Front-Left": [x, y]
  },
  "gt_keypoints": {
    "Rooftop-Front-Left": [x, y]
  },
  "clip_cosine_similarity": {
    "Rooftop-Front-Left occlusion": 0.12,
    "...": 0.08,
    "No occlusion": 0.44
  }
}
```

선택적으로:
- `occlusion_target_field`
  - GT occlusion mask 또는 soft target
  - 없으면 `clip_probs`를 pseudo target으로 사용

## 8. CLIP 결과 merge

CLIP similarity JSON을 pair JSONL에 붙일 때:

```powershell
python scripts\clip_gated_autoencoder\merge_clip_similarity_into_pairs.py `
  --pairs-jsonl outputs\carfusion_2ddet_autoencoder_dataset\pairs.jsonl `
  --clip-json outputs\your_clip_similarity.json `
  --output-jsonl outputs\carfusion_2ddet_autoencoder_dataset\pairs_with_clip.jsonl `
  --summary-json outputs\carfusion_2ddet_autoencoder_dataset\pairs_with_clip_summary.json
```

기본 매칭 키:
- pair side: `relative_path`, `image_path`, `crop_path`
- clip side: `image_path`, `relative_path`, `crop_path`
- basename 우선 매칭, 안 되면 full path 정규화 매칭

## 9. 학습 명령 예시

```powershell
python scripts\clip_gated_autoencoder\train_clip_gated_vehicle_keypoint_autoencoder.py train `
  --jsonl outputs\carfusion_2ddet_autoencoder_dataset\pairs_with_clip.jsonl `
  --pred-field pred_keypoints `
  --gt-field gt_keypoints `
  --clip-field clip_cosine_similarity `
  --split-field split `
  --train-split-values train `
  --val-split-values val `
  --device cuda `
  --checkpoint runs\checkpoints\clip_gated_vehicle_keypoint_autoencoder.pt `
  --metrics-json outputs\clip_gated_vehicle_keypoint_autoencoder_metrics.json
```

## 10. 복원 명령 예시

```powershell
python scripts\clip_gated_autoencoder\train_clip_gated_vehicle_keypoint_autoencoder.py restore `
  --checkpoint runs\checkpoints\clip_gated_vehicle_keypoint_autoencoder.pt `
  --input-json outputs\carfusion_2ddet_autoencoder_dataset\pairs_with_clip.jsonl `
  --input-field pred_keypoints `
  --clip-field clip_cosine_similarity `
  --output-json outputs\carfusion_2ddet_autoencoder_dataset\restored_pairs_with_clip.jsonl `
  --output-field restored_keypoints `
  --gate-field restoration_gate `
  --device cuda
```

출력에는 아래가 추가됩니다.
- `restored_keypoints`
- `restoration_gate`

즉 복원 좌표뿐 아니라 "어느 키포인트를 얼마나 강하게 복원했는지"도 같이 볼 수 있습니다.
