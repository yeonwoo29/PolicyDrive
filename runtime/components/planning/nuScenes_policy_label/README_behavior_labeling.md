# Planning-Nusc Behavior Labeling README

이 문서는 `Planning-Nusc`를 처음 받은 사람이 repo를 clone하고 nuScenes 데이터와 info PKL만 준비된 상태에서, 현재 구현된 규칙 기반 ego behavior labeling 파이프라인을 이해하고 실행할 수 있도록 정리한 운영 문서다.

## 1. 이 라벨링이 하는 일

현재 파이프라인은 nuScenes ego 차량에 대해 오프라인 규칙 기반 behavior label을 만든다.

핵심 구조는 2단계다.

1. `coarse_command_name`
   - `go_straight`
   - `turn_left`
   - `turn_right`
2. `fine_behavior_modifier`
   - `nominal`
   - `yield`
   - `keep_follow`
   - `stop`
   - `stop_creep`
   - `lane_change_left`
   - `lane_change_right`

즉 예전처럼 flat `behavior_9` 하나를 바로 찍는 구조가 아니라,

- `직진 / 좌회전 / 우회전`은 기존 repo oracle을 그대로 쓰고
- 그 위에 규칙 기반 modifier를 붙이는 구조다.

## 2. 무엇을 입력으로 쓰는가

이 파이프라인은 모델 예측을 사용하지 않는다. 모두 GT/오라클 기반 오프라인 신호를 사용한다.

주요 입력은 다음과 같다.

- `gt_ego_fut_trajs`
- `gt_ego_fut_masks`
- `gt_agent_fut_trajs`
- `gt_agent_fut_masks`
- `gt_ego_fut_cmd`
- `gt_boxes`
- `gt_names`
- `gt_velocity`
- `ego_status`
- raw nuScenes map JSON/API

중요한 점:

- `gt_ego_fut_trajs`, `gt_agent_fut_trajs`는 cumulative trajectory가 아니라 per-step offset이다.
- geometry를 계산하기 전에 누적 복원(cumulative reconstruction)을 해야 한다.
- dynamic traffic-light state는 현재 wiring에 없으므로 사용하지 않는다.

## 3. coarse command는 어떻게 생기나

현재 labeling 단계에서 `직진 / 좌 / 우`를 새로 추론하지 않는다.

이미 info PKL 안에 들어 있는 `gt_ego_fut_cmd`를 읽어서 그대로 사용한다.

이 필드는 upstream converter가 만든다.

- 파일: `tools/data_converter/nuscenes_converter.py`
- 규칙: final future lidar-frame `x` displacement 기준
- class order: `[turn_right, turn_left, go_straight]`

현재 converter 기준 coarse command 생성 규칙은 다음과 같다.

- final future `x >= 2m` -> `turn_right`
- final future `x <= -2m` -> `turn_left`
- 그 외 -> `go_straight`

즉 coarse command는

- 사람이 수동으로 단 라벨이 아니고
- Planning 모델 예측도 아니고
- GT future에서 파생된 oracle command다.

## 4. fine modifier는 어떻게 정하나

modifier는 PATH, SPEED, CAUSE 같은 중간 증거를 만든 뒤, coarse command 조건 하에서 최종 선택한다.

### 4.1 PATH

파일: `tools/behavior_labeling/rules.py`

PATH 후보는 다음과 같다.

- `turn_left`
- `turn_right`
- `lane_change_left`
- `lane_change_right`
- `keep`

핵심 기준:

- heading 변화
- signed lateral shift
- longitudinal progress
- lane transition evidence
- intersection / lane connector 문맥

간단히 말하면:

- 교차로 문맥에서 크게 꺾이면 `turn_left/right`
- 직진 문맥에서 옆 차선으로 충분히 이동하면 `lane_change_left/right`
- 나머지는 `keep`

### 4.2 SPEED

파일: `tools/behavior_labeling/rules.py`

SPEED 후보는 다음과 같다.

- `maintain`
- `slow_down`
- `speed_up`
- `stop`
- `creep`

핵심 기준:

- 현재 속도
- 미래 평균 속도
- 미래 끝 속도
- near-zero motion duration
- 총 진행 거리

간단히 말하면:

- 거의 안 움직이고 오래 멈추면 `stop`
- 완전 정지는 아니지만 천천히 굴러가면 `creep`
- 속도가 의미 있게 줄면 `slow_down`
- 속도가 의미 있게 늘면 `speed_up`
- 나머지는 `maintain`

### 4.3 CAUSE

파일: `tools/behavior_labeling/rules.py`

CAUSE 후보는 다음과 같다.

- `none`
- `lead`
- `crossing_conflict`
- `merge_conflict`
- `stopline_rule`

각 의미는 다음과 같다.

- `lead`: 같은 lane 앞차를 따라가는 상황
- `crossing_conflict`: 교차로/횡단보도 근처에서 다른 동적 agent와 경로 충돌 가능성이 있는 상황
- `merge_conflict`: lane change 문맥에서 옆 차선 gap conflict가 있는 상황
- `stopline_rule`: stopline 근처에서 정지/creep 하는 상황

### 4.4 최종 modifier

파일: `tools/behavior_labeling/rules.py`

현재 우선순위는 다음과 같다.

1. `yield`
2. `keep_follow`
3. `stop_creep`
4. `stop`
5. `lane_change_left`
6. `lane_change_right`
7. `nominal`

각 modifier의 의미는 다음과 같다.

#### `yield`

다음 조건이 같이 만족될 때 붙는다.

- cause가 `crossing_conflict` 또는 `merge_conflict`
- speed가 `slow_down`, `stop`, `creep` 중 하나

중요:

- 현재는 ego/agent 전체 path 최소거리로 보지 않는다.
- 같은 future step끼리만 비교하는 step-aligned conflict 판정을 쓴다.
- 비교 구간은 `min(valid_ego_steps, valid_agent_steps)`까지만 본다.
- 즉 뒤차의 더 긴 GT future가 한참 뒤에 ego 경로와 가까워지는 것만으로는 `yield`를 덜 붙이도록 바뀌었다.

#### `keep_follow`

다음 조건이 같이 만족될 때 붙는다.

- coarse command가 `go_straight`
- PATH가 `keep`
- same-lane lead evidence 존재
- ego speed가 `slow_down`, `stop`, `creep` 중 하나
- map/topology가 있어 lane match를 안정적으로 확인 가능

쉽게 말하면:

- 직진 중
- 같은 차선 앞차가 있고
- 그 앞차 때문에 감속/정지/크리프하면 `keep_follow`

#### `stop_creep`

- speed가 `creep`
- 더 강한 `yield` 또는 `keep_follow`가 없을 때

#### `stop`

- speed가 `stop`
- 더 강한 `yield` 또는 `keep_follow`가 없을 때

#### `lane_change_left` / `lane_change_right`

다음 조건이 필요하다.

- coarse command가 `go_straight`
- PATH가 해당 lane change
- lane transition evidence 존재
- intersection 상황이 아님

#### `nominal`

- 위의 더 강한 modifier가 아무것도 성립하지 않을 때 기본값으로 붙는다.

## 5. coarse command별 허용 modifier

현재 허용 관계는 다음과 같다.

- `go_straight`
  - `nominal`
  - `yield`
  - `keep_follow`
  - `stop`
  - `stop_creep`
  - `lane_change_left`
  - `lane_change_right`
- `turn_left`
  - `nominal`
  - `yield`
  - `stop`
  - `stop_creep`
- `turn_right`
  - `nominal`
  - `yield`
  - `stop`
  - `stop_creep`

중요:

- `keep_follow`는 straight-only
- `lane_change_left/right`도 straight-only
- left/right에서 lane change나 keep_follow가 trigger되면 조용히 바꾸지 않고 contradiction diagnostics로 남긴다.

## 6. confidence / abstention / contradiction

현재 파이프라인은 라벨만 저장하지 않고 품질 상태도 같이 저장한다.

주요 상태:

- `ok`
- `low_confidence`
- `contradiction_resolved`
- `contradiction_abstain`
- `topology_unresolved`
- `skipped`

의미:

- `ok`: 규칙이 정상적으로 정리됨
- `low_confidence`: 규칙은 정해졌지만 확신 낮음
- `contradiction_resolved`: invalid candidate도 있었지만 valid candidate가 있어서 우선순위대로 하나 선택
- `contradiction_abstain`: raw candidate는 있었지만 coarse command 기준 valid candidate가 없어 최종 라벨을 비움
- `topology_unresolved`: map/topology 부족으로 안정적 판단 불가
- `skipped`: GT future나 oracle command가 없어 라벨링 불가

## 7. 어떤 코드가 실제로 라벨링에 쓰이나

아래 파일들이 현재 behavior labeling의 핵심이다.

### upstream / 데이터 준비

- `tools/data_converter/nuscenes_converter.py`
  - `gt_ego_fut_trajs`, `gt_agent_fut_trajs`, `gt_ego_fut_cmd` 생성

### config / path / dataset 접근

- `configs/behavior_labeling_nuscenes.py`
  - threshold, split policy, output root, allowed modifiers, precedence 설정
- `tools/behavior_labeling/paths.py`
  - dataset root, output root, info PKL 경로 해석
- `tools/behavior_labeling/dataset.py`
  - info PKL 로드
  - raw nuScenes sample timestamp 접근

### feature extraction / map reasoning

- `tools/behavior_labeling/features.py`
  - cumulative trajectory 복원
  - ego motion feature 계산
  - coarse command parsing
  - agent local future path 복원
- `tools/behavior_labeling/map_reasoning.py`
  - raw map reopen
  - lane sequence / lane transition / stopline / intersection 문맥 계산

### rule engine / output schema

- `tools/behavior_labeling/rules.py`
  - PATH / SPEED / CAUSE 분류
  - fine modifier resolution
  - confidence / low-confidence / label_status 처리
- `tools/behavior_labeling/pipeline.py`
  - per-sample feature extraction
  - lead / crossing_conflict / merge_conflict / stopline candidate 계산
  - 최종 JSONL row 조립

### report / visualization helper

- `tools/behavior_labeling/reporting.py`
  - table / report 렌더링
- `tools/behavior_labeling/visualization.py`
  - camera montage + BEV overlay 렌더링

### top-level 실행 스크립트

- `tools/inspect_nuscenes_behavior_schema.py`
  - repo wiring / schema / split 구조 점검
- `tools/eda_nuscenes_behavior_priors.py`
  - EDA와 threshold candidate 자료 생성
- `tools/build_nuscenes_behavior_labels.py`
  - full 또는 dry-run label JSONL 생성
- `tools/analyze_nuscenes_behavior_labels.py`
  - 통계 / figure / markdown report 생성
- `tools/visualize_nuscenes_behavior_labels.py`
  - 예시 이미지 생성

## 8. 데이터와 기본 경로

현재 기본 config는 다음 경로를 우선 사용한다.

### raw dataset root

- `D:/nuScenes/nuScenes_data`
- WSL에서는 `/workspace/nuScenes/nuScenes_data`

### output root

- `D:/nuScenes/nuScenes_policy_label`
- WSL에서는 `/workspace/nuScenes/nuScenes_policy_label`

### info PKL

- train: `data/infos/nuscenes_infos_train.pkl`
- val: `data/infos/nuscenes_infos_val.pkl`
- test: `data/infos/nuscenes_infos_test.pkl`

현재 확인된 split 크기:

- train: `28,130`
- val: `6,019`
- test: `6,008`

full labeling 대상은 train + val 전체다.

즉 현재 기본 full labeling은 총 `34,149` 샘플이다.

## 9. test split은 왜 라벨링하지 않나

공식 `test` info PKL에는 labeling에 필요한 GT가 없다.

없는 항목:

- `gt_ego_fut_trajs`
- `gt_agent_fut_trajs`
- `gt_ego_fut_cmd`
- `gt_boxes`
- `ego_status`

그래서 현재 파이프라인은 `test`를 audit-only로 둔다.

중요:

- 현재 기본 Planning config는 train에는 train PKL을 쓰고
- val/test 항목 모두 `nuscenes_infos_val.pkl`을 가리킨다.

즉 기본 설정상 공식 test split을 직접 평가에 쓰지 않고, val 기반 평가를 한다.


### 10.2 경로가 맞는지 점검

```bash
python tools/inspect_nuscenes_behavior_schema.py --config configs/behavior_labeling_nuscenes.py
```

이 단계에서 다음을 확인한다.

- repo wiring
- info PKL 존재 여부
- raw dataset path resolution
- coarse command field 존재 여부
- split 크기

### 10.3 optional: EDA

```bash
python tools/eda_nuscenes_behavior_priors.py --config configs/behavior_labeling_nuscenes.py
```

### 10.4 dry-run

```bash
python tools/build_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --dry-run --resume
python tools/analyze_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --mode dry_run
python tools/visualize_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --mode dry_run
```

### 10.5 full labeling

```bash
python tools/build_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --resume
python tools/analyze_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --mode full
python tools/visualize_nuscenes_behavior_labels.py --config configs/behavior_labeling_nuscenes.py --mode full --examples-per-class 100 --rule-examples-per-bucket 100 --output-subdir full_examples_100
```
