<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Vehicle Trajectory Anomaly Detection</h1>

<p align="center">도로 CCTV 차량 이상궤적 탐지 연구: 석사논문 LSTM 오토인코더(F1 0.25)에서 차로 상대 규칙 + AE 하이브리드 시스템(F1 0.85, PR-AUC 0.97)으로의 방법론 진화</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Detection-YOLOv8-red.svg" alt="YOLOv8">
  <img src="https://img.shields.io/badge/Experiments-%E2%91%A0%20%E2%86%92%20%E2%91%AE-purple.svg" alt="Experiments 1 to 15">
  <img src="https://img.shields.io/badge/F1-0.25%20%E2%86%92%200.85-green.svg" alt="F1 0.25 to 0.85">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

이 저장소는 석사학위논문 원형 파이프라인(1~5단계: YOLOv8 차량 추적, 횡방향 밀도 차선 추정, 지점 클러스터링, LSTM 오토인코더 `F1 0.25`)과, 이를 차로 상대 규칙 + LSTM-AE 하이브리드 탐지기(**F1 0.85 / PR-AUC 0.97**)로 발전시킨 **15차례 통제 후속 실험(`6_evaluation/`)**을 함께 담고 있습니다.

## 연구 개요 및 기본 파이프라인

- **궤적 추출**: 전국 40개 지점(지점 11~50) 도로 CCTV 영상에서 YOLOv8 탐지·추적으로 차량 궤적 수집
- **차선·곡률 추정**: 궤적 횡방향 밀도 히스토그램 피크로 차로 수·차선 위치·곡률 추정 (DeepLabV3/CLRNet 영상 분할도 병행 실험)
- **지점 클러스터링 및 시퀀스 모델링**: 차로 수·평균속도·통행량 기준 군집화(K-means/DBSCAN/GMM/계층적) 후 50프레임 시퀀스 기반 LSTM-AE 학습
- **15단계 방법론 개선 (`①`–`⑮`)**: 단순 재구성 오차 대신 지점별 차로 상대 특징, 2D 방향장, 하단 중앙점 추적, 오탐 매칭 검증 도입

```text
CCTV 영상 (지점 11~50)
   │
   ▼
[1] 궤적 추출 ──── YOLOv8 + 객체 추적 -> TrackID별 (X, Y, Time) CSV
   │
   ▼
[2] 차선 검출 ──── 횡방향 밀도 피크 / 곡률 추정 -> 도로 정보 CSV
   │
   ▼
[3] 데이터 전처리 ─ 짧은 궤적 제거, 상대좌표 변환, 50스텝 시퀀스
   │
   ▼
[4] 지점 클러스터링 ─ K-means / DBSCAN / GMM / 계층적 군집
   │
   ▼
[5] 기본 LSTM-AE ── 정상 궤적 재구성 오차 기준선 (F1 0.25)
   │
   ▼
[6] 15단계 개선 실험 ─ 차로 상대 규칙 + AE 하이브리드 + 오탐 매칭 검증 (F1 0.85)
```

## 디렉터리 구성

| 디렉터리 | 내용 |
|---|---|
| `1_trajectory_extraction/` | YOLOv8 차량 탐지·추적 및 궤적 CSV 생성·시각화 검증 |
| `2_lane_detection/` | 횡방향 히스토그램 차선 검출, 차로 수 카운트, 곡률 추정, 라벨링 도구 |
| `3_preprocessing/` | 궤적 시퀀스화, 좌표 변환, 도로 정보 결합 |
| `4_clustering/` | 지점 특성 클러스터링 및 클러스터별 LSTM-AE 모델 학습 |
| `5_lstm_autoencoder/` | TensorFlow/Keras LSTM 오토인코더 정의 및 학습 스크립트 |
| `6_evaluation/` | 합성 이상 평가셋, 비교 평가, 개선 실험 `①`–`⑮` 스크립트 |
| `docs/` | 상세 분석 리포트([ANALYSIS.md](docs/ANALYSIS.md), [ROADMAP.md](docs/ROADMAP.md), [JOURNEY.md](docs/JOURNEY.md)) 및 그림 |

## 실행 검증 및 방법론 진화 (`①`–`⑮`)

전 단계를 실제 데이터로 재실행한 뒤, 부정적 결과와 소표본 철회까지 포함한 15개 실험을 동일한 6단계 루프로 검증했습니다. 4단계(오탐 매칭 검증)는 F1 단일 수치만 봤을 때 임계값 완화 착시에 속아 잘못된 개선을 채택하는 문제를 막기 위해 도입했습니다.

![Experiment process](docs/analysis/01_experiment_process.png)

### 전체 실험 요약 (`①`–`⑮`)

확대 합성 이상 평가셋(역주행·차로횡단·급정거·지그재그) 기준 논문 원방법(LSTM-AE 재구성 오차) 대비 **F1 0.25 -> 0.85** 향상:

| # | 실험 | 판정 |
|---|---|---|
| ① | 지점별 정규화 (카메라 스케일 편향 해소) | ✅ 채택 |
| ② | 지점별 정상 기준 임계값 분리 | ✅ 채택 |
| ③ | 정량 합성 이상 평가셋 확립 | ✅ 채택 |
| ④ | 차로 상대 특징 + 2D 방향장 (`F1 0.25 -> 0.67`) | ✅ 채택 |
| ⑤ | 소실점 기반 자동 원근 보정 (추적 지터 증폭으로 순손실) | ❌ 기각 |
| ⑥ | 입력 품질 스택 (Savitzky-Golay 스무딩만 유효, 나머지 기각) | ⚠️ 부분 채택 |
| ⑦ | 하단 중앙점 재추출 + 짝비교 검증 -> **채택 구성 A2 확립** | ✅ 채택 |
| ⑧ | 위성사진 대응점 실측 호모그래피 (미터 물리량 확보) | ⚠️ 물리량만 채택 |
| ⑨ | 곡선 중심선 좌표계 + 4배 확대 평가셋 (`24`/유형; ⑧ 소표본 탐지 개선 철회) | ❌ 기각 (방법론 교훈) |
| ⑩ | 방향장 수직 변위 특징 `cross_flow` (차로횡단 `11 -> 47%`) | ✅ 채택 |
| ⑪ | 하이브리드 스코어: 6개 규칙 + LSTM-AE (`AE`가 지그재그 보완, `F1 0.81 -> 0.85`) | ✅ 채택 (F1 0.85) |
| ⑫ | EVT/POT 동적 임계값 (`GPD` 꼬리 적합, 오탐 `11 -> 7`, 앵커 민감도 `3–7배↓`) | ⚠️ 조건부 운영 대안 |
| ⑬ | 예측 기반 이상 점수 (`seq2seq`: AE와 `r=0.86`, 역주행 `1%` 무반응) | ❌ 기각 |
| ⑭ | 융합 위상 × 운영점: OR 융합 `F1 0.88`이 오경보 예산 착시임을 규명 (`q85: F1 0.92, FPR 18%`) | ✅ 방법론 채택 |
| ⑮ | AE 학습 예산 `10 -> 60` 에폭 (`F1 0.85 -> 0.89` 역시 임계값 이동 착시; `PR-AUC +0.006`) | ❌ 기각 |

**채택 구성 (`A2 + D3 + 하이브리드`)**: 이미지 좌표 + 하단 중앙점 + Savitzky-Golay 스무딩 + 직선 차선 모델 + 6특징 규칙 점수와 LSTM-AE 재구성 오차의 지점별 z-정규화 평균 결합으로 **F1 0.85 / PR-AUC 0.97**을 달성했습니다.

### 성능 진화

| 방법 | F1 | 비고 |
|---|---:|---|
| LSTM-AE 재구성 오차 (논문 원방법) | 0.25 | 행동 이상 대부분 미탐지 |
| + 차로 상대 특징 + 2D 방향장 (④) | 0.67 | 규칙 기반 점수로 전환 |
| + 궤적 스무딩 (⑥) | 0.69 | |
| + 하단 중앙점 재추출 (⑦) | 0.70 | 채택 구성 `A2` |
| + `cross_flow` / `osc` 특징 (⑩) | 0.81 | 차로횡단 `11 -> 47%` |
| + LSTM-AE 하이브리드 mean (⑪) | **0.85** | AE가 지그재그 보완 (`40 -> 70%`) |

유형별 탐지율(`q95`, 명목 오경보율 5%): **역주행 100% · 급정거 89% · 지그재그 70% · 차로횡단 46%** *(규칙 단독 47% -> 하이브리드 z-스코어 결합 후 46%)*. `q85`(FPR 18%) 운영점에서는 **F1 0.92**(Recall `0.93`, 차로횡단 `79%`, 지그재그 `91%`)에 도달합니다.

![Method evolution](docs/analysis/00_method_evolution.png)

### 핵심 결과 및 교훈

![Rule-based vs LSTM-AE](docs/analysis/10_rule_based_eval.png)

![Lane-cross features](docs/analysis/16_lane_cross_features_eval.png)

![Fusion operating point](docs/analysis/20_fusion_operating_point.png)

1. **좌표계 편향부터 의심해야 합니다**: 통합 모델 이상 판정 37건이 전부 한 지점에 쏠렸는데, 운전 행동이 아니라 카메라 해상도를 학습한 결과였습니다(`①`–`②`).
2. **구조 위반에는 규칙이, 진동 패턴에는 AE가 강합니다**: 규칙이 역주행·`cross_flow`를 주도하고, AE가 규칙이 놓친 고주파 지그재그를 회수합니다(`④`, `⑩`, `⑪`).
3. **기하 보정은 잡음도 함께 키웁니다**: 자동(`⑤`–`⑦`)·실측(`⑧`–`⑨`) 호모그래피 모두 탐지에는 순손실이었으며, 이미지 좌표의 원근 압축이 암묵적 정규화로 작동했습니다(실측 호모그래피는 `km/h`, `m` 물리량 산출용으로 분리).
4. **오경보 예산과 표본 크기를 반드시 매칭해야 합니다**: 지점·유형당 `6`개 표본의 개선은 `24`개 확대셋에서 재현되지 않았고(`⑨`), OR 융합(`0.88`)과 60에폭 AE(`0.89`)는 동일 FPR에서 채택 구성에 모두 밀렸습니다(`⑭`, `⑮`).
5. **접히는 특징을 피하고 불변량에 맞는 점수를 선택해야 합니다**: 다차로 횡단 시 0으로 접히는 최근접 차선 거리 대신 2D 방향장 수직 변위(`cross_flow`)로 해결했고(`⑩`), `seq2seq` 예측기는 기하학적으로 정상과 같은 역주행에 무반응이었습니다(`⑬`).

## 결과 예시 (지점 11)

`6_evaluation/result_example_figures.py`로 실제 지점 11 CCTV 궤적에서 생성한 예시입니다:

![Trajectories and lane model](docs/images/example_trajectories_lanes.png)

![Anomaly types](docs/images/example_anomaly_types.png)

![Detection example](docs/images/example_detection.png)

## 실행 환경 및 논문 정보

```bash
pip install -r requirements.txt
export TRAJECTORY_DATA_DIR=/path/to/trajectory_data   # 기본 ./data 경로 재정의
```

- Python 3.9+ (`ultralytics`, `OpenCV`, `TensorFlow/Keras`, `scikit-learn`, `pandas`)
- CCTV 원본 영상, 궤적 CSV, 모델 가중치(`.pt`, `.pth`)는 용량 및 데이터 제공 조건상 제외했으며, 주요 스크립트는 `TRAJECTORY_DATA_DIR` 환경변수(`./data` 기본값)를 사용합니다.
- **석사학위논문**: *LSTM 오토인코더를 활용한 차량이상궤적식별 정확도 향상에 관한 연구*, 윤채민 (인하대학교, 2025) · 라이선스: [MIT](LICENSE)
