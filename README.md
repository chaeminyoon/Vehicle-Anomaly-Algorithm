<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Vehicle Trajectory Anomaly Detection</h1>

<p align="center">Evolution of a road CCTV anomaly detector from an LSTM autoencoder thesis baseline (F1 0.25) to a lane-relative hybrid rule + AE system (F1 0.85, PR-AUC 0.97).</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/Detection-YOLOv8-red.svg" alt="YOLOv8">
  <img src="https://img.shields.io/badge/Experiments-%E2%91%A0%20%E2%86%92%20%E2%91%AE-purple.svg" alt="Experiments 1 to 15">
  <img src="https://img.shields.io/badge/F1-0.25%20%E2%86%92%200.85-green.svg" alt="F1 0.25 to 0.85">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

This repository preserves the original M.E. thesis pipeline (Stages 1–5: YOLOv8 vehicle tracking, lateral-histogram lane estimation, road clustering, and an LSTM autoencoder scoring `F1 0.25`) alongside the **15 controlled follow-up experiments** (`6_evaluation/`) that evolved it into a lane-relative rule + LSTM-AE hybrid detector reaching **F1 0.85 / PR-AUC 0.97**.

## Overview & Base Pipeline

- **Trajectory extraction**: YOLOv8 detection and tracking across 40 nationwide CCTV sites (sites 11–50).
- **Lane & curvature estimation**: Estimates lane counts, lane positions, and curvature from lateral trajectory-density peaks (DeepLabV3/CLRNet image segmentation also tested).
- **Site clustering & sequence modeling**: Groups sites by lane count, mean speed, and traffic volume (K-means, DBSCAN, GMM, hierarchical), then trains per-cluster and unified LSTM autoencoders over 50-frame sequences.
- **Controlled evolution (`①`–`⑮`)**: Replaced raw pixel reconstruction scoring with per-site lane-relative features, a 2D direction field, bottom-center box tracking, and matched-false-alarm verification.

```text
CCTV footage (sites 11–50)
   │
   ▼
[1] Trajectory extraction ── YOLOv8 + tracking -> per-TrackID (X, Y, Time) CSV
   │
   ▼
[2] Lane detection ───────── lateral density peaks / curvature -> road-info CSV
   │
   ▼
[3] Preprocessing ────────── filter short tracks, relative coords, 50-step sequences
   │
   ▼
[4] Location clustering ──── K-means / DBSCAN / GMM / hierarchical
   │
   ▼
[5] Baseline LSTM-AE ─────── normal sequence reconstruction error (F1 0.25)
   │
   ▼
[6] 15-Experiment Evolution ── lane-relative rules + AE hybrid + matched-FP verification (F1 0.85)
```

## Directory Layout

| Directory | Contents |
|---|---|
| `1_trajectory_extraction/` | YOLOv8 vehicle detection/tracking, trajectory CSV generation and validation |
| `2_lane_detection/` | Lateral-histogram lane detection, lane counting, curvature estimation, labeling tools |
| `3_preprocessing/` | Trajectory sequencing, coordinate transforms, road-info joins |
| `4_clustering/` | Road-profile clustering and per-cluster LSTM-AE training |
| `5_lstm_autoencoder/` | TensorFlow/Keras LSTM autoencoder architecture and training scripts |
| `6_evaluation/` | Synthetic anomaly benchmark, comparative accuracy, and experiments `①`–`⑮` |
| `docs/` | Detailed Korean reports ([ANALYSIS.md](docs/ANALYSIS.md), [ROADMAP.md](docs/ROADMAP.md), [JOURNEY.md](docs/JOURNEY.md)) & figures |

## Verification & Methodology Evolution (`①`–`⑮`)

Every stage was re-run on real trajectories and iterated through 15 controlled experiments, including negative results and one small-sample retraction. Stage 4 (matched-false-alarm verification) was added because raw F1 alone falsely approved two changes that merely loosened thresholds:

![Experiment process](docs/analysis/01_experiment_process.png)

### Full Experiment Summary

Measured on the enlarged synthetic anomaly benchmark (wrong-way, lane-cross, sudden-stop, zigzag) against the thesis LSTM-AE baseline:

| # | Experiment | Verdict |
|---|---|---|
| ① | Per-location normalization (removes camera scale bias) | ✅ adopted |
| ② | Per-location normal calibration thresholds | ✅ adopted |
| ③ | Quantitative synthetic anomaly benchmark | ✅ adopted |
| ④ | Lane-relative features + 2D direction field (`F1 0.25 -> 0.67`) | ✅ adopted |
| ⑤ | Vanishing-point automatic perspective rectification (amplified tracking jitter; net loss) | ❌ rejected |
| ⑥ | Input-quality stack (Savitzky-Golay smoothing helped; outlier/interpolation rejected) | ⚠️ partial |
| ⑦ | Bottom-center re-extraction + paired test -> **adopted config A2** | ✅ adopted |
| ⑧ | Measured homography from satellite correspondences (metric speed/offset units) | ⚠️ physical units only |
| ⑨ | Curved centerline coordinates + 4x larger eval set (`24`/cell; retracted small-sample ⑧ detection gain) | ❌ rejected (methodology) |
| ⑩ | Direction-field-perpendicular `cross_flow` feature (lane-cross `11 -> 47%`) | ✅ adopted |
| ⑪ | Hybrid score: 6 rules + LSTM-AE (`AE` recovers zigzag; `F1 0.81 -> 0.85`) | ✅ adopted (F1 0.85) |
| ⑫ | EVT/POT dynamic thresholds (`GPD` tail fit, `FP 11 -> 7`, `3–7x` less anchor-sensitive) | ⚠️ conditional ops option |
| ⑬ | Prediction-based score (`seq2seq`: `r=0.86` with AE, blind to wrong-way `1%`) | ❌ rejected |
| ⑭ | Fusion topology x operating point: unmasked OR-fusion `F1 0.88` as looser FP budget (`q85: F1 0.92, FPR 18%`) | ✅ methodology adopted |
| ⑮ | AE training budget `10 -> 60` epochs (`F1 0.85 -> 0.89` reduced to threshold shift; `PR-AUC +0.006`) | ❌ rejected |

**Adopted configuration (`A2 + D3 + hybrid`)**: image coordinates + bottom-center tracking + Savitzky-Golay smoothing + straight lane model + 6-feature rule score fused via per-site z-normalized mean with LSTM-AE reconstruction error, achieving **F1 0.85 / PR-AUC 0.97**.

### Performance Evolution

| Method | F1 | Note |
|---|---:|---|
| LSTM-AE reconstruction error (thesis baseline) | 0.25 | Misses most behavioral anomalies |
| + lane-relative features + 2D direction field (④) | 0.67 | Switch to rule-based scoring |
| + trajectory smoothing (⑥) | 0.69 | |
| + bottom-center re-extraction (⑦) | 0.70 | Adopted config `A2` |
| + `cross_flow` / `osc` features (⑩) | 0.81 | Lane-cross `11 -> 47%` |
| + LSTM-AE hybrid mean (⑪) | **0.85** | AE complements zigzag (`40 -> 70%`) |

Per-type detection at `q95` (nominal 5% FPR): **wrong-way 100% · sudden-stop 89% · zigzag 70% · lane-cross 46%** *(47% rule-only -> 46% after hybrid z-score fusion)*. At `q85` (18% FPR), the same score reaches **F1 0.92** (recall `0.93`, lane-cross `79%`, zigzag `91%`).

![Method evolution](docs/analysis/00_method_evolution.png)

### Key Figures & Findings

![Rule-based vs LSTM-AE](docs/analysis/10_rule_based_eval.png)

![Lane-cross features](docs/analysis/16_lane_cross_features_eval.png)

![Fusion operating point](docs/analysis/20_fusion_operating_point.png)

1. **Check coordinate-frame bias first**: All 37 unified-model alerts came from a single camera; it learned image resolution rather than driving behavior (`①`–`②`).
2. **Domain rules beat reconstruction on structural violations, while AE complements oscillations**: Rules dominate wrong-way and `cross_flow`, while AE recovers high-frequency zigzag (`④`, `⑩`, `⑪`).
3. **Geometric rectification amplifies tracking noise**: Both automatic (`⑤`–`⑦`) and measured (`⑧`–`⑨`) homography hurt detection because image-plane compression acted as implicit normalization; measured homography remains useful for metric units (`km/h`, `m`).
4. **Match false-alarm budgets and sample sizes**: Gains from `6` anomalies/cell failed at `24`/cell (`⑨`), and both OR-fusion (`0.88`) and 60-epoch AE (`0.89`) collapsed at matched FPR (`⑭`, `⑮`).
5. **Avoid folding distance features & match scores to invariants**: Nearest-lane distance folds to zero after crossing multiple lanes (fixed by `cross_flow` against the 2D direction field, `⑩`), and `seq2seq` prediction error proved blind to geometrically valid wrong-way tracks (`⑬`).

## Visual Examples (Site 11)

Generated from real site-11 CCTV tracks via `6_evaluation/result_example_figures.py`:

![Trajectories and lane model](docs/images/example_trajectories_lanes.png)

![Anomaly types](docs/images/example_anomaly_types.png)

![Detection example](docs/images/example_detection.png)

## Environment & Thesis

```bash
pip install -r requirements.txt
export TRAJECTORY_DATA_DIR=/path/to/trajectory_data   # override default ./data path
```

- Python 3.9+ (`ultralytics`, `OpenCV`, `TensorFlow/Keras`, `scikit-learn`, `pandas`).
- Raw CCTV footage, trajectory CSVs, and model weights (`.pt`, `.pth`) are excluded due to size and data-sharing constraints; scripts default to `TRAJECTORY_DATA_DIR` (`./data`).
- **M.E. Thesis**: *A Study on Improving the Accuracy of Vehicle Anomalous Trajectory Identification Using an LSTM Autoencoder*, Chaemin Yoon (Inha University, 2025) · License: [MIT](LICENSE)
