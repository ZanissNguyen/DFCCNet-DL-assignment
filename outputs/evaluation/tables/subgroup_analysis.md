# Condition-Based & Subgroup Evaluation on Test Split (N = 123)

## 1. Duplicate & Data-Quality Sensitivity

| Subset | N | A (baseline) MAE / RMSE | B (fine_tune) MAE / RMSE | C (enhance_multiscale) MAE / RMSE | D1 (enhance_residual) MAE / RMSE | D2 (enhance_both) MAE / RMSE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Test Split | 123 | 12.06 / 18.17 | 12.37 / 19.59 | 12.50 / 18.92 | 17.56 / 26.10 | 16.45 / 22.58 |
| Excl. Cross-Split Duplicates (`540.jpg`, `541.jpg`) | 121 | 12.05 / 18.24 | 12.44 / 19.72 | 12.54 / 19.03 | 17.57 / 26.22 | 16.37 / 22.60 |
| Excl. All Duplicates & Flagged `582.jpg` | 118 | 12.15 / 18.42 | 12.58 / 19.94 | 12.71 / 19.24 | 17.75 / 26.47 | 16.48 / 22.80 |

## 2. By EDA Count Group (`eda/count_labels.json`)

| Group | N | A MAE / RMSE (Bias) | B MAE / RMSE (Bias) | C MAE / RMSE (Bias) | D1 MAE / RMSE (Bias) | D2 MAE / RMSE (Bias) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| <100 | 44 | 4.44 / 5.87 (+1.1) | 4.14 / 5.62 (-0.9) | 5.67 / 6.99 (+0.0) | 6.44 / 7.95 (-2.8) | 11.25 / 12.70 (+10.9) |
| 100-120 | 13 | 6.14 / 7.87 (-1.4) | 6.70 / 9.00 (-4.8) | 7.42 / 9.38 (+0.4) | 10.75 / 12.57 (-4.5) | 8.48 / 11.43 (+6.1) |
| >120 | 66 | 18.31 / 24.09 (-5.0) | 18.98 / 26.05 (-10.7) | 18.05 / 24.85 (-9.5) | 26.31 / 34.58 (-20.2) | 21.48 / 28.58 (-11.6) |

## 3. By Paper Density Level (DFCCNet Fig. 9)

| Group | N | A MAE / RMSE (Bias) | B MAE / RMSE (Bias) | C MAE / RMSE (Bias) | D1 MAE / RMSE (Bias) | D2 MAE / RMSE (Bias) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Level 1 (<100) | 44 | 4.44 / 5.87 (+1.1) | 4.14 / 5.62 (-0.9) | 5.67 / 6.99 (+0.0) | 6.44 / 7.95 (-2.8) | 11.25 / 12.70 (+10.9) |
| Level 2 (100-200) | 39 | 10.56 / 14.78 (+5.5) | 9.18 / 13.28 (+1.3) | 8.97 / 12.24 (+4.1) | 12.06 / 15.76 (-2.0) | 10.79 / 14.37 (+7.8) |
| Level 3 (>200) | 40 | 21.91 / 27.65 (-14.1) | 24.54 / 31.21 (-20.5) | 23.45 / 30.02 (-19.5) | 35.14 / 42.22 (-32.9) | 27.67 / 34.48 (-24.6) |

## 4. By Illumination / Brightness Group (`eda/brightness_labels.json`)

| Group | N | A MAE / RMSE (Bias) | B MAE / RMSE (Bias) | C MAE / RMSE (Bias) | D1 MAE / RMSE (Bias) | D2 MAE / RMSE (Bias) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 44 | 10.40 / 14.88 (+1.3) | 10.58 / 14.99 (-3.3) | 10.83 / 14.57 (-2.0) | 14.84 / 19.85 (-7.0) | 13.23 / 17.13 (+1.6) |
| Medium | 36 | 16.31 / 22.93 (-4.6) | 16.41 / 24.95 (-9.1) | 15.63 / 23.62 (-8.1) | 22.79 / 33.14 (-18.0) | 20.64 / 28.57 (-7.0) |
| High | 43 | 10.21 / 16.66 (-4.6) | 10.82 / 18.63 (-7.8) | 11.58 / 18.43 (-5.5) | 15.95 / 25.01 (-12.9) | 16.23 / 21.78 (-0.4) |

## 5. By Spatial Crowding Proxy (Mean 3-NN Point Distance, Train Tertiles)

| Group | N | A MAE / RMSE (Bias) | B MAE / RMSE (Bias) | C MAE / RMSE (Bias) | D1 MAE / RMSE (Bias) | D2 MAE / RMSE (Bias) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low Crowding (Loose NN) | 47 | 4.73 / 6.40 (+0.6) | 4.61 / 6.51 (-1.6) | 5.89 / 7.45 (-0.6) | 7.04 / 8.92 (-3.0) | 11.02 / 12.64 (+10.3) |
| Medium Crowding | 41 | 10.05 / 14.12 (+5.2) | 9.20 / 12.87 (+0.6) | 9.12 / 12.07 (+3.5) | 11.53 / 15.03 (-1.7) | 11.58 / 14.93 (+6.2) |
| High Crowding (Tight NN) | 35 | 24.26 / 29.53 (-15.6) | 26.51 / 33.14 (-21.6) | 25.32 / 31.83 (-21.1) | 38.74 / 44.97 (-37.3) | 29.43 / 36.27 (-26.8) |

## 6. Overcount vs. Undercount Breakdown (Test Split, N = 123)

| Exp | Model | Overcounted Imgs (Mean +Err) | Undercounted Imgs (Mean −Err) | Net Bias | Worst Overcount | Worst Undercount |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **A** | Baseline (Pretrained Original) | 62 (+9.52) | 61 (-14.65) | -2.47 | `578.jpg` (GT 150, Pred 197.6, +47.6) | `539.jpg` (GT 386, Pred 321.6, -64.4) |
| **B** | Fine-tuned Original Decoder | 53 (+6.73) | 70 (-16.64) | -6.57 | `578.jpg` (GT 150, Pred 191.7, +41.7) | `539.jpg` (GT 386, Pred 313.9, -72.1) |
| **C** | Enhanced Decoder (Multi-scale) | 54 (+8.49) | 69 (-15.63) | -5.04 | `578.jpg` (GT 150, Pred 185.7, +35.7) | `539.jpg` (GT 386, Pred 315.0, -71.0) |
| **D1** | Enhanced Decoder (Residual Only) | 30 (+10.77) | 93 (-19.74) | -12.30 | `578.jpg` (GT 150, Pred 193.8, +43.8) | `539.jpg` (GT 386, Pred 297.3, -88.7) |
| **D2** | Enhanced Decoder (Residual + Multi-scale) | 78 (+11.68) | 45 (-24.71) | -1.64 | `578.jpg` (GT 150, Pred 193.2, +43.2) | `539.jpg` (GT 386, Pred 308.2, -77.8) |
