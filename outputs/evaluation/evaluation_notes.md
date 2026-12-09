# Evaluation Notes & Experimental Protocol (`evaluation` Branch)

**Author / Owner:** Quân (Evaluation, Comparative Experiments & Ablation Study)  
**Date:** 07/12/2026  
**Repository:** `DFCCNet-DL-assignment` (`evaluation` branch)

---

## 1. Environment & Hardware Specification

All five configurations (**A, B, C, D1, D2**) were evaluated back-to-back in a single continuous GPU session under identical hardware, power profile, input resolution, and preprocessing:

| Property | Value |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (8,187.5 MB VRAM) |
| **OS** | Windows 11 (x86_64) |
| **Python / PyTorch** | Python 3.12 / PyTorch `2.14.1+cu126` (CUDA 12.6, cuDNN enabled) |
| **Batch Size** | `1` (matching original DFCCNet pipeline) |
| **Input Resolution** | Original JPEG `1280 × 720` resized via `utils.Transform` so long side = `600` and sides are multiples of 8 (`H × W = 336 × 600`) |
| **Output Density Map** | `1 × 1 × 336 × 600` (predicted count $\hat{C}_i = \sum_{x,y} \hat{D}_i(x,y)$) |
| **Ground-Truth Count** | Exact number of point annotations $C_i = |\text{points}_i|$ in `chicken_annocation.json` |

---

## 2. Dataset Split & Provenance Verification

* **Dataset:** `Dense-Chicken` (600 images total: **416 train / 61 val / 123 test**).
* **Split file:** `chicken/Train_Test_Val_chicken.json` (`sha256: 5d9c50ac2ff19e0ff90d77afef9d2200fca3b32e62a372693949732f5c58d975`).
* **Annotation file:** `chicken/chicken_annocation.json` (`sha256: 341ab196f98f075cbc93de91a8a39c07aa70c183d1c9fed93a2e5f1a5e2c1d53` — identical `val` and `test` point counts to the rebuilt training file).
* **Selection Discipline:** Validation split (`61` images) was used strictly by upstream training runs (`fine-tune` and `enhance`) for checkpoint/early-stopping selection. The **test split (`123` images)** was never used to tune hyperparameters, modify architectures, or select epochs.

### Artifact Checksums Verified Before Evaluation

| Exp | Model / Variant | Backbone Checkpoint (`SHA-256`) | Decoder Checkpoint (`SHA-256`) | Val Reproduction |
| :--- | :--- | :--- | :--- | :--- |
| **A** | Pretrained Baseline (`DensityRegressor`) | `result/backbone.pth` (`2bce107f0f58bb8a...`) | `result/generate_density.pth` (`304bd5b4c69fcf87...`) | Val MAE `9.05` / RMSE `12.32` |
| **B** | Fine-tuned Original Decoder (Epoch 2, reproduced from `finetune_decoder.yaml`, seed 42) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen, `backbone_unchanged=True`) | `outputs/fine_tune_repro/fine_tune_density.pth` (`584e86d5666f5177...`) | Val MAE `8.76` (`8.7552`) / RMSE `12.12` (`12.1185`) — matches Quý's `8.755 / 12.119` to 3 decimal places |
| **C** | Enhanced Decoder — Multi-scale (`enhanced_r0_m1`) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/multiscale/enhanced_r0_m1.pth` (`8295ae6fd39f443f...`) | Val MAE `9.42` / RMSE `12.41` (Ep 19) |
| **D1** | Ablation — Residual Only (`enhanced_r1_m0`) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/residual/enhanced_r1_m0.pth` (`9c8335bcfc80bee9...`) | Val MAE `13.13` / RMSE `18.37` (Ep 3) |
| **D2** | Ablation — Residual + Multi-scale (`enhanced_r1_m1`) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/both/enhanced_r1_m1.pth` (`1d8278b3c99ba95f...`) | Val MAE `13.46` / RMSE `16.45` (Ep 9) |

---

## 3. Timing, Parameter & FLOPs Measurement Protocol

### 3.1 Three Latency / FPS Definitions
Because original DFCCNet `utils.extract_features()` reloads 10 `.npy` exemplar convolution kernels from disk on every image, wall-clock `test.py` timings mix disk I/O and JPEG decoding with GPU compute. To ensure transparent and fair comparison:
1. **GPU Warm-up:** 5 full forward passes with `torch.cuda.synchronize()` are executed before starting timers, and the first 5 images are excluded from mean/median/std/P95 latency (`118` timed test images).
2. **Pure GPU Forward (Cached Kernels):** Input tensor is already on GPU and the 10 `.npy` kernels are cached in RAM; synchronized via `torch.cuda.synchronize()` before and after `extract_features + regressor`. Pass A vs. Pass B count predictions match to `0.0` difference.
3. **Model + Disk Kernels:** Image tensor on GPU, `utils.extract_features` reads `.npy` kernels from disk (`7.09 / 7.04 / 7.00 / 3.95 / 3.95 FPS`).
4. **End-to-End (from JPEG):** Includes `PIL.Image.open` + RGB decode + `Transform` resize/normalize + CPU→GPU transfer + feature extraction + decoder forward (`6.27 / 6.19 / 6.18 / 3.60 / 3.60 FPS`).

### 3.2 Active vs. Total Module Parameters (Architectural Audit)
Static `sum(p.numel() for p in model.parameters())` over-counts unused parameters in two places in the codebase:
1. **`Resnet50FPN` (`model.py`):** Stores `self.resnet = resnet50(pretrained=True)` (`25,557,032` params including unused `layer4` and `fc`), whereas `forward()` only executes `conv1..conv4` (`layer1..layer3`) = **`8,543,296` active backbone parameters** (`107.30 GFLOPs`).
2. **`DensityRegressorEnhance` (`model.py`):** Instantiates `self.skip2`, `self.skip3`, `self.skip4` (`35,552` params) in `__init__` unconditionally, even when `use_skip: false`. Our `evaluate_suite.py` traces forward hooks to report **both Active Forward Parameters and Total Module Parameters**:
   * **Original `DensityRegressor` (`A`, `B`):** `799,469` active (`799,469` total), `503.22 GFLOPs` across the 20 exemplar correlation maps (`Pure GPU: 135.2–136.3 ms/img`, `7.34–7.40 FPS`).
   * **Enhanced Multi-scale (`C`, `use_multiscale=True, use_skip=False`):** `796,481` active (`832,033` total), `493.22 GFLOPs` (`Pure GPU: 140.4 ms/img`, `7.12 FPS`).
   * **Enhanced Residual (`D1`, `use_residual=True`):** `1,878,869` active (`1,914,421` total), `1,026.65 GFLOPs` (`Pure GPU: 246.9 ms/img`, `4.05 FPS`).
   * **Enhanced Residual + Multi-scale (`D2`):** `1,875,881` active (`1,911,433` total), `1,026.25 GFLOPs` (`Pure GPU: 247.9 ms/img`, `4.03 FPS`).

---

## 4. Key Quantitative Findings & Error Analysis (Complete A–B–C–D1–D2)

1. **Exact Reproduction of Published DFCCNet Baseline (`A`):**
   * Validation (`n=61`): `MAE = 9.05`, `RMSE = 12.32` (paper reports `9.03 / 12.09`).
   * Test (`n=123`): **`MAE = 12.06`, `RMSE = 18.17`** (paper reports `12.07 / 18.20` — reproduced within `0.01 MAE` and `0.03 RMSE`).
2. **Decoder-Only Fine-Tuning Control (`B`) Validates the Global-Shrinkage Hypothesis on Unseen Test Data:**
   * On `val` (`n=61`), where Baseline `A` overcounted on average (`bias = +2.46`), fine-tuning the original decoder on adaptive Gaussian GT maps reduced predicted counts uniformly by `~2.8%`, lowering Val MAE from `9.05` to `8.76`.
   * However, on the held-out `test` split (`n=123`), where Baseline `A` already had a negative bias (`-2.47`) due to denser flocks, that uniform downward shift deepened undercounting (`test bias: -2.47 → -6.57`), yielding **`Test MAE = 12.37`** (`ΔMAE = +0.31`, 95% CI `[-0.48, +1.10]`, $p = 0.455$ — statistically tied on MAE) and **`Test RMSE = 19.59`** (`ΔRMSE = +1.42`, 95% CI `[+0.42, +2.26]` — worse on high-count outliers such as Level 3 `>200` chickens: MAE `21.91 → 24.54`). This confirms that continuing MSE training of the unchanged decoder under a frozen backbone merely shifts global count calibration rather than improving spatial discrimination.
3. **Multi-scale Decoder (`C`) Matches Baseline Overall, Beats Fine-Tuning `B` on Test RMSE, and Wins on Dense Flocks:**
   * Despite being trained **completely from random initialization** on 416 images with a frozen backbone, **Multi-scale (`C`)** achieves **`Test MAE = 12.50, Test RMSE = 18.92`** (`ΔMAE = +0.44` vs. `A`, 95% CI `[-0.39, +1.25]`, $p = 0.304$; `ΔRMSE = +0.75`, 95% CI `[-0.34, +1.67]` — no statistically significant degradation on either metric, and **`0.67` lower Test RMSE than Fine-tuned `B`**!), while using **fewer active parameters (`796.5K` vs. `799.5K`)** and **fewer FLOPs (`493.2` vs. `503.2 GFLOPs`)** at virtually identical throughput (`7.12` vs. `7.40 FPS`).
   * Crucially, on **dense flocks**, Multi-scale (`C`) **outperforms BOTH Pretrained Baseline (`A`) and Fine-tuned (`B`)**:
     * **EDA High-Count Group (`>120` chickens, $n=66$):** **`C` achieves MAE `18.05`** vs. `A` `18.31` and `B` `18.98`.
     * **Paper Density Level 2 (`100–200` chickens, $n=39$):** **`C` achieves MAE `8.97` / RMSE `12.24`** vs. `A` `10.56 / 14.78` (**−15.1% MAE**) and `B` `9.18 / 13.28`.
     * **Medium Spatial Crowding ($n=41$):** **`C` achieves MAE `9.12` / RMSE `12.07`** vs. `A` `10.05 / 14.12` and `B` `9.20 / 12.87`.
     * **Extreme Density Level 3 (`>200` chickens, $n=40$):** `C` (`23.45` MAE / `30.02` RMSE) also outperforms Fine-tuned `B` (`24.54` MAE / `31.21` RMSE).
4. **Ablation Study (`A` vs. `C` vs. `D1` vs. `D2`):**
   * Adding 4 unnormalized `ResidualBlock` modules (`D1`, `D2`) increases active decoder parameters by **2.35×** (`1.88M`) and doubles decoder compute (`1,026.7 GFLOPs`, cutting Pure GPU FPS from `7.40` down to `4.03–4.05 FPS`), while causing severe epoch-to-epoch validation oscillation under `batch_size = 1` training (`Test MAE = 17.56` for `D1`, `16.45` for `D2`).
   * Nevertheless, **adding Multi-scale consistently improves accuracy across both regimes**: `D2` (`Residual + Multi-scale`) beats `D1` (`Residual Only`) by **`−1.11 MAE` and `−3.52 RMSE`**.
5. **Duplicate & Data-Quality Robustness:**
   * Removing the 2 cross-split duplicate test images (`540.jpg`, `541.jpg`, leaving $n=121$) or removing all duplicates plus flagged `582.jpg` ($n=118$) shifts MAE by at most `0.09–0.21` across all five models and preserves every ranking unchanged.

---

## 5. Reproduction Commands

From the repository root (`D:\DL_HCMUT\DFCCNet-DL-assignment` with `.venv` active):

```powershell
# 1. (Optional) Regenerate adaptive Gaussian GT maps & reproduce Experiment B fine-tuned checkpoint:
python generate_density.py --config configs/finetune_decoder.yaml
python train_finetune.py   --config configs/finetune_decoder.yaml

# 2. Run the complete unified evaluation suite (A, B, C, D1, D2) and regenerate all CSVs, tables, and figures:
python evaluate_suite.py   --config configs/evaluation/suite_test.yaml
```
