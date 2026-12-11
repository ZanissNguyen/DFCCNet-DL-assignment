# Evaluation Notes & Experimental Protocol (`evaluation` Branch)

**Author / Owner:** Quân (Evaluation, Comparative Experiments & Ablation Study)  
**Date:** 10/12/2026 (Updated with re-trained `enhanced_r1_m0.pth`, `LR = 1e-4` cosine)  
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
| **B** | Fine-tuned Original Decoder (Epoch 2, reproduced from `finetune_decoder.yaml`, seed 42) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen, `backbone_unchanged=True`) | `outputs/fine_tune_repro/fine_tune_density.pth` (`584e86d5666f5177...`) | Val MAE `8.76` / RMSE `12.12` |
| **C** | Enhanced Decoder — Multi-scale (`enhanced_r0_m1`, LR `1e-5`) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/multiscale/enhanced_r0_m1.pth` (`8295ae6fd39f443f...`) | Val MAE `9.42` / RMSE `12.41` (Ep 19) |
| **D1** | Ablation — Residual Only (`enhanced_r1_m0`, re-trained LR `1e-4` cosine, seed 42) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/residual/enhanced_r1_m0.pth` (`9c8335bcfc80bee9...`) | Val MAE `9.05` / RMSE `11.82` (Ep 9) |
| **D2** | Ablation — Residual + Multi-scale (`enhanced_r1_m1`, LR `1e-5`) | `result/backbone.pth` (`2bce107f0f58bb8a...`, frozen) | `result/enhance/both/enhanced_r1_m1.pth` (`1d8278b3c99ba95f...`) | Val MAE `13.46` / RMSE `16.45` (Ep 9) |

---

## 3. Timing, Parameter & FLOPs Measurement Protocol

### 3.1 Three Latency / FPS Definitions
1. **GPU Warm-up:** 5 full forward passes with `torch.cuda.synchronize()` are executed before starting timers, and the first 5 images are excluded (`118` timed test images).
2. **Pure GPU Forward (Cached Kernels):** Input tensor is already on GPU and the 10 `.npy` kernels are cached in RAM; synchronized via `torch.cuda.synchronize()` before and after `extract_features + regressor`.
3. **Model + Disk Kernels:** Image tensor on GPU, `utils.extract_features` reads `.npy` kernels from disk (`6.23 / 6.20 / 6.17 / 3.71 / 3.67 FPS`).
4. **End-to-End (from JPEG):** Includes `PIL.Image.open` + RGB decode + `Transform` resize/normalize + CPU→GPU transfer + feature extraction + decoder forward (`5.74 / 5.73 / 5.68 / 3.47 / 3.42 FPS`).

### 3.2 Active vs. Total Module Parameters (Architectural Audit)
Static `sum(p.numel() for p in model.parameters())` over-counts unused parameters in `Resnet50FPN` (`25.56M` total vs. `8.54M` active) and in `DensityRegressorEnhance` (`self.skip2/3/4` add `35,552` unused parameters when `use_skip=False`). Our `evaluate_suite.py` traces forward hooks to report **both Active Forward Parameters and Total Module Parameters**:
* **Original `DensityRegressor` (`A`, `B`):** `799,469` active (`799,469` total), `503.22 GFLOPs` (`Pure GPU: 147.8 ms/img`, `6.77 FPS`).
* **Enhanced Multi-scale (`C`):** `796,481` active (`832,033` total), `493.22 GFLOPs` (`Pure GPU: 150.6 ms/img`, `6.64 FPS`).
* **Enhanced Residual (`D1`):** `1,878,869` active (`1,914,421` total), `1,026.65 GFLOPs` (`Pure GPU: 258.2 ms/img`, `3.87 FPS`).
* **Enhanced Residual + Multi-scale (`D2`):** `1,875,881` active (`1,911,433` total), `1,026.25 GFLOPs` (`Pure GPU: 259.2 ms/img`, `3.86 FPS`).

---

## 4. Key Quantitative Findings & Error Analysis (Complete A–B–C–D1–D2)

1. **Exact Reproduction of Published DFCCNet Baseline (`A`):**
   * Validation (`n=61`): `MAE = 9.05`, `RMSE = 12.32` (paper: `9.03 / 12.09`).
   * Test (`n=123`): **`MAE = 12.06`, `RMSE = 18.17`** (paper: `12.07 / 18.20` — within `0.01 MAE`).
2. **Decoder-Only Fine-Tuning Control (`B`):**
   * Reduces Val MAE (`9.05 → 8.76`) via uniform `~2.8%` downward count scaling, but amplifies undercounting on the denser test split (`test bias: -2.47 → -6.57`), yielding **`Test MAE = 12.37, Test RMSE = 19.59`**.
3. **Re-trained Residual Decoder (`D1`, `LR = 1e-4` cosine) vs. Multi-scale (`C`, `LR = 1e-5`):**
   * Increasing learning rate from `1e-5` to `1e-4` with cosine decay dramatically rescued the Residual-only decoder (`D1`): Val MAE dropped from `13.13` (old run) to **`9.05` (`Val RMSE = 11.82` — beating Baseline `A`'s `12.32`!)**, and Test MAE improved from `17.56` down to **`12.74` / Test RMSE `18.39`** (`ΔMAE = +0.68` vs. `A`, 95% CI `[-0.36, +1.68]`, $p = 0.190$ — statistically tied with Baseline `A`, and **lower Test RMSE than both `B` (`19.59`) and `C` (`18.92`)**!).
   * On **dense scenes (`>120` chickens, $n=66$)**, the re-trained **`D1` achieves the best MAE (`17.28`) and RMSE (`23.56`) of all five models** (`A`: `18.31`, `B`: `18.98`, `C`: `18.05`). On **Paper Level 2 (`100–200`, $n=39$)**, **`D1` (`8.91`) and `C` (`8.97`)** both outperform `A` (`10.56`) and `B` (`9.18`).
   * **Efficiency trade-off:** `C` (`Multi-scale`) remains far lighter (`796.5K` active params, `493.2 GFLOPs`, **`6.64 FPS`**) than `D1` (`1.88M` active params, `1,026.7 GFLOPs`, **`3.87 FPS`**), whereas `D2` (`16.45` MAE, still on `LR = 1e-5`) reflects under-training due to the older `1e-5` learning rate.
4. **Duplicate & Data-Quality Robustness:**
   * Removing cross-split duplicates (`540.jpg`, `541.jpg`, $n=121$) or all duplicates + flagged `582.jpg` ($n=118$) shifts MAE by `< 0.25` across all models and preserves every ranking.
